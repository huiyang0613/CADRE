"""Config entry: preflight, GPU smoke/train, and independent checkpoint evaluation."""
from __future__ import annotations

import argparse
import copy
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from .config import ROOT, SOURCE_ROOT, PACKAGE, path, load, inventory, selected, read, digest, reward_session, reward_config, native_namespace, training_complete, backend_name
from .backends import get_backend

def publish_status(cfg, **values):
    # Keep configuration/recovery helpers importable without the simulator stack.
    from .run_status import publish
    return publish(cfg, **values)


def preflight(cfg):
    return get_backend(cfg).preflight(cfg)


def language_table(cfg, tasks, device):
    """Read existing frozen BERT cache; preserve embedding identity and task mapping."""
    import torch
    if cfg["policy"].get("conditioning") == "state_only":
        return torch.empty((len(tasks), 0), device=device), {
            "policy_conditioning": "state_only", "dimension": 0,
            "task_ids": [t["task_id"] for t in tasks], "bert_used": False,
            "source": "explicit single-task state-only control"}
    saved = torch.load(path(cfg["language"]["cache"]), weights_only=True, map_location="cpu")
    metadata = saved["metadata"]
    if metadata["model"] != cfg["language"]["model"] or metadata["pooling"] != cfg["language"]["pooling"]:
        raise ValueError("Frozen BERT encoder differs from requested policy")
    ids = metadata["task_ids"]
    indices = [ids.index(t["task_id"]) for t in tasks]
    return saved["embeddings"][indices].to(device), metadata


def initialize(cfg, descriptors=None):
    return get_backend(cfg).initialize(cfg, descriptors)


def episode_initial_id(group, index, cfg):
    if hasattr(group, "initial_id"):
        return group.initial_id(index)
    return f"eval_seed_{cfg['seed']}_world_{index}"


def observations(runtime, spec):
    import torch
    return torch.cat([g.bridge.observations(spec) for g in runtime.groups])


def floating_fields(state, num_envs, path=()):
    """(path, tensor) for every per-environment floating-point tensor of a simulator snapshot."""
    import torch
    for key, value in state.items():
        if isinstance(value, dict):
            yield from floating_fields(value, num_envs, (*path, key))
        elif torch.is_tensor(value) and value.is_floating_point() and value.dim() and value.shape[0] == num_envs:
            yield "/".join(map(str, (*path, key))), value


def nonfinite_report(fields, finite, num_envs):
    """Name the non-finite fields and environments; the transition is refused either way."""
    import torch
    envs = torch.nonzero(~finite).flatten().tolist()
    bad = [name for name, v in fields if not bool(torch.isfinite(v).reshape(num_envs, -1).all())]
    first = {name: v[envs[0]].tolist() for name, v in fields if name in bad}
    return (f"Non-finite simulator state; refuse to train corrupted transitions: fields {bad} in "
            f"{len(envs)} environments {envs[:8]}; environment {envs[0]} values {first}")


def transition(runtime, spec, actions, inactive=None):
    """Post-action observation is returned BEFORE reset, including time limits."""
    import torch
    from .state import with_action
    runtime.advance(actions)
    rewards, terms, truncs, successes, native_instant, obs, info, states = [], [], [], [], [], [], [], []
    for gi, group in enumerate(runtime.groups):
        state = with_action(group.bridge.snapshot(), actions.split(group.num_envs)[gi])
        if hasattr(group, "native_goals"):
            state["native_contacts"] = group.native_goals.contacts()
        if inactive is not None:
            # Evaluation stops recording a world at its first terminal state.
            # Keep its unused reward session callable while other worlds finish.
            group.reward.reset(state, mask=inactive.split(group.num_envs)[gi])
        success = group.native_success(state) if hasattr(group, "native_goals") else group.native_success()
        native_instant.append(success.clone())
        fields = list(floating_fields(state, group.num_envs))
        finite = torch.stack([torch.isfinite(v).reshape(group.num_envs, -1).all(-1) for _, v in fields]).all(0)
        dropped = group.failure_mask(state) if hasattr(group, "failure_mask") else torch.zeros_like(success)
        for name in group.cfg.libero_config.obj_of_interest:
            dropped |= state["bodies"][name]["position"][:, 2] < -.05
        if not bool(finite.all()):
            raise FloatingPointError(nonfinite_report(fields, finite, group.num_envs))
        terminated = success | dropped
        truncated = (group.episode_length_buf >= runtime.cfg["horizon"]) & ~terminated
        if runtime.cfg.get("training_episode_mode") == "fixed_horizon":
            if not hasattr(group, "training_success_seen"):
                group.training_success_seen = torch.zeros_like(success)
                group.training_failure_seen = torch.zeros_like(success)
            group.training_success_seen |= success
            group.training_failure_seen |= dropped
            ended = group.episode_length_buf >= runtime.cfg["horizon"]
            terminated = ended & (group.training_success_seen | group.training_failure_seen)
            truncated = ended & ~terminated
            success = ended & group.training_success_seen
        if runtime.cfg.get("curriculum", {}).get("enabled"):
            detail = group.reward.step(state, terminated=terminated, truncated=truncated, succeeded=success)
            if getattr(runtime, "entry_states", None) is not None:
                runtime.entry_states.observe(group)
        else:
            detail = group.reward.step(state, terminated=terminated, truncated=truncated)
        if runtime.cfg.get("curriculum", {}).get("enabled"):
            group.reward.record(actions.split(group.num_envs)[gi], success,
                active=None if inactive is None else ~inactive.split(group.num_envs)[gi])
            if runtime.cfg.get("runtime_mode") != "evaluation":
                terminated |= detail["curriculum_terminated"]
                truncated = (truncated | detail["curriculum_truncated"]) & ~terminated
        reward = detail["reward"]
        rewards.append(reward); terms.append(terminated); truncs.append(truncated)
        successes.append(success); obs.append(group.bridge.observations(spec, state)); info.append(detail); states.append(state)
    return {"rewards": torch.cat(rewards), "terminated": torch.cat(terms), "truncated": torch.cat(truncs),
            "success": torch.cat(successes), "native_success_instant": torch.cat(native_instant),
            "terminal_observations": torch.cat(obs), "info": info, "states": states}


def early_stopped(cfg, output, runtime, update, rank):
    """The final-course policy ended training; the best checkpoint is the result."""
    stop = getattr(runtime, "curriculum", None) and runtime.curriculum.state.get("early_stop")
    if not stop or cfg.get("_agent_branch"):
        return False
    if rank == 0:
        from cadre.training.records import write_json
        best = output / stop["best_checkpoint"]
        record = {**stop, "stopped_at_update": update, "best_checkpoint_path": str(best),
                  "best_checkpoint_exists": best.is_file(),
                  "note": "Run final_test on best_checkpoint; environment steps after best_update are counted as used."}
        write_json(output / "early_stop.json", record)
        publish_status(cfg, status="completed_early_stop", last_logged_update=update, early_stop=record,
                      pending_feedback_update=None)
        best = "none evaluated" if stop["best"] is None else f"{stop['best']:.2f} at update {stop['best_update']}"
        print(f"Early stop at update {update}: {stop['reason']}; best {best}", flush=True)
    return True


def reset_done(runtime, result):
    done = (result["terminated"] | result["truncated"]).split(runtime.cfg["envs_per_task"])
    reset_groups = []
    for index, (group, mask) in enumerate(zip(runtime.groups, done)):
        ids = mask.nonzero().flatten()
        if len(ids):
            group.reset(ids)
            reset_groups.append(index)
    return reset_groups


def post_reset_observations(runtime, spec, result, reset_groups):
    """Reuse pre-reset observations ONLY for task groups that did not reset.

    GAE still consumes terminal_observations before reset. A partial reset
    invalidates that group's cache, so its next policy input is rebuilt.
    """
    if not runtime.cfg.get("runtime_optimizations", {}).get("reuse_rollout_observations"):
        return observations(runtime, spec)
    if not reset_groups:
        return result["terminal_observations"]
    import torch
    parts = list(result["terminal_observations"].split(runtime.cfg["envs_per_task"]))
    for index in reset_groups:
        parts[index] = runtime.groups[index].bridge.observations(spec)
    return torch.cat(parts)


def save_checkpoint(filename, cfg, runtime, spec, agent, ppo, embeddings, update):
    import torch
    descriptors = {g.task["task_id"]: g.bridge.descriptor for g in runtime.groups}
    value = {"schema_version": "cadre.checkpoint.v3", "backend": backend_name(cfg), "config": cfg,
             "update": update, "agent": agent.state_dict(), "optimizer": ppo.optimizer.state_dict(),
             "descriptors": descriptors, "descriptor_hash": digest(descriptors), "observation_spec": spec.to_dict(),
             "embeddings": embeddings.cpu(), "torch_rng": torch.get_rng_state(),
             "cuda_rng": torch.cuda.get_rng_state_all(), "resume_environment": "fresh_episodes",
             "feedback_schedule": runtime.feedback_schedule.state_dict(),
             "global_environment_steps": update * int(os.getenv("WORLD_SIZE", "1"))
                 * len(runtime.groups) * cfg["envs_per_task"] * cfg["rollout_steps"],
             "native_success_namespace": native_namespace(cfg)}
    value["rng_state_provenance"] = {"writer_rank": int(os.getenv("RANK", "0")),
        "trained_device": cfg["device"], "per_rank_states": False,
        "physics_state_saved": False}
    value["native_success_contracts"] = {g.task["task_id"]: g.native_goals.metadata()
                                       for g in runtime.groups if hasattr(g, "native_goals")}
    if hasattr(runtime, "episode_statistics"):
        value["episode_statistics"] = runtime.episode_statistics.state_dict()
    if hasattr(runtime, "curriculum"):
        value["curriculum"] = runtime.curriculum.state_dict()
    if hasattr(runtime, "curriculum_statistics"):
        value["curriculum_statistics"] = runtime.curriculum_statistics.state_dict()
    temporary = filename.with_suffix(".tmp")
    torch.save(value, temporary); temporary.replace(filename)


def evaluate(cfg, checkpoint):
    import torch
    import gzip
    from cadre.models.multitask_actor_critic import MultiTaskActorCritic
    from cadre.training.records import write_json
    from .state import portable_state
    saved = torch.load(checkpoint, map_location=cfg["device"], weights_only=False)
    if saved.get("schema_version") not in ("cadre.isaac_checkpoint.v1", "cadre.checkpoint.v3"):
        raise ValueError("Expected a unified CADRE checkpoint")
    if saved["backend"] != backend_name(cfg):
        raise ValueError("Evaluation cannot switch simulation backend")
    from .policy_checks import validate_resume_conditioning
    validate_resume_conditioning(cfg, saved)
    cfg = copy.deepcopy(cfg)
    # Independent tests retain their original stop-on-success/failure semantics.
    cfg["training_episode_mode"] = "native_termination"
    cfg["runtime_mode"] = "evaluation"
    cfg["envs_per_task"] = cfg["eval_episodes"]
    # A final test evaluates the full task once per test state; it neither
    # schedules courses nor splits reset cohorts.
    final_test = cfg.get("evaluation_pool") == "test"
    reset_curriculum = bool(cfg.get("curriculum", {}).get("reset")) and not final_test
    if reset_curriculum:
        # Two separate cohorts in the same simulation: current held-out starts
        # provide local evidence; original starts measure transfer independently.
        cfg["envs_per_task"] *= 2
    runtime, spec = initialize(cfg, saved["descriptors"])
    if not final_test:
        from .curriculum import attach
        attach(runtime, saved.get("curriculum"))
    if spec.to_dict() != saved["observation_spec"]:
        raise ValueError("Evaluation observation schema changed")
    embeddings = saved["embeddings"].to(cfg["device"])
    agent = MultiTaskActorCritic(spec.dimension, embeddings.shape[1], len(runtime.groups),
            hidden_sizes=tuple(cfg["policy"]["hidden_sizes"]), device=cfg["device"], popart=cfg["popart"])
    agent.load_state_dict(saved["agent"]); agent.eval()
    ids = torch.arange(len(runtime.groups), device=cfg["device"]).repeat_interleave(cfg["envs_per_task"])
    alive = torch.ones(len(ids), dtype=torch.bool, device=cfg["device"])
    root = path(cfg["output"]) / "evaluations" / f"update_{saved['update']:06d}"
    root.mkdir(parents=True, exist_ok=False)
    temporal = cfg.get("temporal_evidence", {}).get("enabled", False)
    recorded_count = cfg.get("temporal_evidence", {}).get("recorded_episodes_per_task", cfg["eval_episodes"])
    if cfg.get('evaluation_recording', {}).get('all_cohorts'):
        recorded_count = cfg['envs_per_task']
    evidence_prefix = f"update_{saved['update']:06d}/" if temporal else ""
    handles, videos, paths = {}, {}, []
    paths_by_key = {}
    returns = torch.zeros(len(ids), device=cfg["device"])
    outcomes = torch.zeros_like(alive)
    failures = torch.zeros_like(alive)
    lengths = torch.zeros_like(ids)
    success_archive = None
    if cfg.get("success_archive", {}).get("enabled"):
        from .success_archive import SuccessArchive
        success_archive = SuccessArchive(runtime, spec, path(cfg["output"]), rank=0,
                                         mode="evaluation", checkpoint=checkpoint)
    try:
        for gi, group in enumerate(runtime.groups):
            state = group.bridge.snapshot()
            for ei in range(recorded_count):
                filename = root / f"task_{gi:03d}_episode_{ei:03d}.jsonl.gz"
                key = gi * group.num_envs + ei
                handles[key] = gzip.open(filename, "wt")
                paths.append(str(filename))
                paths_by_key[key] = filename
                row = {"task_id": group.task["task_id"], "update": saved["update"], "control_step": 0,
                       "trajectory": filename.name, "init_index": episode_initial_id(group, ei, cfg),
                       "evidence_ref": evidence_prefix + filename.name + ":0", "state": portable_state(state, ei)}
                handles[key].write(json.dumps(row) + "\n")
            if cfg["render"]["enabled"]:
                import imageio.v2 as imageio
                videos[gi] = imageio.get_writer(root / f"task_{gi:03d}.mp4", fps=round(1/group.step_dt), macro_block_size=1)
        last_frames, missing_frames = {}, {gi: [] for gi in videos}
        for step in range(1, cfg["horizon"] + 1):
            actions, _, _ = agent.act(observations(runtime, spec), embeddings[ids], ids, deterministic=True)
            result = transition(runtime, spec, actions, inactive=~alive)
            if success_archive:
                success_archive.observe(result, actions, saved["update"], active=alive)
            returns += result["rewards"] * alive
            outcomes |= result["success"] & alive
            failures |= result["terminated"] & ~result["success"] & alive
            lengths += alive.long()
            for gi, group in enumerate(runtime.groups):
                for ei in range(recorded_count):
                    key = gi * group.num_envs + ei
                    if not bool(alive[key]):
                        continue
                    row = {"task_id": group.task["task_id"], "update": saved["update"], "control_step": step,
                           "trajectory": paths_by_key[key].name, "init_index": episode_initial_id(group, ei, cfg),
                           "evidence_ref": evidence_prefix + paths_by_key[key].name + f":{step}",
                           "native_success": bool(result["success"][key]), "reward": float(result["rewards"][key]),
                           "terminated": bool(result["terminated"][key]), "truncated": bool(result["truncated"][key]),
                           "policy_action": actions[key].cpu().tolist(),
                           "action": actions[key].clamp(-1, 1).cpu().tolist(),
                           "state": portable_state(result["states"][gi], ei)}
                    if hasattr(group, "native_goals"):
                        row["native_success_namespace"] = native_namespace(cfg)
                        row["native_contacts"] = [list(pair) for pair, flags in result["states"][gi]["native_contacts"].items()
                                                   if bool(flags[ei])]
                    row["simulator_action"] = list(row["action"])
                    row["simulator_action"][-1] *= -1
                    handles[key].write(json.dumps(row) + "\n")
                if gi in videos and bool(alive[gi * group.num_envs]):
                    frame = get_backend(cfg).render_frame(group)
                    if frame is None:
                        # Keep one frame per control step: repeat the last image and record the gap.
                        missing_frames[gi].append(step)
                        frame = last_frames[gi] if gi in last_frames else get_backend(cfg).blank_frame(group)
                    last_frames[gi] = frame
                    videos[gi].append_data(frame)
            alive &= ~(result["terminated"] | result["truncated"])
            if not bool(alive.any()):
                break
        report = {"schema_version": "cadre.evaluation.v3", "backend": backend_name(cfg), "update": saved["update"], "checkpoint": str(checkpoint), "descriptor_hash": saved["descriptor_hash"],
                  "native_success_namespace": native_namespace(cfg), "trajectories": paths, "tasks": [],
                  "trajectory_recording": {"episodes_per_task": recorded_count,
                                           "evaluation_episodes_per_task": cfg["eval_episodes"],
                                           "episode_indices": list(range(recorded_count))},
                  "videos": [{"task_id": runtime.groups[gi].task["task_id"], "path": str(root / f"task_{gi:03d}.mp4"),
                              "episode_index": 0, "first_control_step": 1,
                              "fps": round(1/runtime.groups[gi].step_dt),
                              "repeated_frame_steps": missing_frames[gi]} for gi in videos]}
        report["native_success_contracts"] = {g.task["task_id"]: g.native_goals.metadata()
                                             for g in runtime.groups if hasattr(g, "native_goals")}
        for gi, group in enumerate(runtime.groups):
            mask = ids == gi
            n = cfg["eval_episodes"]
            if reset_curriculum:
                mask &= torch.arange(len(ids), device=ids.device) % group.num_envs < n
            report["tasks"].append({"task_id": group.task["task_id"], "episode_count": int(mask.sum()),
                "episodes": [{"init_index": episode_initial_id(group, i, cfg),
                              "native_success": bool(outcomes[gi*group.num_envs+i]),
                              "physical_failure": bool(failures[gi*group.num_envs+i])}
                             for i in range(n)],
                "native_success_rate": float(outcomes[mask].float().mean()), "mean_return": float(returns[mask].mean()),
                "mean_length": float(lengths[mask].float().mean())})
        if success_archive:
            report["success_archive"] = {"saved": success_archive.archived,
                "directory": str(success_archive.folder), "covers_all_evaluation_worlds": True}
        if hasattr(runtime, "curriculum"):
            report["curriculum"] = {**runtime.curriculum.summary(), "evaluation_mode": "full_task",
                "tasks": [{"task_id": g.task["task_id"], **g.reward.report(slice(0, cfg["eval_episodes"]))} for g in runtime.groups]}
            if reset_curriculum:
                report["curriculum"]["original_tasks"] = [{"task_id": g.task["task_id"],
                    "init_indices": [g.initial_id(i) for i in range(cfg["eval_episodes"], g.num_envs)],
                    **g.reward.report(slice(cfg["eval_episodes"], None))} for g in runtime.groups]
                report["evaluation_cohorts"] = {"primary": "current_distance_heldout"
                    if runtime.curriculum.state["reset_level"] < 3 else "original",
                    "original_start_episodes_per_task": cfg["eval_episodes"],
                    "primary_episodes_per_task": cfg["eval_episodes"],
                    "total_episodes_per_task": cfg["envs_per_task"],
                    "video_and_trajectory_cohort": "primary"}
                if cfg.get('evaluation_recording', {}).get('all_cohorts'):
                    report['evaluation_cohorts']['video_and_trajectory_cohort'] = 'video_primary_trajectories_both'
                    report['trajectory_recording']['cohort_episode_indices'] = {
                        'primary': list(range(cfg['eval_episodes'])),
                        'original': list(range(cfg['eval_episodes'], cfg['envs_per_task']))}
        if temporal:
            # Close encoders before auditing frame/trajectory alignment.
            for handle in handles.values(): handle.close()
            for video in videos.values(): video.close()
            videos.clear()
            from .temporal_evidence import archive_manifest
            archive_manifest(root, report, cfg)
        write_json(root / "report.json", report)
        write_gallery(root, report)
        return report
    finally:
        for handle in handles.values(): handle.close()
        for video in videos.values(): video.close()
        runtime.close()


def wandb_name(output):
    """The run path below runs/, so attempts and trial branches of different experiments stay distinct."""
    parts = Path(output).parts
    return "/".join(parts[len(parts) - parts[::-1].index("runs"):]) if "runs" in parts else Path(output).name


def write_gallery(root, report):
    import html
    cards = []
    for video in report.get("videos", []):
        name = html.escape(video["task_id"])
        filename = html.escape(Path(video["path"]).name, quote=True)
        cards.append(f'<article><p>{name}</p><video controls preload="metadata" src="{filename}"></video></article>')
    backend = html.escape(report.get("backend", "isaac_physx"))
    curriculum = report.get("curriculum", {})
    reset = curriculum.get("reset")
    context = ""
    if reset:
        original = curriculum["original_tasks"][0]["success_rates"]["native_success"]
        local = curriculum["tasks"][0]["success_rates"]["native_success"]
        context = (f'<p>Course: {html.escape(curriculum["course"])} · start difficulty: {html.escape(reset["id"])}. '
                   f'Current-start success: {local:.0%}; original-start success: {original:.0%}. '
                   'Video shows the current-start cohort.</p>')
    (root / "index.html").write_text('<!doctype html><meta charset="utf-8"><title>CADRE evaluation</title>'
        '<style>body{font:16px sans-serif;margin:24px}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(350px,1fr));gap:20px}video{width:100%}p{overflow-wrap:anywhere}</style>'
        f'<h1>CADRE evaluation · {backend} · update {report["update"]}</h1>'
        + context +
        '<p>Each video records episode 0 from control step 1 until termination or timeout, without frame subsampling. '
        f'{report.get("trajectory_recording", {}).get("episodes_per_task", "All")} evaluation episodes per task have full state trajectories. '
        '<a href="report.json">Native results</a></p><main>'
        + ''.join(cards) + '</main>')



def fixed_evaluation_config(cfg):
    """Use held-out evaluation seeds and required RGB recording consistently."""
    evaluation = copy.deepcopy(cfg)
    evaluation['_agent_training_seed'] = cfg.get('_agent_training_seed', cfg['seed'])
    evaluation['seed'] += 100000
    evaluation['render']['enabled'] = True
    return evaluation


def evaluate_training_checkpoint(cfg, output, update):
    """Reuse complete evaluations; preserve and retry interrupted evaluations."""
    import shutil
    import torch
    from cadre.training.records import write_json
    report_path = output / "evaluations" / f"update_{update:06d}" / "report.json"
    saved = torch.load(output / "latest.pt", map_location="cpu", weights_only=False)
    if saved["update"] != update:
        raise ValueError("Evaluation must match the latest completed PPO update")
    if report_path.exists():
        report = read(report_path)
        if report["descriptor_hash"] != saved["descriptor_hash"]:
            raise ValueError("Existing evaluation used different constraints; preserve it for explicit recovery")
        if report["native_success_namespace"] != native_namespace(cfg):
            raise ValueError("Success predicate changed; use a separate continuation directory")
        if cfg.get("temporal_evidence", {}).get("enabled") and not (report_path.parent / "evidence_manifest.json").exists():
            raise ValueError("Temporal evaluation has no verified video/trajectory manifest")
        render_success_archive(cfg, output, update)
        return report
    log_path = output / f"eval_{update:06d}.log"
    if report_path.parent.exists() or log_path.exists():
        attempt = output / "recovery_attempts" / f"evaluation_{update:06d}_{time.time_ns()}"
        attempt.mkdir(parents=True)
        if report_path.parent.exists():
            shutil.move(str(report_path.parent), str(attempt / "partial_evaluation"))
        if log_path.exists():
            shutil.move(str(log_path), str(attempt / "evaluation.log"))
    (output / "checkpoints").mkdir(exist_ok=True)
    checkpoint = output / "checkpoints" / f"update_{update:06d}.pt"
    if not checkpoint.exists():
        shutil.copy2(output / "latest.pt", checkpoint)
    eval_cfg = fixed_evaluation_config(cfg)
    write_json(output / "eval_config.json", eval_cfg)
    env = dict(os.environ)
    for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT", "LOCAL_WORLD_SIZE", "TORCHELASTIC_RUN_ID"):
        env.pop(key, None)
    from .parallel_trials import evaluation_slot
    with log_path.open("w") as handle, evaluation_slot(cfg, handle):
        subprocess.run([sys.executable, "-m", "cadre.framework.train", "--config", str(output / "eval_config.json"),
            "--mode", "evaluate", "--checkpoint", str(checkpoint)], env=env,
            stdout=handle, stderr=subprocess.STDOUT, check=True, cwd=SOURCE_ROOT)
    render_success_archive(cfg, output, update)
    return read(report_path)


def render_success_archive(cfg, output, update=None):
    if not cfg.get("success_archive", {}).get("enabled"):
        return
    if cfg['success_archive']['video'] == 'representative_async_v1':
        from .video_archive import enqueue_representatives, record_dispatch_failure
        if update is None:
            raise ValueError('Representative success videos require an explicit evaluation boundary')
        try:
            enqueue_representatives(cfg, output, update)
        except Exception as error:
            # Only optional video selection/queue/dispatch is isolated. Physical
            # capture, fixed evaluation and admission checks remain outside.
            record_dispatch_failure(output, update, error)
        return
    from .success_archive import pending_records
    if not pending_records(output / "successes"):
        return
    from cadre.training.records import write_json
    filename = output / "success_render_config.json"
    write_json(filename, cfg)
    env = dict(os.environ)
    for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT", "LOCAL_WORLD_SIZE", "TORCHELASTIC_RUN_ID"):
        env.pop(key, None)
    with (output / "success_render.log").open("a") as log:
        subprocess.run([sys.executable, "-m", "cadre.framework.success_archive", "--config", str(filename)],
                       env=env, cwd=SOURCE_ROOT,
                       stdout=log, stderr=subprocess.STDOUT, check=True)


def restore_checkpoint_rng(torch, cfg, saved, rank):
    """Restore available saved streams after initialization; expose resume limits."""
    provenance = saved.get("rng_state_provenance", {})
    source_rank = provenance.get("writer_rank", 0)
    trained_device = provenance.get("trained_device", saved["config"]["device"])
    source_device = int(trained_device.split(":", 1)[1]) if ":" in trained_device else 0
    cpu = saved.get("torch_rng")
    cuda = saved.get("cuda_rng") or []
    if cpu is not None:
        torch.set_rng_state(cpu.cpu())
    cuda_restored = trained_device.startswith("cuda") and 0 <= source_device < len(cuda)
    if cuda_restored:
        # A checkpoint holds every visible CUDA generator of its writer process;
        # only the trained device's generator advanced with policy sampling.
        torch.cuda.set_rng_state(cuda[source_device].cpu(), device=cfg["device"])
    return {"checkpoint_update": saved["update"], "rank": rank,
        "cpu_rng_restored": cpu is not None, "local_cuda_rng_restored": cuda_restored,
        "source_rank": source_rank, "source_trained_device": trained_device,
        "destination_device": cfg["device"], "per_rank_rng_saved": provenance.get("per_rank_states", False),
        "rank_specific_rng_recovered": rank == source_rank and cpu is not None and cuda_restored,
        "exact_distributed_continuation": False, "physics_resume": "fresh_episodes",
        "limits": "Only the checkpoint writer's RNG streams are available. Other ranks reuse that trained-device stream; simulator and reset-generator state are not restored."}


def train(cfg, resume=None):
    import torch
    import torch.distributed as dist
    from cadre.models.multitask_actor_critic import MultiTaskActorCritic
    from cadre.training.multitask_ppo import MultiTaskPPO
    from cadre.training.ppo import PPOConfig
    from cadre.training.buffer import RolloutBuffer
    from cadre.training.records import EvidenceWriter, write_json
    rank = int(os.getenv("RANK", "0")); world = int(os.getenv("WORLD_SIZE", "1"))
    if cfg.get("expected_world_size", world) != world:
        raise ValueError("Launch world size differs from the experiment's environment budget")
    if cfg["feedback"].get("trigger") == "full_horizon_cycles" and cfg["feedback"]["parallel_environments_per_task"] != world * cfg["envs_per_task"]:
        raise ValueError("Full-cycle feedback must count the actual global environments per task")
    if world > 1:
        from datetime import timedelta
        # PhysX stays local to each GPU, so NCCL needs no CUDA peer access; the host/shared-memory
        # path also works on hosts where IOMMU blocks peer-to-peer transfers.
        os.environ.setdefault("NCCL_P2P_DISABLE", "1")
        dist.init_process_group("nccl", timeout=timedelta(minutes=cfg.get("distributed_timeout_minutes", 30)))
    output = path(cfg["output"])
    if rank == 0:
        output.mkdir(parents=True, exist_ok=True)
        if (output / "resolved_config.json").exists() and resume is None:
            raise ValueError("Run already exists; use --resume or a new output directory")
        from .config import method_artifact_path
        resolved = method_artifact_path(cfg, output, "resolved_config_path", "resolved_config.json")
        if resolved.exists() and read(resolved) != cfg:
            raise ValueError("Resolved method configuration is immutable; select a new revision")
        if not resolved.exists():
            write_json(resolved, cfg)
        write_json(resolved.parent / "preflight.json", preflight(cfg))
        from .config import ensure_frozen_method
        ensure_frozen_method(cfg, output)
    if rank == 0: publish_status(cfg, status="initializing", resume_checkpoint=str(resume) if resume else None)
    if rank == 0:
        print("Feedback agent: " + ("enabled" if cfg["feedback"]["enabled"] else
              "disabled; reward definitions fixed, configured curriculum advancement remains active"), flush=True)
    torch.manual_seed(cfg["seed"])
    torch.cuda.manual_seed_all(cfg["seed"])
    saved = torch.load(resume, map_location=cfg["device"], weights_only=False) if resume else None
    if saved and saved.get("schema_version") not in ("cadre.isaac_checkpoint.v1", "cadre.checkpoint.v3"):
        raise ValueError("Expected a CADRE checkpoint")
    if saved and saved["backend"] != backend_name(cfg):
        raise ValueError("Resume cannot switch simulation backend")
    if saved:
        from .policy_checks import validate_resume_conditioning
        validate_resume_conditioning(cfg, saved)
    if saved and saved["config"]["tasks"] != cfg["tasks"]:
        raise ValueError("Resume must preserve task order and PopArt head identity")
    if saved and cfg.get("agent_runtime") and path(saved["config"]["output"]) != output:
        raise ValueError("CADRE recovery must resume this explicit experiment, not another run")
    if cfg.get('_agent_branch'):
        from .branch_trials import verify_branch
        verify_branch(cfg, resume, saved)
    if saved and rank == 0:
        from .curriculum import committed_activation_record
        activation = committed_activation_record(cfg, output, saved)
        if activation:
            filename = output / "feedback" / f"update_{saved['update']:06d}" / "activation.json"
            if not filename.exists():
                write_json(filename, activation)
            elif read(filename).get("active_descriptor_hash") != activation["active_descriptor_hash"]:
                raise ValueError("Activation receipt conflicts with the committed checkpoint")
    initial_descriptors = saved["descriptors"] if saved else (read(cfg["initial_descriptors"]) if cfg.get("initial_descriptors") else None)
    if initial_descriptors is not None:
        # Initial descriptor bundles may cover more tasks than this experiment.
        # Compare the selected baseline exactly, without dropping missing tasks.
        initial_descriptors = {task: initial_descriptors[task] for task in cfg["tasks"]}
    runtime, spec = initialize(cfg, initial_descriptors)
    from .curriculum import attach
    if saved and cfg.get("curriculum", {}).get("enabled") and "curriculum" not in saved:
        raise ValueError("Start a fresh curriculum experiment; baseline checkpoints have no course state")
    from .entry_states import EntryStates, options as entry_options
    if entry_options(cfg):
        runtime.entry_states = EntryStates(cfg)
    attach(runtime, saved.get("curriculum") if saved else None)
    from .feedback import FeedbackSchedule
    schedule = runtime.feedback_schedule = FeedbackSchedule(cfg, saved.get("feedback_schedule") if saved else None)
    if saved and saved["observation_spec"] != spec.to_dict():
        raise ValueError("Resume observation schema changed")
    embeddings, metadata = language_table(cfg, [g.task for g in runtime.groups], cfg["device"])
    agent = MultiTaskActorCritic(spec.dimension, embeddings.shape[1], len(runtime.groups),
        hidden_sizes=tuple(cfg["policy"]["hidden_sizes"]), device=cfg["device"], popart=cfg["popart"])
    rsl_backend = cfg.get("training_backend") == "rsl_rl"
    if rsl_backend:
        from .rsl_ppo import RslTaskPPO
        ppo = RslTaskPPO(agent, cfg, embeddings)
    else:
        ppo = MultiTaskPPO(agent, PPOConfig(**cfg["ppo"]))
    start = 0
    if saved:
        if saved["config"].get("training_backend") != cfg.get("training_backend"):
            raise ValueError("Changing PPO backend requires a fresh experiment, not optimizer resume")
        agent.load_state_dict(saved["agent"])
        if rsl_backend:
            ppo.restore_optimizer(saved["optimizer"])
        else:
            ppo.optimizer.load_state_dict(saved["optimizer"])
        start = saved["update"]
        if rank == 0 and saved.get('curriculum', {}).get('course_origin'):
            origin = saved['curriculum']['course_origin']
            print(f"Course-entry restart: learner checkpoint={origin['learning_origin_update']}; "
                  f"global artifact clock={start}; trial updates start at 0. "
                  "Policy, optimizer and available RNG restored together.", flush=True)
    episode_stats = None
    curriculum_stats = None
    last_curriculum_eval = None
    if hasattr(runtime, "curriculum"):
        from .curriculum_telemetry import CurriculumStatistics, latest_evaluation, evaluation_summary, evaluation_line
        curriculum_stats = runtime.curriculum_statistics = CurriculumStatistics(
            runtime, saved=saved.get("curriculum_statistics") if saved else None)
        if rank == 0:
            last_curriculum_eval = latest_evaluation(cfg, start)
            print(evaluation_line(last_curriculum_eval), flush=True)
    if rsl_backend:
        from .telemetry import EpisodeStatistics, iteration_metrics, print_iteration
        episode_stats = runtime.episode_statistics = EpisodeStatistics(
            cfg["tasks"], cfg["envs_per_task"], cfg["device"], cfg["telemetry"].get("episode_window", 100),
            saved=saved.get("episode_statistics") if saved else None)
    ids = torch.arange(len(runtime.groups), device=cfg["device"]).repeat_interleave(cfg["envs_per_task"])
    constant_inputs = cfg.get("runtime_optimizations", {}).get("constant_policy_inputs", False)
    task_embeddings = embeddings[ids] if constant_inputs else None
    task_masks = [ids == i for i in range(len(runtime.groups))] if constant_inputs else None
    buffer = RolloutBuffer(cfg["rollout_steps"], len(ids), spec.dimension, device=cfg["device"])
    writer = EvidenceWriter(output / f"rank_{rank:02d}")
    tb = None
    wandb_run = None
    if rank == 0 and cfg["telemetry"]["tensorboard"]:
        from torch.utils.tensorboard import SummaryWriter
        tb = SummaryWriter(str(output / "tensorboard"))
    if rank == 0 and cfg["telemetry"]["wandb"]["enabled"]:
        import wandb
        previous_wandb = read(output / "wandb_run.json") if (output / "wandb_run.json").exists() else {}
        wandb_run = wandb.init(project=cfg["telemetry"]["wandb"]["project"],
                              entity=cfg["telemetry"]["wandb"].get("entity"),
                              id=previous_wandb.get("id"), resume="allow",
                              name=wandb_name(output), config=cfg, dir=str(output))
        wandb_run.define_metric("train_update")
        wandb_run.define_metric("*", step_metric="train_update")
        wandb_run.config.update(cfg, allow_val_change=True)
        write_json(output / "wandb_run.json", {"id": wandb_run.id, "url": wandb_run.url,
                                              "entity": wandb_run.entity, "project": wandb_run.project})
    if rank == 0:
        write_json(output / "observation_spec.json", spec.to_dict())
        write_json(output / "language.json", metadata)
        write_json(output / "descriptors.json", {g.task["task_id"]: g.bridge.descriptor for g in runtime.groups})
        if cfg.get("constraint_program", {}).get("enabled") and not saved:
            actual = {g.task["task_id"]: g.bridge.descriptor for g in runtime.groups}
            if initial_descriptors is not None and digest(actual) != digest(initial_descriptors):
                raise ValueError("Initial constraints differ from the comparison baseline")
            save_checkpoint(output / "initial.pt", cfg, runtime, spec, agent, ppo, embeddings, 0)
            baseline_initial = cfg.get("comparison", {}).get("initial_checkpoint")
            control_comparison = None
            if baseline_initial:
                baseline = torch.load(path(baseline_initial), map_location=cfg["device"], weights_only=False)
                if cfg.get("comparison", {}).get("mode") == "state_only_matched_reward_v1":
                    from .policy_checks import validate_initial_control
                    control_comparison = validate_initial_control(
                        cfg, baseline, actual, spec.to_dict(), agent, embeddings)
                elif (baseline["update"] != 0 or baseline["descriptors"] != actual
                        or baseline["observation_spec"] != spec.to_dict()
                        or not torch.equal(baseline["embeddings"].to(cfg["device"]), embeddings)
                        or set(baseline["agent"]) != set(agent.state_dict())
                        or any(not torch.equal(baseline["agent"][k].to(v.device), v) for k,v in agent.state_dict().items())
                        or reward_config(baseline["config"]) != reward_config(cfg)):
                    raise ValueError("Fresh experiment initialization differs from its declared baseline")
            write_json(output / "initial_comparison.json", {
                "initial_descriptor_hash": digest(actual), "baseline_descriptor_hash": digest(initial_descriptors),
                "identical_descriptors": actual == initial_descriptors, "policy_initialization_seed": cfg["seed"],
                "reward_config": cfg["reward_config"], "programs_initially_present": any("program" in s["constraint"] for d in actual.values() for s in d["stages"]),
                "training_episode_mode": cfg.get("training_episode_mode", "native_termination"),
                "native_success_namespace": native_namespace(cfg), "comparison": cfg.get("comparison"),
                "baseline_initial_checkpoint": baseline_initial,
                "identical_initial_model_and_embeddings": (
                    False if control_comparison is not None else True if baseline_initial else None),
                "architecture_comparison": control_comparison})
    try:
        if rank == 0 and saved and not (output / "latest.pt").exists():
            # A new continuation can start exactly at an evaluation/feedback
            # boundary. Materialize the restored state before that boundary
            # reads latest.pt, without advancing PPO or consuming a rollout.
            save_checkpoint(output / "latest.pt", cfg, runtime, spec, agent, ppo, embeddings, start)
        obs = observations(runtime, spec)
        success_archive = None
        if cfg.get("success_archive", {}).get("enabled"):
            from .success_archive import SuccessArchive
            success_archive = SuccessArchive(runtime, spec, output, rank=rank, mode="training",
                checkpoint_writer=lambda filename, policy_update: save_checkpoint(
                    filename, cfg, runtime, spec, agent, ppo, embeddings, policy_update))
        if rank == 0 and cfg["policy"].get("conditioning") == "state_only":
            from .policy_checks import collect_input_diagnostics
            writer.append("policy_inputs", {"update": start,
                **collect_input_diagnostics(agent, obs, embeddings, ids)})
        if saved:
            rng_recovery = restore_checkpoint_rng(torch, cfg, saved, rank)
            from .stall_reseed import apply as apply_reseed
            reseed = apply_reseed(torch, cfg, saved, runtime)
            if reseed:
                rng_recovery = {**rng_recovery, "stall_reseed": reseed}
            writer.append("resume_rng", rng_recovery)
            if rank == 0:
                publish_status(cfg, resume_rng=rng_recovery)
        def complete_boundary(update, feedback_due, final_update):
            nonlocal obs, last_curriculum_eval
            curriculum_enabled = hasattr(runtime, "curriculum")
            stall_scheduling = cfg["feedback"].get("trigger") == "curriculum_stall"
            activation_record = None
            curriculum_path = output / "curriculum" / f"update_{update:06d}.json"
            def persist_scheduler(decision):
                decision["state"] = runtime.curriculum.state_dict()
                write_json(curriculum_path, decision)
                write_json(output / "curriculum" / "state.json", decision["state"])
                save_checkpoint(output / "latest.pt", cfg, runtime, spec, agent, ppo, embeddings, update)
                publish_status(cfg, curriculum=runtime.curriculum.summary(),
                    curriculum_progress=runtime.curriculum.promotion_progress(),
                    latest_curriculum_evaluation=last_curriculum_eval,
                    last_trial_effect=runtime.curriculum.state["last_trial_effect"])
            if world > 1: dist.barrier()
            if rank == 0:
                publish_status(cfg, status="evaluating", last_logged_update=update)
                evaluation = evaluate_training_checkpoint(cfg, output, update)
                metric_prefix = "native_success/"
                native_metrics = {metric_prefix + t["task_id"]: t["native_success_rate"]
                                  for t in evaluation["tasks"]}
                if curriculum_enabled:
                    last_curriculum_eval = evaluation_summary(evaluation,
                        output / "evaluations" / f"update_{update:06d}" / "report.json")
                    print(evaluation_line(last_curriculum_eval), flush=True)
                    physical = evaluation["curriculum"]["tasks"][0]
                    native_metrics.update({"curriculum/success_rate/" + key: value
                                           for key, value in physical["success_rates"].items()})
                    native_metrics.update({"curriculum/" + key: physical[key] for key in
                        ("gripper_switch_fraction", "arm_action_saturation_fraction")})
                    native_metrics["curriculum/course_index"] = evaluation["curriculum"]["course_index"]
                    if evaluation["curriculum"].get("reset"):
                        native_metrics["curriculum/reset_level"] = evaluation["curriculum"]["reset"]["level_index"]
                        native_metrics.update({"curriculum/original_success_rate/" + key: value for key, value in
                            evaluation["curriculum"]["original_tasks"][0]["success_rates"].items()})
                if tb:
                    for name, value in native_metrics.items(): tb.add_scalar(name, value, update)
                    tb.flush()
                if wandb_run: wandb_run.log({"train_update": update, **native_metrics})
                curriculum_decision = None
                if curriculum_enabled:
                    from .curriculum import boundary_review
                    from .feedback_errors import FeedbackIntegrityError, FeedbackPendingActionError, classify_failure
                    try:
                        curriculum_decision = boundary_review(runtime, evaluation, update, feedback_due, final_update)
                    except (FeedbackIntegrityError, FeedbackPendingActionError) as exc:
                        # A fixed evidence deadline cannot be postponed because
                        # its evaluation was invalid or its interface unavailable.
                        save_checkpoint(output / "latest.pt", cfg, runtime, spec, agent, ppo, embeddings, update)
                        route = classify_failure(exc)
                        publish_status(cfg, status=route['recovery'], feedback_health=route['recovery'],
                            last_feedback_failure=route, pending_feedback_update=update)
                        raise
                    progress = curriculum_decision.get("promotion_progress", runtime.curriculum.promotion_progress())
                    print(f"  Curriculum review: {progress['course']} consecutive_passes="
                          f"{progress['consecutive_passes']}/{progress['required']} "
                          f"at >= {progress['threshold']:.0%}; action={curriculum_decision['action']} "
                          f"next_course={curriculum_decision.get('next_course', runtime.curriculum.summary()['course'])} "
                          f"reset={runtime.curriculum.summary().get('reset', {}).get('id', 'original')}", flush=True)
                    if stall_scheduling:
                        feedback_due = curriculum_decision.get("diagnosis_due", False)
                if cfg.get('_agent_branch'):
                    # Preserve promotion/counters; a comparison branch cannot
                    # mutate its frozen candidate or invoke a nested Agent.
                    feedback_due = False
                from . import stall_reseed
                if (feedback_due and curriculum_decision is not None and stall_reseed.branch_policy(cfg)
                        and stall_reseed.reseed_first(runtime.curriculum)):
                    # Reseed branches come first; the diagnosis stays due for the case none promotes.
                    curriculum_decision["reseed_branches_pending"] = True
                    persist_scheduler(curriculum_decision)
                    feedback_due = False
                if feedback_due:
                    readiness = (runtime.curriculum.feedback_evidence_readiness(update)
                                 if curriculum_enabled and not stall_scheduling
                                 and cfg["curriculum"].get("promotion_trigger") == "evaluation" else None)
                    if (not stall_scheduling and curriculum_decision
                            and curriculum_decision["action"] in ("promote", "increase_distance", "mastered")):
                        write_json(output / "feedback" / f"update_{update:06d}" / "report.json",
                            {"update": update, "status": "curriculum_" + curriculum_decision["action"],
                             "curriculum": curriculum_decision, "reason": "Fixed-reference course target mastered; no revision needed."})
                    elif readiness and not readiness["ready"]:
                        write_json(output / "feedback" / f"update_{update:06d}" / "report.json",
                            {"update": update, "status": "insufficient_current_course_evidence",
                             "curriculum": runtime.curriculum.summary(), **readiness})
                        print("  Feedback: insufficient_current_course_evidence; "
                              f"current phase checkpoints={readiness['current_phase_updates']}", flush=True)
                    else:
                        publish_status(cfg, status="feedback", pending_feedback_update=update)
                        from .feedback import run_feedback
                        if stall_scheduling:
                            already_completed = runtime.curriculum.state["diagnosis_status"] == "completed"
                            if already_completed:
                                # An interrupted boundary may have a completed decision
                                # without a durable activation checkpoint yet.
                                cfg["_agent_diagnosis"] = curriculum_decision["diagnosis_context"]
                            else:
                                cfg["_agent_diagnosis"] = runtime.curriculum.begin_diagnosis(update, final=final_update)
                                curriculum_decision["diagnosis_context"] = copy.deepcopy(cfg["_agent_diagnosis"])
                                persist_scheduler(curriculum_decision)
                            cfg['_agent_diagnosis_attempt'] = runtime.curriculum.state['diagnosis_request'].get('attempts', 0)
                            try:
                                report = (read(output / "feedback" / f"update_{update:06d}" / "report.json")
                                    if already_completed else run_feedback(cfg, output, update))
                                runtime.curriculum.complete_diagnosis(report, update)
                                runtime.curriculum.state.pop('deferred_feedback', None)
                                publish_status(cfg, feedback_health='ready')
                                persist_scheduler(curriculum_decision)
                            except Exception as exc:
                                if runtime.curriculum.state["diagnosis_status"] != "completed":
                                    runtime.curriculum.fail_diagnosis(cfg["_agent_diagnosis"]["request_id"], update, exc)
                                from .feedback_errors import FeedbackUnavailableError, defer_feedback
                                if isinstance(exc, FeedbackUnavailableError):
                                    deferred = defer_feedback(cfg, output, runtime.curriculum, curriculum_decision, update, exc)
                                    persist_scheduler(curriculum_decision)
                                    publish_status(cfg, feedback_health='deferred', last_feedback_failure=deferred)
                                    print(f'  Feedback deferred: {exc.kind}; reward unchanged; retry at {deferred["next_retry_update"]}', flush=True)
                                else:
                                    # Publish a repair-ready route only after checkpoint
                                    # persistence. A failed save cannot authorize repair.
                                    persist_scheduler(curriculum_decision)
                                    from .feedback_errors import publish_failure_route
                                    route = publish_failure_route(cfg, output, runtime.curriculum, update, exc)
                                    status = "repair_pending" if route["recovery"] == "repair" else route["recovery"]
                                    publish_status(cfg, status=status, feedback_health=status,
                                        last_feedback_failure=route, pending_feedback_update=update)
                                    raise
                        else:
                            if curriculum_enabled:
                                save_checkpoint(output / "latest.pt", cfg, runtime, spec, agent, ppo, embeddings, update)
                            run_feedback(cfg, output, update)
            if world > 1: dist.barrier()
            if curriculum_enabled:
                from .curriculum import Coordinator
                decision = read(output / "curriculum" / f"update_{update:06d}.json")
                runtime.curriculum = Coordinator(cfg, decision["state"])
                runtime.curriculum.configure(runtime)
                if stall_scheduling:
                    feedback_due = decision.get("diagnosis_due", False)
                    if decision.get('feedback_deferred') or decision.get('reseed_branches_pending'):
                        feedback_due = False
                    if cfg.get('_agent_branch'):
                        feedback_due = False
                    if feedback_due:
                        cfg["_agent_diagnosis"] = copy.deepcopy(decision["diagnosis_context"])
                if decision["action"] in ("promote", "increase_distance"):
                    for group in runtime.groups: group.reset()
                    if success_archive: success_archive.reset_all()
                    if episode_stats: episode_stats.discard_partial(reset_history=True)
                    obs = observations(runtime, spec)
                    writer.append("boundaries", {"update": update, "reason": "curriculum_" + decision["action"],
                        "physics_reset": True, "policy_reset": False, **runtime.curriculum.summary()})
            report_path = output / "feedback" / f"update_{update:06d}" / "report.json"
            if feedback_due:
                report = read(report_path)
                if report["status"] == "accepted_for_trial" and not final_update:
                    if stall_scheduling:
                        from .agent_feedback import verify_activation
                        current = {g.task["task_id"]: g.bridge.descriptor for g in runtime.groups}
                        descriptors = verify_activation(cfg, output, update, report, current)
                    else:
                        descriptors = read(report["descriptors"])
                    for group in runtime.groups:
                        group.bridge.descriptor = descriptors[group.task["task_id"]]
                        group.reward = reward_session(group.bridge.descriptor, cfg, device=cfg["device"])
                        if curriculum_enabled:
                            runtime.curriculum.sync(group.reward)
                        # Explicit task-objective boundary: new episodes, same learned PPO/PopArt.
                        group.reset()
                    if success_archive:
                        success_archive.reset_all()
                    writer.append("boundaries", {"update": update, "reason": "accepted_constraint_revision",
                        "physics_reset": True, "policy_reset": False, "descriptor_hash": digest(descriptors)})
                    if episode_stats: episode_stats.discard_partial(reset_history=True)
                    obs = observations(runtime, spec)
                    if curriculum_enabled:
                        runtime.curriculum.start_trial(update, report,
                            read(output / "evaluations" / f"update_{update:06d}" / "report.json"))
                observed = schedule.mark_feedback(update)
                writer.append("feedback_triggers", {"update": update, "trigger": cfg["feedback"].get("trigger", "updates"),
                    "completed_training_episodes_since_last_feedback": observed, "status": report["status"],
                    "evaluation_episodes_counted": False, "counter_after_feedback": schedule.state_dict()})
                if rank == 0:
                    # Preserve consumed episode counts even when no revision was accepted.
                    # CADRE checkpoints commit activation together with the
                    # completed boundary below; an earlier candidate checkpoint
                    # could otherwise conflict with its parent evaluation on resume.
                    if not stall_scheduling:
                        save_checkpoint(output / "latest.pt", cfg, runtime, spec, agent, ppo, embeddings, update)
                    if cfg["feedback"].get("diagnosis_mode") == "structured_v1":
                        active_hash = digest({g.task["task_id"]: g.bridge.descriptor for g in runtime.groups})
                        activation_record = {
                            "update": update, "trial_id": report.get("trial_id"),
                            "status": ("applied" if report["status"] == "accepted_for_trial" and not final_update
                                       else "deferred_training_complete" if report["status"] == "accepted_for_trial"
                                       else "unchanged"),
                            "active_descriptor_hash": active_hash,
                            "proposed_descriptor_hash": report.get("descriptor_hash"),
                            "checkpoint": str(output / "latest.pt"),
                            "checkpoint_update": update, "checkpoint_descriptor_hash": active_hash,
                            "next_review_update": update + cfg["feedback"]["trial_updates"] if not final_update else None,
                            "policy_reset": False, "optimizer_reset": False,
                            "online_learning_validated": False}
                        if not stall_scheduling:
                            write_json(report_path.parent / "activation.json", activation_record)
            if curriculum_enabled and rank == 0:
                if stall_scheduling:
                    runtime.curriculum.state["last_boundary_completed_update"] = update
                save_checkpoint(output / "latest.pt", cfg, runtime, spec, agent, ppo, embeddings, update)
                if stall_scheduling and activation_record:
                    write_json(report_path.parent / "activation.json", activation_record)
                write_json(output / "curriculum" / "state.json", runtime.curriculum.state_dict())
                if stall_scheduling:
                    decision["state"] = runtime.curriculum.state_dict()
                    decision["boundary_completed"] = True
                    write_json(curriculum_path, decision)
                    if activation_record or decision.get('feedback_deferred'):
                        from .agent_feedback import export_trace, feedback_destination
                        export_trace(cfg, feedback_destination(cfg, output, update))
                publish_status(cfg, curriculum=runtime.curriculum.summary(),
                    curriculum_progress=runtime.curriculum.promotion_progress(),
                    latest_curriculum_evaluation=last_curriculum_eval,
                    last_trial_effect=runtime.curriculum.state["last_trial_effect"])
            if world > 1: dist.barrier()
            from .branch_trials import boundary_handoff
            if rank == 0 and not cfg.get('_agent_branch'):
                from . import course_origin
                if course_origin.options(cfg) and decision['action'] in ('promote', 'increase_distance'):
                    course_origin.pin_anchor(cfg, torch.load(output/'latest.pt', map_location='cpu', weights_only=False))
            return boundary_handoff(cfg, output, update, rank)
        update = start
        # A checkpoint can precede its evaluation/feedback. Finish that boundary
        # before collecting data, reusing immutable reports after interruptions.
        unfinished_stall_boundary = (hasattr(runtime, "curriculum") and runtime.curriculum.stall_scheduling
            and runtime.curriculum.state["last_boundary_completed_update"] < update)
        if rsl_backend and saved and update > 0 and (
                schedule.due(update) or update % cfg["eval_every"] == 0) and (
                unfinished_stall_boundary or not (
                    hasattr(runtime, "curriculum") and runtime.curriculum.state["last_review_update"] == update
                    and not schedule.due(update))):
            if complete_boundary(update, schedule.due(update), training_complete(cfg, update, schedule.total)):
                return
        from . import course_origin
        if course_origin.options(cfg) and not cfg.get('_agent_branch'):
            if rank == 0:
                course_origin.pin_startup(cfg, resumed=saved is not None)
            if world > 1: dist.barrier()
            if update > 0 and runtime.curriculum.state.get('recovery_required'):
                from .branch_trials import boundary_handoff
                if boundary_handoff(cfg, output, update, rank):
                    return
        if early_stopped(cfg, output, runtime, update, rank):
            return
        while not training_complete(cfg, update, schedule.total):
            update += 1
            began = time.monotonic(); buffer.reset()
            if curriculum_stats: curriculum_stats.begin_rollout(update)
            total_rewards = torch.zeros(len(runtime.groups), device=cfg["device"])
            ends = torch.zeros_like(total_rewards); wins = torch.zeros_like(ends)
            full_ends = torch.zeros_like(ends)
            for step in range(cfg["rollout_steps"]):
                embedding_batch = task_embeddings if constant_inputs else embeddings[ids]
                actions, logp, values = agent.act(obs, embedding_batch, ids)
                result = transition(runtime, spec, actions)
                if success_archive:
                    success_archive.observe(result, actions, update)
                if episode_stats:
                    episode_stats.observe(result)
                if curriculum_stats:
                    curriculum_stats.observe(result)
                next_values = agent.value(result["terminal_observations"],
                                          task_embeddings if constant_inputs else embeddings[ids], ids)
                buffer.add(observations=obs, task_ids=ids, actions=actions, log_probs=logp, values=values,
                    rewards=result["rewards"], terminated=result["terminated"], truncated=result["truncated"], next_values=next_values)
                for gi in range(len(runtime.groups)):
                    mask = task_masks[gi] if constant_inputs else ids == gi
                    total_rewards[gi] += result["rewards"][mask].mean()
                    ends[gi] += (result["terminated"] | result["truncated"])[mask].sum()
                    full_ends[gi] += ((result["terminated"] | result["truncated"])[mask]
                                     & (runtime.groups[gi].episode_length_buf >= cfg["horizon"])).sum()
                    wins[gi] += result["success"][mask].sum()
                reset_groups = reset_done(runtime, result)
                if success_archive and reset_groups:
                    success_archive.reset_done(result)
                obs = post_reset_observations(runtime, spec, result, reset_groups)
            sampled = time.monotonic()
            # Right after a promotion only the critic trains (curriculum.critic_warmup_updates).
            if hasattr(runtime, "curriculum") and runtime.curriculum.critic_warmup_due(update):
                metrics = ppo.update(buffer, embeddings, freeze_actor=True)
            else:
                metrics = ppo.update(buffer, embeddings)
            elapsed = time.monotonic() - began
            episode_summary = episode_stats.finish_rollout() if episode_stats else None
            curriculum_training = curriculum_stats.finish_rollout(update) if curriculum_stats else None
            if world > 1:
                dist.all_reduce(total_rewards); total_rewards /= world
                dist.all_reduce(ends); dist.all_reduce(wins)
                dist.all_reduce(full_ends)
            schedule.advance(ends.long().tolist(), control_steps=cfg["rollout_steps"], full_completed_counts=full_ends.long().tolist())
            feedback_due = schedule.due(update)
            final_update = training_complete(cfg, update, schedule.total)
            row = {"schema_version": "cadre.update.v1", "backend": backend_name(cfg), "update": update, "global_environment_steps": update * world * len(ids) * cfg["rollout_steps"],
                   "native_success_namespace": native_namespace(cfg),
                   "descriptor_hash": digest({g.task["task_id"]: g.bridge.descriptor for g in runtime.groups}),
                   "rollout_seconds": sampled - began, "update_seconds": elapsed, "ppo": metrics,
                   "feedback_due": feedback_due, "feedback_schedule": schedule.state_dict(),
                   "training_budget_reached": final_update,
                   "tasks": [{"task_id": g.task["task_id"], "mean_step_reward": float(total_rewards[i]/cfg["rollout_steps"]),
                              "completed_episodes": int(ends[i]), "native_successes": int(wins[i]),
                              "completed_training_episodes_total": schedule.total[g.task["task_id"]],
                              "episodes_since_feedback": schedule.since_feedback[g.task["task_id"]]} for i,g in enumerate(runtime.groups)]}
            if episode_stats:
                row["episode_statistics"] = episode_summary
            if hasattr(runtime, "curriculum"):
                row["curriculum"] = runtime.curriculum.summary()
                row["curriculum_training"] = curriculum_training
                row["curriculum_progress"] = runtime.curriculum.promotion_progress()
                row["latest_curriculum_evaluation"] = last_curriculum_eval
            if rank == 0 and cfg["policy"].get("conditioning") == "state_only" and (update == 1 or update % 100 == 0):
                from .policy_checks import collect_input_diagnostics
                writer.append("policy_inputs", {"update": update,
                    **collect_input_diagnostics(agent, obs, embeddings, ids)})
            writer.append("updates", row)
            if success_archive:
                success_archive.publish()
            if rank == 0:
                rsl_scalars = iteration_metrics(row, cfg, agent) if rsl_backend else {}
                if rsl_backend and cfg["telemetry"].get("iteration_console", True):
                    print_iteration(row, cfg, rsl_scalars)
                else:
                    print(json.dumps({"update": update, "seconds": elapsed, "optimizer_steps": metrics["optimizer_steps"]}), flush=True)
                if tb:
                    for name, value in rsl_scalars.items(): tb.add_scalar(name, value, update)
                    tb.add_scalar("timing/update_seconds", elapsed, update)
                    tb.add_scalar("timing/rollout_seconds", sampled - began, update)
                    for task in row["tasks"]:
                        tb.add_scalar("reward/" + task["task_id"], task["mean_step_reward"], update)
                        tb.add_scalar("training_episodes/" + task["task_id"], task["completed_training_episodes_total"], update)
                        tb.add_scalar("episodes_since_feedback/" + task["task_id"], task["episodes_since_feedback"], update)
                    tb.flush()
                if wandb_run:
                    wandb_run.log({"train_update": update, "global_environment_steps": row["global_environment_steps"],
                        "timing/update_seconds": elapsed,
                        "timing/rollout_seconds": sampled - began,
                        **{"reward/" + task["task_id"]: task["mean_step_reward"] for task in row["tasks"]},
                        **{"training_episodes/" + task["task_id"]: task["completed_training_episodes_total"] for task in row["tasks"]},
                        **{"episodes_since_feedback/" + task["task_id"]: task["episodes_since_feedback"] for task in row["tasks"]},
                        **{"ppo/" + key: val for key, val in metrics.items() if isinstance(val, (int, float))},
                        **rsl_scalars})
                if getattr(runtime, "entry_states", None) is not None and update % cfg["eval_every"] == 0:
                    # The course's evaluation pool is frozen before the checkpoint its evaluation reads.
                    runtime.entry_states.freeze_if_due(runtime.curriculum, output, update)
                save_checkpoint(output / "latest.pt", cfg, runtime, spec, agent, ppo, embeddings, update)
                publish_status(cfg, status="running", last_logged_update=update, pending_feedback_update=None,
                               state_dimension=spec.dimension, language_dimension=embeddings.shape[1],
                               **({"curriculum": runtime.curriculum.summary(),
                                   "curriculum_training": curriculum_training,
                                   "curriculum_progress": runtime.curriculum.promotion_progress(),
                                   "latest_curriculum_evaluation": last_curriculum_eval}
                                  if hasattr(runtime, "curriculum") else {}))
                if cfg.get("checkpoint_every") and update % cfg["checkpoint_every"] == 0:
                    import shutil
                    archive = output / "checkpoints" / f"update_{update:06d}.pt"
                    archive.parent.mkdir(exist_ok=True)
                    if not archive.exists(): shutil.copy2(output / "latest.pt", archive)
            if feedback_due or update % cfg["eval_every"] == 0 or final_update:
                if complete_boundary(update, feedback_due, final_update):
                    return
                if early_stopped(cfg, output, runtime, update, rank):
                    return
        # A failure may occur after the final checkpoint but before evaluation.
        # Resuming an already-reached episode budget must still finish that evaluation.
        if rank == 0:
            evaluate_training_checkpoint(cfg, output, update)
        if world > 1: dist.barrier()
        import hashlib
        checksum = hashlib.sha256()
        for name, tensor in sorted(agent.state_dict().items()):
            checksum.update(name.encode()); checksum.update(tensor.detach().cpu().contiguous().numpy().tobytes())
        hashes = [checksum.hexdigest()]
        if world > 1:
            hashes = [None] * world
            dist.all_gather_object(hashes, checksum.hexdigest())
            if len(set(hashes)) != 1:
                raise RuntimeError("Distributed policy/PopArt state diverged across ranks")
        if rank == 0: publish_status(cfg, status="completed", last_logged_update=update, pending_feedback_update=None)
        if rank == 0: write_json(output / "complete.json", {"updates": update, "backend": backend_name(cfg),
            "policy_hashes_by_rank": hashes, "gpu_physics": True,
            "stopping": cfg.get("stopping", {"mode": "updates", "updates": cfg["updates"]}),
            "completed_training_episodes_by_task": schedule.total, "evaluation_episodes_counted": False})
    except BaseException:
        # Persist the original failure before NCCL/Kit cleanup, which can wait
        # indefinitely while other ranks are still at the evaluation barrier.
        import traceback
        failure = {"mode": "train", "traceback": traceback.format_exc()}
        write_json(output / f"failed_train_rank_{rank}.json", failure)
        current = ({"curriculum": runtime.curriculum.summary(),
            "curriculum_progress": runtime.curriculum.promotion_progress(),
            "latest_curriculum_evaluation": last_curriculum_eval,
            "last_trial_effect": runtime.curriculum.state["last_trial_effect"]}
            if hasattr(runtime, "curriculum") else {})
        publish_status(cfg, status="failed", error=failure, **current)
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
    finally:
        writer.close()
        if tb: tb.close()
        if wandb_run: wandb_run.finish()
        runtime.close()
        if dist.is_initialized(): dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--mode", choices=("preflight", "smoke", "train", "evaluate"), default="preflight")
    parser.add_argument("--checkpoint")
    parser.add_argument("--resume")
    args = parser.parse_args()
    cfg = load(args.config)
    if cfg.get("debug_stack_seconds"):
        import faulthandler
        faulthandler.dump_traceback_later(cfg["debug_stack_seconds"], repeat=True)
    if args.mode == "preflight":
        print(json.dumps(preflight(cfg), indent=2)); return
    if args.mode == "evaluate" and not args.checkpoint:
        parser.error("evaluate requires --checkpoint")
    local_rank = int(os.getenv("LOCAL_RANK", "0"))
    if int(os.getenv("WORLD_SIZE", "1")) > 1:
        cfg["device"] = f"cuda:{local_rank}"
    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    if Path("/etc/vulkan/icd.d/nvidia_icd.json").is_file():
        os.environ.setdefault("VK_ICD_FILENAMES", "/etc/vulkan/icd.d/nvidia_icd.json")
        os.environ.setdefault("VK_DRIVER_FILES", os.environ["VK_ICD_FILENAMES"])
    upstream = cfg.get("agent_runtime", {}).get("upstream_source",
        str(ROOT / "third_party/robotlearninglab/source/isaaclab_playground"))
    sys.path.insert(0, str(upstream))
    from isaaclab.app import AppLauncher
    kit_logs = path(cfg["output"]) / "kit_logs"
    kit_logs.mkdir(parents=True, exist_ok=True)
    kit_log = kit_logs / f"{args.mode}_rank_{local_rank}_{os.getpid()}.log"
    launcher = AppLauncher({"headless": True, "device": cfg["device"],
                            "enable_cameras": cfg["render"]["enabled"], "distributed": False,
                            "multi_gpu": False, "fast_shutdown": True,
                            "kit_args": "--/validate/p2p/enabled=false --/validate/iommu/enabled=false "
                                        + f"--/log/file={kit_log}"})
    try:
        if args.mode == "evaluate": evaluate(cfg, path(args.checkpoint))
        else: train(cfg, args.resume)
    except BaseException:
        import traceback
        traceback.print_exc()
        sys.stderr.flush()
        output = path(cfg["output"])
        output.mkdir(parents=True, exist_ok=True)
        (output / f"failed_{args.mode}_rank_{os.getenv('RANK', '0')}.json").write_text(
            json.dumps({"mode": args.mode, "traceback": traceback.format_exc()}, indent=2))
        # Kit's fast shutdown exits with code 0; a failed run must retain a
        # nonzero exit status for torchrun and independent evaluation callers.
        os._exit(1)
    finally:
        launcher.app.close()


if __name__ == "__main__":
    main()
