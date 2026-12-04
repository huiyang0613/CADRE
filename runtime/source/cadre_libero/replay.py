"""Render archived evaluations or collect and replay new stochastic successes."""
from __future__ import annotations

import argparse
import copy
import gzip
import hashlib
import html
import json
import math
from pathlib import Path

from cadre.framework.config import load, path, digest


def sample_successes(cfg):
    """Freeze a policy and retain exact physical trajectories of new successes.

    Training metrics alone cannot reconstruct old episodes. These samples are
    explicitly separate stochastic evaluations, with the unchanged native goal.
    Capture poses before reset; replaying poses later avoids action-replay drift.
    """
    import torch
    from cadre.framework.train import initialize, observations, transition
    from .bridge import portable_state
    from cadre.models.multitask_actor_critic import MultiTaskActorCritic
    from cadre.training.records import write_json

    root = path(cfg["output"])
    if (root / "samples.json").exists():
        raise ValueError("Success sample collection already exists")
    options = cfg["replay"]
    saved = torch.load(path(options["checkpoint"]), map_location="cpu", weights_only=False)
    if cfg["tasks"] != saved["config"]["tasks"]:
        raise ValueError("Sampling must preserve checkpoint task order")
    torch.manual_seed(cfg["seed"])
    torch.cuda.manual_seed_all(cfg["seed"])
    cfg["training_episode_mode"] = "native_termination"
    runtime, spec = initialize(cfg, saved["descriptors"])
    if spec.to_dict() != saved["observation_spec"]:
        raise ValueError("Sampling observation schema changed")
    embeddings = saved["embeddings"].to(cfg["device"])
    agent = MultiTaskActorCritic(spec.dimension, embeddings.shape[1], len(runtime.groups),
        hidden_sizes=tuple(cfg["policy"]["hidden_sizes"]), device=cfg["device"], popart=cfg["popart"])
    agent.load_state_dict(saved["agent"]); agent.eval()
    n = cfg["envs_per_task"]
    ids = torch.arange(len(runtime.groups), device=cfg["device"]).repeat_interleave(n)
    alive = torch.ones(len(ids), device=cfg["device"], dtype=torch.bool)
    outcomes = torch.zeros_like(alive)
    lengths = torch.zeros_like(ids)
    histories, layouts, initial_success, records = [], [], [], []
    actions_history = torch.empty((cfg["horizon"], len(ids), 7))

    def physical(group):
        parts, layout = [], []
        for kind, assets in (("articulation", group.scene.articulations), ("rigid", group.scene.rigid_objects)):
            for name, asset in assets.items():
                state = asset.data.root_state_w.clone()
                state[:, :3] -= group.scene.env_origins
                joints = asset.num_joints if kind == "articulation" else 0
                parts.extend([state, asset.data.joint_pos, asset.data.joint_vel] if joints else [state])
                layout.append({"name": name, "kind": kind, "joints": joints})
        return torch.cat(parts, -1).cpu(), layout

    try:
        for group in runtime.groups:
            first, layout = physical(group)
            history = torch.empty((cfg["horizon"] + 1, n, first.shape[-1]))
            history[0] = first
            histories.append(history); layouts.append(layout)
            initial_success.append(group.native_success(group.bridge.snapshot()).cpu())
        obs = observations(runtime, spec)
        with torch.inference_mode():
            for step in range(1, cfg["horizon"] + 1):
                actions, _, _ = agent.act(obs, embeddings[ids], ids, deterministic=False)
                actions_history[step - 1] = actions.cpu()
                result = transition(runtime, spec, actions, inactive=~alive)
                new_success = result["success"] & alive
                outcomes |= new_success
                lengths += alive.long()
                for gi, group in enumerate(runtime.groups):
                    histories[gi][step], _ = physical(group)
                    for ei in new_success[gi*n:(gi+1)*n].nonzero().flatten().tolist():
                        if bool(initial_success[gi][ei]):
                            continue
                        if sum(r["task_index"] == gi for r in records) >= options.get("videos_per_task", 3):
                            continue
                        state = result["states"][gi]
                        record = {"task_index": gi, "task_id": group.task["task_id"], "environment_index": ei,
                            "steps": step, "native_success": True, "native_success_at_initialization": False,
                            "terminal_state": portable_state(state, ei),
                            "native_contacts_at_success": [list(pair) for pair, flags in state.get("native_contacts", {}).items()
                                                            if bool(flags[ei])],
                            "native_contract": group.native_goals.metadata(), "control_dt": group.step_dt,
                            "trajectory": f"task_{gi:03d}_env_{ei:04d}.pt"}
                        records.append(record)
                alive &= ~(result["terminated"] | result["truncated"])
                obs = result["terminal_observations"]
                if step % 25 == 0 or not bool(alive.any()):
                    print(json.dumps({"sample_step": step, "successes_per_task": outcomes.reshape(-1, n).sum(1).tolist()}), flush=True)
                if not bool(alive.any()):
                    break
        for record in records:
            gi, ei, steps = record["task_index"], record["environment_index"], record["steps"]
            torch.save({"schema_version": "cadre.isaac_physical_replay.v1", "metadata": record,
                "layout": layouts[gi], "physical_states": histories[gi][:steps+1, ei].clone(),
                "policy_actions": actions_history[:steps, gi*n+ei].clone()}, root / record["trajectory"])
        report = {"method": "new_stochastic_evaluation", "update": saved["update"],
            "checkpoint": options["checkpoint"], "descriptor_hash": saved["descriptor_hash"], "seed": cfg["seed"],
            "historical_training_episode": False, "selection": "first successes per task, excluding initially successful worlds",
            "tasks": [{"task_id": group.task["task_id"], "sampled_episodes": n,
                "native_successes": int(outcomes[gi*n:(gi+1)*n].sum()),
                "initially_successful_worlds": int(initial_success[gi].sum()),
                "mean_episode_steps": float(lengths[gi*n:(gi+1)*n].float().mean())}
                for gi, group in enumerate(runtime.groups)], "videos_selected": records}
        write_json(root / "samples.json", report)
        write_json(root / "sample_config.json", cfg)
        return report
    finally:
        runtime.close()


def render_states(cfg):
    """Render recorded physical poses without rerunning actions or physics."""
    import imageio.v2 as imageio
    import torch
    from cadre.framework.train import initialize
    from cadre.training.records import write_json

    source = path(cfg["replay"]["sample_dir"])
    report = json.loads((source / "samples.json").read_text())
    saved = torch.load(path(report["checkpoint"]), map_location="cpu", weights_only=False)
    if saved["update"] != report["update"] or saved["descriptor_hash"] != report["descriptor_hash"]:
        raise ValueError("Samples and checkpoint differ")
    root = path(cfg["output"])
    if (root / "render_report.json").exists():
        raise ValueError("Rendered collection already exists")
    if cfg["envs_per_task"] != 1 or cfg["tasks"] != saved["config"]["tasks"]:
        raise ValueError("State rendering uses one world per original task")
    runtime, _ = initialize(cfg, saved["descriptors"])
    records = []
    try:
        for entry in report["videos_selected"]:
            trajectory = torch.load(source / entry["trajectory"], weights_only=False, map_location="cpu")
            group = runtime.groups[entry["task_index"]]
            camera = group.scene["agentview_cam"]
            filename = Path(entry["trajectory"]).with_suffix(".mp4").name
            maximum_error = 0.
            with imageio.get_writer(root / filename, fps=round(1 / entry["control_dt"]), macro_block_size=1) as writer:
                for step, flat_cpu in enumerate(trajectory["physical_states"]):
                    flat, cursor = flat_cpu.to(cfg["device"]), 0
                    checks = []
                    for item in trajectory["layout"]:
                        asset = group.scene[item["name"]]
                        state = flat[cursor:cursor+13].reshape(1, 13).clone(); cursor += 13
                        state[:, :3] += group.scene.env_origins
                        asset.write_root_state_to_sim(state)
                        checks.append((asset, state[:, :7].clone()))
                        joints = item["joints"]
                        if joints:
                            q = flat[cursor:cursor+joints].reshape(1, -1); cursor += joints
                            qvel = flat[cursor:cursor+joints].reshape(1, -1); cursor += joints
                            asset.write_joint_state_to_sim(q, qvel)
                    runtime.sim.render()  # Updates articulation kinematics; no physics step.
                    group.scene.update(group.step_dt)
                    for asset, pose in checks:
                        maximum_error = max(maximum_error, float((asset.data.root_state_w[:, :7] - pose).abs().max()))
                    camera.update(max(group.step_dt, camera.cfg.update_period), force_recompute=True)
                    frame = camera.data.output["rgb"][0, ..., :3].cpu().numpy()
                    writer.append_data(frame)
                    if step in (0, entry["steps"] // 2, entry["steps"]):
                        imageio.imwrite(root / f'{Path(filename).stem}_step_{step:03d}.png', frame)
            record = {**entry, "video": filename, "frames": entry["steps"] + 1,
                "max_root_pose_copy_error": maximum_error,
                "render_method": "recorded_physical_states_no_resimulation",
                "success_source": "original_sampled_transition_not_recomputed_during_render"}
            records.append(record)
            print(json.dumps({"rendered": filename, "steps": entry["steps"], "pose_error": maximum_error}), flush=True)
        rendered = {**report, "videos": records}
        write_json(root / "render_report.json", rendered)
        summary = '<table><tr><th>Task</th><th>Successes / sampled episodes</th></tr>' + ''.join(
            f'<tr><td>{html.escape(t["task_id"])}</td><td>{t["native_successes"]} / {t["sampled_episodes"]}</td></tr>'
            for t in report["tasks"]) + '</table>'
        cards = [f'<article><h2>{html.escape(r["task_id"])}</h2><p>World {r["environment_index"]} · '
                 f'{r["steps"]} control steps · native success</p><video controls preload="metadata" src="{r["video"]}"></video></article>'
                 for r in records]
        (root / "index.html").write_text('<!doctype html><meta charset="utf-8"><title>Successful episodes</title>'
            '<style>body{font:16px sans-serif;margin:24px}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(360px,1fr));gap:20px}video{width:100%}td,th{padding:8px;border-bottom:1px solid #ddd;text-align:left}h2{font-size:17px;overflow-wrap:anywhere}</style>'
            f'<h1>Checkpoint {report["update"]}: successful episodes</h1><p>New stochastic episodes of the fixed checkpoint; '
            'these are selected successes, not an average success rate and not training episodes. Every control step is '
            'rendered from its recorded state, including the first frame. Success is the native criterion at sampling time. '
            '<a href="render_report.json">Sample counts and verification report</a></p>' + summary + '<main>'
            + ''.join(cards) + '</main>')
        return rendered
    finally:
        runtime.close()


def render(cfg):
    import imageio.v2 as imageio
    import torch
    from cadre.framework.train import initialize, observations
    from .bridge import portable_state
    from cadre.models.multitask_actor_critic import MultiTaskActorCritic
    from cadre.training.records import write_json

    options = cfg["replay"]
    source = path(options["evaluation_dir"])
    saved = torch.load(path(options["checkpoint"]), map_location="cpu", weights_only=False)
    evaluation = json.loads((source / "report.json").read_text())
    if evaluation["update"] != saved["update"] or evaluation["descriptor_hash"] != saved["descriptor_hash"]:
        raise ValueError("Archived evaluation and checkpoint do not match")
    if cfg["tasks"] != saved["config"]["tasks"]:
        raise ValueError("Preserve task order, environment count and evaluation seed when replaying")
    if cfg["seed"] != saved["config"]["seed"] + 100000 or cfg["envs_per_task"] != saved["config"]["eval_episodes"]:
        raise ValueError("Replay must preserve original evaluation initialization")
    trajectories = {}
    for gi in range(len(cfg["tasks"])):
        for ei in range(cfg["envs_per_task"]):
            filename = source / f"task_{gi:03d}_episode_{ei:03d}.jsonl.gz"
            with gzip.open(filename, "rt") as handle:
                trajectories[gi, ei] = [json.loads(line) for line in handle]
    gi, episodes = options["task_index"], options["episodes"]
    root = path(cfg["output"])
    if (root / "report.json").exists():
        raise ValueError("Replay already exists; preserve its evidence")
    root.mkdir(parents=True, exist_ok=True)
    write_json(root / "config.json", cfg)
    runtime, spec = initialize(cfg, saved["descriptors"])
    embeddings = saved["embeddings"].to(cfg["device"])
    agent = MultiTaskActorCritic(spec.dimension, embeddings.shape[1], len(runtime.groups),
        hidden_sizes=tuple(cfg["policy"]["hidden_sizes"]), device=cfg["device"], popart=cfg["popart"])
    agent.load_state_dict(saved["agent"]); agent.eval()
    ids = torch.arange(len(runtime.groups), device=cfg["device"]).repeat_interleave(cfg["envs_per_task"])
    group = runtime.groups[gi]
    camera = group.scene["agentview_cam"]
    base_position = camera.data.pos_w.clone()
    base_orientation = camera.data.quat_w_ros.clone()
    writers = {}
    records = {ei: {"episode_index": ei, "source_trajectory": str(source / f"task_{gi:03d}_episode_{ei:03d}.jsonl.gz"),
        "steps": len(trajectories[gi, ei]) - 1, "max_position_error_m": 0., "max_rotation_element_error": 0.,
        "max_aperture_error": 0., "native_mismatch_steps": [], "measurements": []} for ei in episodes}

    def compare(ei, step, state, native=None):
        original = trajectories[gi, ei][step]
        record = records[ei]
        fields = [(state["bodies"][name]["position"], body["position"]) for name, body in original["state"]["bodies"].items()]
        fields.append((state["gripper"]["position"], original["state"]["gripper"]["position"]))
        error = max(float(torch.linalg.vector_norm(torch.tensor(a) - torch.tensor(b))) for a, b in fields)
        record["max_position_error_m"] = max(record["max_position_error_m"], error)
        rotation_error = max(float((torch.tensor(state["bodies"][name]["rotation"]) - torch.tensor(body["rotation"])).abs().max())
                             for name, body in original["state"]["bodies"].items())
        record["max_rotation_element_error"] = max(record["max_rotation_element_error"], rotation_error)
        record["max_aperture_error"] = max(record["max_aperture_error"], abs(
            state["gripper"]["aperture_fraction"] - original["state"]["gripper"]["aperture_fraction"]))
        if step and native != original["native_success"]:
            record["native_mismatch_steps"].append(step)
        return error

    try:
        initial = group.bridge.snapshot()
        for ei in episodes:
            if compare(ei, 0, portable_state(initial, ei)) > options["position_tolerance_m"]:
                raise ValueError("Replay initialization does not match the archived trajectory")
            filename = root / f"task_{gi:03d}_episode_{ei:03d}.mp4"
            writers[ei] = imageio.get_writer(filename, fps=round(1 / group.step_dt), macro_block_size=1)
            records[ei]["video"] = filename.name
        goal = group.cfg.libero_config.goals[0]
        for step in range(1, max(r["steps"] for r in records.values()) + 1):
            # Original evaluation keeps stepping terminal worlds with the
            # checkpoint policy. Preserve that behavior and the batched PhysX
            # workload; substitute recorded actions wherever they exist.
            actions, _, _ = agent.act(observations(runtime, spec), embeddings[ids], ids, deterministic=True)
            for (task_index, ei), rows in trajectories.items():
                if step < len(rows):
                    actions[task_index * cfg["envs_per_task"] + ei] = torch.tensor(rows[step]["action"], device=cfg["device"])
            runtime.advance(actions)
            state, native = group.bridge.snapshot(), group.native_success()
            for ei in episodes:
                if step > records[ei]["steps"]:
                    continue
                portable = portable_state(state, ei)
                error = compare(ei, step, portable, bool(native[ei]))
                difference = group.scene[goal["ref_obj"]].data.root_pos_w[ei] - group.scene[goal["target"]].data.root_pos_w[ei]
                force = group.scene[f"contact_{goal['target']}_{goal['ref_obj']}"].data.force_matrix_w[ei]
                records[ei]["measurements"].append({"step": step, "position_error_m": error,
                    "native_success": bool(native[ei]), "xy_distance_m": float(difference[:2].norm()),
                    "absolute_height_difference_m": float(difference[2].abs()),
                    "contact_force_norm_N": float(force.norm()),
                    "aperture_fraction": portable["gripper"]["aperture_fraction"]})
                # Reuse the fixed agent-view camera, translating it to the
                # selected world. Rendering does not advance physical time.
                position = base_position + group.scene.env_origins[ei] - group.scene.env_origins[0]
                camera.set_world_poses(position, base_orientation, convention="ros")
                runtime.sim.render()
                camera.update(max(group.step_dt, camera.cfg.update_period), force_recompute=True)
                frame = camera.data.output["rgb"][0, ..., :3].cpu().numpy()
                writers[ei].append_data(frame)
                if step in (1, records[ei]["steps"] // 2, records[ei]["steps"]):
                    imageio.imwrite(root / f"episode_{ei:03d}_step_{step:03d}.png", frame)
            if step % 20 == 0:
                print(json.dumps({"replay_step": step, "max_position_error_m": max(r["max_position_error_m"] for r in records.values())}), flush=True)
        for record in records.values():
            record["state_replay_verified"] = (record["max_position_error_m"] <= options["position_tolerance_m"]
                and record["max_aperture_error"] <= .001 and record["max_rotation_element_error"] <= .001
                and not record["native_mismatch_steps"])
        report = {"source_update": saved["update"], "checkpoint": options["checkpoint"],
                  "descriptor_hash": digest(saved["descriptors"]), "method": "archived_action_replay",
                  "terminal_world_actions": "checkpoint_policy_as_in_original_evaluation",
                  "fps": round(1 / group.step_dt), "task_id": group.task["task_id"],
                  "native_goal": goal, "episodes": list(records.values())}
        write_json(root / "report.json", report)
        cards = []
        for record in records.values():
            ei = record["episode_index"]
            status = "states and native success verified" if record["state_replay_verified"] else "replay differs; see the report"
            cards.append(f'<article><h2>Episode {ei}</h2><p>{record["steps"]} steps · {record["steps"] * group.step_dt:.2f} s · {status}</p>'
                         f'<video controls preload="metadata" src="{html.escape(record["video"])}"></video></article>')
        (root / "index.html").write_text('<!doctype html><meta charset="utf-8"><title>Successful episodes</title>'
            '<style>body{font:16px sans-serif;margin:24px}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(360px,1fr));gap:20px}video{width:100%}</style>'
            f'<h1>Update {saved["update"]}: native successes</h1>'
            '<p>Re-rendered with the original evaluation actions; every archived state is checked. Each video runs from '
            'action 1 to the original success step, with every control step. <a href="report.json">Replay report</a></p><main>' + ''.join(cards) + '</main>')
        return report
    finally:
        for writer in writers.values(): writer.close()
        runtime.close()


PROBE_TOLERANCES = {"position_tolerance_m": .002, "rotation_tolerance": .001,
    "aperture_tolerance": .001, "joint_tolerance": .0001,
    "velocity_tolerance": .001, "force_tolerance": .01, "numeric_tolerance": .00001}


def validate_probe_request(request):
    """Validate executable bounded actions; portable poses are never a reset API."""
    required = {"eval_config", "checkpoint", "evaluation_dir", "trajectory", "task_id",
                "start_step", "actions", "source_evidence_refs", "branch"}
    if not isinstance(request, dict) or not required <= request.keys():
        raise ValueError("Physical probe requires source evaluation, checkpoint, trajectory and actions")
    if request.keys() - required - PROBE_TOLERANCES.keys() - {"request_id"}:
        raise ValueError("Unknown physical probe option")
    result = {**PROBE_TOLERANCES, **copy.deepcopy(request)}
    for name in ("eval_config", "checkpoint", "evaluation_dir", "trajectory", "task_id"):
        if not isinstance(result[name], str) or not result[name].strip():
            raise ValueError(f"Physical probe {name} must be a nonempty string")
    if result["branch"] not in ("baseline", "intervention"):
        raise ValueError("Physical probe runs exactly one baseline or intervention branch per process")
    if type(result["start_step"]) is not int or result["start_step"] < 0:
        raise ValueError("Physical probe start_step must be a nonnegative integer")
    actions = result["actions"]
    if not isinstance(actions, list) or not 1 <= len(actions) <= 30:
        raise ValueError("Physical probe needs 1 to 30 action steps")
    for action in actions:
        if not isinstance(action, list) or len(action) != 7 or any(
            type(v) not in (int, float) or not math.isfinite(v) or not -1 <= v <= 1 for v in action):
            raise ValueError("Probe actions must be finite 7D vectors within [-1, 1]")
    refs = result["source_evidence_refs"]
    if not isinstance(refs, list) or any(not isinstance(v, str) or not v for v in refs) or len(set(refs)) != len(refs):
        raise ValueError("Physical probe requires distinct source evidence references")
    for name in PROBE_TOLERANCES:
        if type(result[name]) not in (int, float) or not math.isfinite(result[name]) or result[name] <= 0:
            raise ValueError(f"Physical probe {name} must be finite and positive")
    return result


def compare_probe_state(actual, archived, options):
    """Compare all archived observations, including pose, joints and contact state.

    This checks observable replay consistency, not hidden solver/contact caches or
    a restored simulator checkpoint. Missing and non-finite values fail closed.
    """
    limits = {**PROBE_TOLERANCES, **options}
    errors, mismatches = {}, []

    def fail(pointer, reason, **extra):
        mismatches.append({"path": pointer, "reason": reason, **extra})

    def walk(a, b, pointer, tolerance):
        if isinstance(b, dict):
            if not isinstance(a, dict):
                fail(pointer, "type_mismatch"); return
            for key, value in b.items():
                name = pointer + "/" + str(key).replace("~", "~0").replace("/", "~1")
                if key not in a:
                    fail(name, "missing_observation"); continue
                category = tolerance
                if key == "joints": category = "joint_tolerance"
                elif "rotation" in key: category = "rotation_tolerance"
                elif "position" in key or key in ("corners", "half_size"): category = "position_tolerance_m"
                elif "velocity" in key: category = "velocity_tolerance"
                elif "force" in key: category = "force_tolerance"
                elif key == "aperture_fraction": category = "aperture_tolerance"
                if key in ("contacts", "support_contacts", "native_contacts"):
                    try: matched = {tuple(x) for x in a[key]} == {tuple(x) for x in value}
                    except (TypeError, ValueError): matched = False
                    if not matched: fail(name, "contact_mismatch")
                else:
                    walk(a[key], value, name, category)
        elif isinstance(b, list):
            if not isinstance(a, list) or len(a) != len(b):
                fail(pointer, "shape_mismatch"); return
            if tolerance == "position_tolerance_m" and len(b) == 3 and all(type(v) in (float, int) for v in [*a, *b]):
                error = math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))
                errors[tolerance] = max(errors.get(tolerance, 0.), error)
                if not math.isfinite(error) or error > limits[tolerance]:
                    fail(pointer, "numeric_mismatch", error=error if math.isfinite(error) else None, tolerance=limits[tolerance])
            else:
                for i, (x, y) in enumerate(zip(a, b)):
                    walk(x, y, pointer + f"/{i}", tolerance)
        elif type(b) in (int, float):
            if type(a) not in (int, float) or not math.isfinite(a) or not math.isfinite(b):
                fail(pointer, "nonfinite_or_type_mismatch"); return
            error = abs(a - b)
            errors[tolerance] = max(errors.get(tolerance, 0.), error)
            if error > limits[tolerance]:
                fail(pointer, "numeric_mismatch", error=error, tolerance=limits[tolerance])
        elif type(a) is not type(b) or a != b:
            fail(pointer, "value_mismatch")

    for key in ("bodies", "gripper", "joints", "sites", "finger_contacts", "contacts", "support_contacts"):
        if key not in archived:
            fail("/" + key, "missing_archived_observation")
    walk(actual, archived, "", "numeric_tolerance")
    return {"passed": not mismatches, "max_errors": errors, "mismatches": mismatches,
            "scope": "archived_portable_observations_only_not_full_simulator_state"}


def _file_sha256(filename):
    value = hashlib.sha256()
    with open(filename, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""): value.update(block)
    return value.hexdigest()


def _prepare_probe(cfg):
    import torch
    from cadre.framework.config import native_namespace
    request = validate_probe_request(cfg["replay"]["probe"])
    original = load(request["eval_config"])
    saved = torch.load(path(request["checkpoint"]), map_location="cpu", weights_only=False)
    if saved.get("schema_version") != "cadre.isaac_checkpoint.v1":
        raise ValueError("Physical probe requires an Isaac checkpoint")
    source = path(request["evaluation_dir"])
    evaluation = json.loads((source / "report.json").read_text())
    if (evaluation["update"] != saved["update"] or evaluation["descriptor_hash"] != saved["descriptor_hash"]
            or digest(saved["descriptors"]) != saved["descriptor_hash"]):
        raise ValueError("Probe evaluation and checkpoint differ")
    for key in ("tasks", "eval_episodes", "horizon", "controller", "physics", "simulation", "success",
                "policy", "popart", "runtime_optimizations", "constraint_program"):
        if original.get(key) != saved["config"].get(key):
            raise ValueError(f"Probe source evaluation changed checkpoint setting: {key}")
    if original["seed"] != saved["config"]["seed"] + 100000:
        raise ValueError("Probe must preserve the archived evaluation seed")
    if evaluation.get("native_success_namespace") != native_namespace(original):
        raise ValueError("Probe native success contract changed")
    gi = original["tasks"].index(request["task_id"])
    trajectory = path(request["trajectory"])
    expected = source / f"task_{gi:03d}_episode_000.jsonl.gz"
    if trajectory != expected.resolve() or trajectory not in {path(p) for p in evaluation["trajectories"]}:
        raise ValueError("Probe must use the archived target task's environment 0 trajectory")
    with gzip.open(trajectory, "rt") as handle:
        rows = [json.loads(line) for line in handle]
    if not rows or [r["control_step"] for r in rows] != list(range(len(rows))):
        raise ValueError("Probe source trajectory must have contiguous control steps from zero")
    expected_init = f"eval_seed_{original['seed']}_world_0"
    if any(r["task_id"] != request["task_id"] or r["update"] != saved["update"] or r.get("init_index") != expected_init for r in rows):
        raise ValueError("Probe source trajectory identity or initialization changed")
    start = request["start_step"]
    if start >= len(rows) or start + len(request["actions"]) > original["horizon"]:
        raise ValueError("Probe start or action horizon exceeds its archived evaluation")
    if any(r.get("terminated") or r.get("truncated") for r in rows[:start + 1]):
        raise ValueError("Probe cannot intervene after source episode termination")
    if not request["source_evidence_refs"]:
        ref = rows[start].get("evidence_ref")
        if not isinstance(ref, str) or not ref:
            raise ValueError("Probe starting row has no source evidence reference")
        request["source_evidence_refs"] = [ref]
    refs = {r.get("evidence_ref") for r in rows}
    if not set(request["source_evidence_refs"]) <= refs:
        raise ValueError("Probe source references must belong to its archived trajectory")
    for row in rows[1:start + 1]:
        validate_probe_request({**request, "actions": [row.get("action")]})
    manifest_file = source / "evidence_manifest.json"
    if manifest_file.exists():
        manifest = json.loads(manifest_file.read_text())
        if manifest["checkpoint_sha256"] != _file_sha256(path(request["checkpoint"])) or manifest["report_hash"] != digest(evaluation):
            raise ValueError("Probe archived evidence integrity check failed")
        entries = [r for r in manifest["trajectories"] if path(r["path"]) == trajectory]
        if len(entries) != 1 or entries[0]["sha256"] != _file_sha256(trajectory):
            raise ValueError("Probe archived trajectory changed")
    replay_cfg = copy.deepcopy(original)
    replay_cfg.update(output=cfg["output"], device=cfg["device"], envs_per_task=original["eval_episodes"],
                      training_episode_mode="native_termination")
    if not original["render"]["enabled"] or not cfg["render"]["enabled"]:
        raise ValueError("Physical probe preserves camera-enabled evaluation")
    # Diagnostics change evidence only; checkpoint descriptor programs and reward
    # semantics remain those of the source evaluation.
    replay_cfg.setdefault("constraint_program", {})["diagnostics_mode"] = "preserve_v1"
    return request, replay_cfg, saved, rows


def probe(cfg):
    """Run one real simulator branch from a checked seed/action-prefix replay."""
    import imageio.v2 as imageio
    import os
    import torch
    from cadre.framework.train import initialize, observations, transition
    from .bridge import portable_state
    from cadre.models.multitask_actor_critic import MultiTaskActorCritic
    from cadre.training.records import write_json
    if int(os.environ.get("RANK", "0")) != 0 or int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("Physical probe requires a fresh standalone process without distributed rank offsets")
    request, replay_cfg, saved, rows = _prepare_probe(cfg)
    root = path(cfg["output"])
    root.mkdir(parents=True, exist_ok=True)
    if any((root / name).exists() for name in ("probe_report.json", "trajectory.jsonl.gz", "video.mp4")):
        raise ValueError("Physical probe output already exists; preserve its evidence")
    write_json(root / "probe_config.json", {"runtime": replay_cfg, "request": request})
    runtime, writer, handle = None, None, None
    report = {"schema": "cadre.physical_probe.v1", "status": "running", "branch": request["branch"],
        "request": request, "source_update": saved["update"], "descriptor_hash": saved["descriptor_hash"],
        "method": "fresh_simulator_seed_and_archived_action_prefix",
        "restored_simulator_checkpoint": False, "matched_start_state": False,
        "learning_gain_established": False, "conclusion_scope": "local_observed_outcome_only",
        "limitation": "Portable observations exclude hidden solver state; matching observations do not prove full state equivalence. "
                      "Failure of one local action sequence does not establish physical infeasibility or a constraint error.",
        "requested_steps": len(request["actions"]), "executed_steps": 0, "prefix_verification": [],
        "prefix_source_refs": [], "trajectory": str(root / "trajectory.jsonl.gz"), "video": str(root / "video.mp4")}

    def portable_values(value):
        if isinstance(value, torch.Tensor): return value[0].detach().cpu().tolist() if value.ndim else value.item()
        if isinstance(value, dict): return {k: portable_values(v) for k, v in value.items()}
        if isinstance(value, (tuple, list)): return [portable_values(v) for v in value]
        return value

    try:
        runtime, spec = initialize(replay_cfg, saved["descriptors"])
        if spec.to_dict() != saved["observation_spec"]:
            raise ValueError("Physical probe observation schema changed")
        n = replay_cfg["envs_per_task"]
        gi = replay_cfg["tasks"].index(request["task_id"])
        key, group = gi * n, runtime.groups[gi]
        embeddings = saved["embeddings"].to(replay_cfg["device"])
        agent = MultiTaskActorCritic(spec.dimension, embeddings.shape[1], len(runtime.groups),
            hidden_sizes=tuple(replay_cfg["policy"]["hidden_sizes"]), device=replay_cfg["device"], popart=replay_cfg["popart"])
        agent.load_state_dict(saved["agent"]); agent.eval()
        ids = torch.arange(len(runtime.groups), device=replay_cfg["device"]).repeat_interleave(n)
        alive = torch.ones(len(ids), device=replay_cfg["device"], dtype=torch.bool)
        camera = group.scene.sensors.get("agentview_cam")
        if camera is None: raise RuntimeError("Physical probe requires representative environment 0 RGB")
        writer = imageio.get_writer(root / "video.mp4", fps=round(1 / group.step_dt), macro_block_size=1)
        handle = gzip.open(root / "trajectory.jsonl.gz", "wt")
        report.update(task_id=request["task_id"], seed=replay_cfg["seed"], envs_per_task=n, fps=round(1 / group.step_dt))
        native_at_start = None
        with torch.inference_mode():
            for step in range(request["start_step"] + len(request["actions"]) + 1):
                action, result = None, None
                if step:
                    actions, _, _ = agent.act(observations(runtime, spec), embeddings[ids], ids, deterministic=True)
                    if step <= request["start_step"]:
                        actions[key] = torch.tensor(rows[step]["action"], device=replay_cfg["device"])
                    elif request["branch"] == "intervention":
                        actions[key] = torch.tensor(request["actions"][step - request["start_step"] - 1], device=replay_cfg["device"])
                    action = actions[key].clamp(-1, 1).cpu().tolist()
                    result = transition(runtime, spec, actions, inactive=~alive)
                    snapshot = result["states"][gi]
                    native = bool(result["success"][key])
                else:
                    snapshot = group.bridge.snapshot()
                    native = bool((group.native_success(snapshot) if hasattr(group, "native_goals") else group.native_success())[0])
                physical = portable_state(snapshot, 0)
                ref = str(root.resolve() / "trajectory.jsonl.gz") + f":{step}"
                row = {"task_id": request["task_id"], "update": saved["update"], "control_step": step,
                    "evidence_ref": ref, "trajectory": "trajectory.jsonl.gz", "state": physical,
                    "action": action, "native_success": native, "probe_branch": request["branch"],
                    "probe_phase": "prefix" if step <= request["start_step"] else "branch",
                    "probe_local_step": step - request["start_step"],
                    "terminated": bool(result["terminated"][key]) if result else False,
                    "truncated": bool(result["truncated"][key]) if result else False}
                if result:
                    row.update(reward=float(result["rewards"][key]), interpreter=portable_values(result["info"][gi]))
                if step <= request["start_step"]:
                    row["source_evidence_ref"] = rows[step].get("evidence_ref")
                    report["prefix_source_refs"].append({"evidence_ref": ref, "source_evidence_ref": row["source_evidence_ref"]})
                    verification = compare_probe_state(physical, rows[step]["state"], request)
                    if step and (native != rows[step].get("native_success") or row["terminated"] != rows[step].get("terminated")
                                 or row["truncated"] != rows[step].get("truncated")):
                        verification["passed"] = False
                        verification["mismatches"].append({"path": "/episode_outcome", "reason": "outcome_mismatch"})
                    report["prefix_verification"].append({"control_step": step, **verification})
                    report["start_state_verification"] = {"control_step": step, **verification}
                    report["matched_start_state"] = step == request["start_step"] and verification["passed"]
                    if step == request["start_step"]: native_at_start = native
                else:
                    report["executed_steps"] += 1
                    report["native_success_observed"] = report.get("native_success_observed", False) or native
                handle.write(json.dumps(row, allow_nan=False) + "\n")
                # Render the actual simulator state; never write archived poses.
                runtime.sim.render()
                camera.update(max(group.step_dt, camera.cfg.update_period), force_recompute=True)
                writer.append_data(camera.data.output["rgb"][0, ..., :3].cpu().numpy())
                if step <= request["start_step"] and not verification["passed"]:
                    report["status"] = "replay_diverged"
                    report["conclusion_scope"] = "none_replay_start_not_verified"
                    break
                if result:
                    alive &= ~(result["terminated"] | result["truncated"])
                if step > request["start_step"] and (row["terminated"] or row["truncated"]):
                    report["early_termination"] = {"control_step": step, "native_success": native,
                        "terminated": row["terminated"], "truncated": row["truncated"]}
                    break
        if report["status"] == "running": report["status"] = "completed"
        report["native_success_at_start"] = native_at_start
    except BaseException as exc:
        report.update(status="execution_failed", error=f"{type(exc).__name__}: {exc}", conclusion_scope="none_execution_failed")
        raise
    finally:
        if handle is not None: handle.close()
        if writer is not None: writer.close()
        if runtime is not None: runtime.close()
        write_json(root / "probe_report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--mode", choices=("sample_successes", "render_states", "archived_actions", "probe"))
    args = parser.parse_args()
    cfg = load(args.config)
    mode = args.mode or cfg.get("replay", {}).get("mode", "archived_actions")
    if mode not in ("sample_successes", "render_states", "archived_actions", "probe"):
        raise ValueError(f"Unknown replay mode: {mode}")
    if mode != "sample_successes" and not cfg["render"]["enabled"]:
        raise ValueError("Replay rendering must enable cameras")
    from isaaclab.app import AppLauncher
    root = path(cfg["output"]); root.mkdir(parents=True, exist_ok=True)
    launcher = AppLauncher({"headless": True, "device": cfg["device"], "enable_cameras": cfg["render"]["enabled"],
        "distributed": False, "multi_gpu": False, "fast_shutdown": True,
        "kit_args": f"--/validate/p2p/enabled=false --/validate/iommu/enabled=false --/log/file={root / 'kit.log'}"})
    try:
        {"sample_successes": sample_successes, "render_states": render_states, "archived_actions": render, "probe": probe}[mode](cfg)
    except BaseException:
        import traceback, os, sys
        (root / "failed.json").write_text(json.dumps({"traceback": traceback.format_exc()}, indent=2))
        traceback.print_exc(); sys.stderr.flush(); os._exit(1)
    finally:
        launcher.app.close()


if __name__ == "__main__":
    main()
