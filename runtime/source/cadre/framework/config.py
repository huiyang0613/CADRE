"""Explicit backend configuration and RobotLearningLab task inventory."""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path

SOURCE_ROOT = Path(__file__).resolve().parents[2]
ROOT = Path(os.environ.get("CADRE_ROOT", SOURCE_ROOT.parents[1])).resolve()
PACKAGE = SOURCE_ROOT / "cadre_libero"


def path(value):
    p = Path(value)
    return p.resolve() if p.is_absolute() else (ROOT / p).resolve()


def read(value):
    return json.loads(path(value).read_text())


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def invalid_physics_message(message):
    message = message.lower()
    return "physx" in message and any(term in message for term in
        ("buffer overflow", "needs to increase", "miss interactions", "cuda error", "illegal memory",
         "incomplete contact data"))


def reachable_joint_interval(native_interval, physical_limits):
    """Reward targets stay inside USD limits; native may allow solver overshoot."""
    interval = [max(native_interval[0], physical_limits[0]), min(native_interval[1], physical_limits[1])]
    if interval[0] > interval[1]:
        raise ValueError("Native joint goal has no reachable target inside USD limits")
    return interval


def training_complete(cfg, update, completed_episodes):
    """Stop only after a complete PPO update; parallel episodes may overshoot."""
    stopping = cfg.get("stopping", {"mode": "updates"})
    if stopping["mode"] == "updates":
        return update >= cfg["updates"]
    return all(completed_episodes[task] >= stopping["episodes_per_task"] for task in cfg["tasks"])


def load(value, seen=()):
    filename = path(value)
    if filename in seen:
        raise ValueError("Configuration inheritance cycle")
    cfg = read(filename)
    parent = cfg.pop("extends", None)
    if parent:
        from cadre.tasks import _merge
        cfg = _merge(load(parent, (*seen, filename)), cfg)
    if cfg.get("schema_version") not in ("cadre.isaac_experiment.v1", "cadre.experiment.v3"):
        raise ValueError("Expected a CADRE experiment config")
    from .method_profile import check as check_method
    check_method(cfg)
    from .multilevel_feedback import options as multilevel_options
    multilevel_options(cfg)
    if cfg.get("agent_runtime"):
        # Agent request budgets are checked before training, not at the first diagnosis.
        from .agent_feedback import context_limits
        from .reward_budget import options as reward_budget
        context_limits(cfg)
        reward_budget(cfg)
    if cfg.get("curriculum", {}).get("enabled"):
        from .curriculum import validate
        validate(cfg)
    backend = backend_name(cfg)
    if backend != "isaac_physx":
        raise ValueError("Unknown simulation backend")
    if cfg.get("controller") != "osc_relative":
        raise ValueError("CADRE policies use the 7D relative OSC action")
    if cfg["policy"]["hidden_sizes"] != [256, 256]:
        raise ValueError("CADRE policies use two hidden layers of 256 units")
    conditioning = cfg["policy"].get("conditioning", "state_language")
    if conditioning not in ("state_language", "state_only"):
        raise ValueError("Unknown policy conditioning")
    if conditioning == "state_only" and len(cfg.get("tasks", [])) != 1:
        raise ValueError("This state-only control is defined for one task")
    if not cfg["device"].startswith("cuda"):
        raise ValueError("CADRE training requires GPU physics and policy")
    if cfg.get("success", {}).get("mode") not in ("mujoco_libero_v1", "isaaclab_native_v1"):
        raise ValueError("Unknown independent success evaluator")
    if (cfg.get("success", {}).get("mode") == "isaaclab_native_v1") != bool(cfg.get("isaaclab")) or (
            cfg.get("isaaclab") and backend != "isaac_physx"):
        raise ValueError("Official Isaac Lab tasks use their own native termination on Isaac PhysX")
    if cfg.get("isaaclab"):
        from cadre_isaaclab.native import contract as isaaclab_contract
        isaaclab_contract(cfg)
    if cfg.get("success", {}).get("mode") == "mujoco_libero_v1":
        from cadre_libero.native import contract
        contract(cfg)
    if not cfg["tasks"] or len(set(cfg["tasks"])) != len(cfg["tasks"]):
        raise ValueError("Tasks must be nonempty and unique")
    from cadre.envs.observation import validate_observation_config
    validate_observation_config(cfg["policy"].get("observation"), cfg["tasks"])
    for key in ("envs_per_task", "rollout_steps", "horizon", "eval_episodes", "eval_every"):
        if type(cfg[key]) is not int or cfg[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    stopping = cfg.get("stopping", {"mode": "updates"})
    if stopping["mode"] == "updates":
        if type(cfg["updates"]) is not int or cfg["updates"] < 1:
            raise ValueError("updates must be a positive integer for update-based stopping")
    elif stopping["mode"] == "episodes_per_task":
        if type(stopping.get("episodes_per_task")) is not int or stopping["episodes_per_task"] < 1:
            raise ValueError("Episode stopping requires a positive count per task")
        if cfg.get("updates") is not None:
            raise ValueError("Episode stopping requires updates=null; no implicit update cap")
    else:
        raise ValueError(f"Unknown stopping mode: {stopping['mode']}")
    feedback = cfg["feedback"]
    if feedback["enabled"]:
        from .agent_transport import validate as validate_transport
        validate_transport(feedback, agent_runtime=bool(cfg.get("agent_runtime")))
        trigger = feedback.get("trigger", "updates")
        if trigger == "updates":
            interval = feedback["every_updates"]
            if type(interval) is not int or interval < 1 or interval % cfg["eval_every"]:
                raise ValueError("Every feedback boundary must have a matching evaluation")
            if feedback["trial_updates"] != interval:
                raise ValueError("trial_updates must match every_updates for the periodic loop")
        elif trigger == "curriculum_stall":
            if not cfg.get("curriculum", {}).get("enabled") or feedback.get("stall_evaluations") != 5:
                raise ValueError("curriculum_stall requires a curriculum and five non-advancing evaluations")
            if type(feedback.get("trial_updates")) is not int or feedback["trial_updates"] <= 0:
                raise ValueError("Curriculum reward trials require a positive bounded training budget")
        elif trigger == "episodes_per_task":
            count = feedback.get("every_episodes_per_task")
            if type(count) is not int or count < 1:
                raise ValueError("Episode feedback requires a positive count per task")
        elif trigger == "full_horizon_cycles":
            count = feedback.get("every_full_horizon_cycles")
            if type(count) is not int or count < 1 or cfg.get("training_episode_mode") != "fixed_horizon":
                raise ValueError("Full-horizon feedback requires positive cycles and fixed_horizon training")
            if type(feedback.get("parallel_environments_per_task")) is not int or feedback["parallel_environments_per_task"] < 1:
                raise ValueError("Full-horizon feedback requires the global parallel environment count")
        elif trigger == "full_episodes_per_task":
            count = feedback.get("every_full_episodes_per_task")
            if type(count) is not int or count < 1:
                raise ValueError("Full-episode feedback requires a positive count per task")
        else:
            raise ValueError(f"Unknown feedback trigger: {trigger}")
    validate_output_path(cfg["output"])
    archive = cfg.get("success_archive", {})
    from .video_archive import validate_options
    validate_options(archive)
    optimizations = cfg.get("runtime_optimizations", {})
    allowed = {"static_pose_cache", "step_cache", "reuse_rollout_observations", "constant_policy_inputs"}
    if not isinstance(optimizations, dict) or set(optimizations) - allowed:
        raise ValueError("Unknown runtime optimization")
    if any(type(value) is not bool for value in optimizations.values()):
        raise ValueError("Runtime optimizations must be explicit booleans")
    backend = cfg.get("training_backend")
    temporal = cfg.get("temporal_evidence", {})
    diagnosis_mode = feedback.get("diagnosis_mode", "basic")
    if diagnosis_mode not in ("basic", "structured_v1"):
        raise ValueError("Unknown feedback diagnosis mode")
    reading = feedback.get("evidence_reading", {})
    if reading:
        if reading.get("mode") == "five_episode_direct_v1":
            if set(reading) != {"mode"} or temporal.get("recorded_episodes_per_task") != 1:
                raise ValueError("Five-episode reading requires exactly one recording per checkpoint")
            if temporal.get("window_updates") != 5 * temporal.get("every_updates", 0):
                raise ValueError("Five-episode reading requires exactly five checkpoint recordings")
        else:
            from .bounded_evidence import validate_options
            validate_options(reading)
        if diagnosis_mode != "structured_v1":
            raise ValueError("Bounded evidence reading requires structured_v1")
    search = feedback.get("search", {})
    validation_mode = search.get("validation_mode", "replay_gated_v1")
    scope = feedback.get("revision_scope")
    if scope not in (None, "fixed_events_v1", "fixed_event_definitions_v2"):
        raise ValueError("Unknown feedback revision scope")
    if scope and validation_mode != "direct_submit_v1":
        raise ValueError("Fixed event revision scope requires direct submission")
    if validation_mode not in ("replay_gated_v1", "advisory_v1", "direct_submit_v1"):
        raise ValueError("Unknown feedback search validation mode")
    if validation_mode == "advisory_v1" and diagnosis_mode != "structured_v1":
        raise ValueError("Advisory validation requires structured_v1 feedback")
    if validation_mode == "direct_submit_v1" and diagnosis_mode != "structured_v1":
        raise ValueError("Direct submission requires structured_v1 feedback")
    diagnostics_mode = cfg.get("constraint_program", {}).get("diagnostics_mode", "basic")
    if diagnostics_mode not in ("basic", "preserve_v1"):
        raise ValueError("Unknown constraint diagnostics mode")
    if diagnosis_mode == "structured_v1":
        if (not temporal.get("enabled") or diagnostics_mode != "preserve_v1"
                or not cfg.get("constraint_program", {}).get("enabled")):
            raise ValueError("Structured feedback requires temporal evidence and preserved interpreter diagnostics")
        if type(search.get("candidate_count")) is not int or not 2 <= search["candidate_count"] <= 8:
            raise ValueError("Structured feedback requires 2 to 8 candidate alternatives")
        for key in ("max_additional_rounds", "max_additional_windows_per_round"):
            if type(temporal.get(key)) is not int or temporal[key] < 1:
                raise ValueError(f"temporal_evidence.{key} must be a positive integer")
        probes = feedback.get("physical_probes", {})
        if probes.get("enabled", False):
            from math import isfinite
            if type(probes.get("max_requests_per_round")) is not int or probes["max_requests_per_round"] < 1:
                raise ValueError("Physical probes require a positive request budget")
            if type(probes.get("max_steps")) is not int or not 1 <= probes["max_steps"] <= 30:
                raise ValueError("Physical probes require a 1 to 30 control-step budget")
            tolerance = probes.get("position_tolerance_m")
            if isinstance(tolerance, bool) or not isinstance(tolerance, (int, float)) or not isfinite(tolerance) or tolerance <= 0:
                raise ValueError("Physical probes require an explicit positive position tolerance")
    if temporal.get("enabled", False):
        recorded = temporal.get("recorded_episodes_per_task", cfg["eval_episodes"])
        if type(recorded) is not int or not 1 <= recorded <= cfg["eval_episodes"]:
            raise ValueError("Recorded trajectories per task must be between one and eval_episodes")
        if (feedback.get("protocol") != "cadre.feedback.program.v1"
                or feedback.get("trigger") not in {"updates", "curriculum_stall"}):
            raise ValueError("Temporal evidence requires evaluation-boundary program feedback")
        for key in ("every_updates", "window_updates", "overview_frames", "window_steps", "tile_size"):
            if type(temporal.get(key)) is not int or temporal[key] < 1:
                raise ValueError(f"temporal_evidence.{key} must be a positive integer")
        if (temporal["every_updates"] != cfg["eval_every"]
                or temporal["every_updates"] != cfg.get("checkpoint_every")
                or (temporal["window_updates"] != feedback["every_updates"]
                    and reading.get("mode") != "five_episode_direct_v1")
                or temporal["window_updates"] > feedback["every_updates"]
                or temporal["window_updates"] % temporal["every_updates"]):
            raise ValueError("Temporal recording, checkpoints and feedback windows must align")
        if temporal["window_steps"] > cfg["horizon"]:
            raise ValueError("Evidence windows cannot exceed episode horizon")
        if temporal.get("history_sources"):
            raise ValueError("Fresh agent runtime cannot import historical evidence sources")
    if backend != "rsl_rl":
        raise ValueError("Unknown training_backend")
    if backend == "rsl_rl":
        from math import isfinite
        options = cfg["rsl_rl"]
        if options["version"] != "3.0.1" or cfg["ppo"] is not None:
            raise ValueError("RSL requires its pinned version and ppo=null")
        algorithm = options["algorithm"]
        for key in ("num_learning_epochs", "num_mini_batches"):
            if type(algorithm[key]) is not int or algorithm[key] <= 0:
                raise ValueError(f"RSL {key} must be a positive integer")
        if len(cfg["tasks"]) * cfg["envs_per_task"] * cfg["rollout_steps"] % algorithm["num_mini_batches"]:
            raise ValueError("RSL minibatches must exactly divide each rank's rollout")
        for key in ("learning_rate", "clip_param", "desired_kl", "max_grad_norm"):
            if not isfinite(algorithm[key]) or algorithm[key] <= 0:
                raise ValueError(f"RSL {key} must be finite and positive")
        if algorithm["schedule"] not in ("adaptive", "fixed"):
            raise ValueError("Invalid RSL learning-rate schedule")
        if any(not 0 <= algorithm[key] <= 1 for key in ("gamma", "lam")):
            raise ValueError("Invalid RSL discount or GAE lambda")
        if algorithm.get("normalize_advantage_per_mini_batch", False):
            raise ValueError("This adapter uses whole-rollout advantage normalization")
    if cfg.get("isaaclab"):
        # Official reset-event training starts and hash-pinned validation/test pools.
        from cadre_isaaclab.initial_states import validate as validate_isaaclab_states
        validate_isaaclab_states(cfg)
    else:
        # Optional declared initial states and evaluation pools.
        from .backends.isaac import validate_initial_states
        validate_initial_states(cfg)
    return cfg


def validate_output_path(value):
    """Keep this runtime in its explicit fresh namespace, without symlink escapes."""
    requested = Path(value)
    absolute = Path(os.path.abspath(requested if requested.is_absolute() else ROOT / requested))
    allowed = ROOT / "runs"
    if absolute == allowed or not absolute.is_relative_to(allowed):
        raise ValueError("Run outputs must name a run under runs/")
    for component in (absolute, *absolute.parents):
        if component.is_symlink():
            raise ValueError("CADRE runtime output paths cannot contain symlinks")
        if component == ROOT:
            break
    if absolute.resolve() != absolute:
        raise ValueError("CADRE runtime output path is not canonical")
    return absolute


def method_artifact_path(cfg, output, option, filename):
    """Select append-only revision metadata without rewriting the original method."""
    root = validate_output_path(output)
    value = cfg.get("agent_runtime", {}).get(option)
    if value is None:
        return root / filename
    requested = Path(value)
    target = Path(os.path.abspath(requested if requested.is_absolute() else ROOT / requested))
    revisions = root / "method_revisions"
    if (not target.is_relative_to(revisions) or target.name != filename
            or target.parent.parent != revisions):
        raise ValueError(f"{option} must name {filename} inside an explicit run method revision")
    attempt = cfg.get("agent_runtime", {}).get("feedback_method_attempt")
    if attempt and target.parent.name != attempt:
        raise ValueError("Method artifact and feedback attempt revisions differ")
    for component in (target, *target.parents):
        if component.is_symlink():
            raise ValueError("Method revision artifacts cannot contain symlinks")
        if component == root:
            break
    if target.resolve() != target:
        raise ValueError("Method revision artifact path is not canonical")
    return target


def backend_name(cfg):
    return cfg.get("simulation_backend", "isaac_physx")


def inventory(cfg):
    result = {}
    for suite in ("libero_10", "libero_goal", "libero_object", "libero_spatial"):
        for task in read(path(cfg["task_config_root"]) / (suite + ".json"))["tasks"]:
            index = int(task["task_id"])
            key = suite + "/" + task["task_name"]
            result[key] = {"task_id": key, "suite": suite, "index": index,
                           "instruction": task["language_instruction"], "definition": task}
    for filename in cfg.get("supplemental_task_configs", []):
        filename = path(filename)
        bundle = read(filename)
        suite = bundle["task_suite_name"]
        if filename.stem != suite:
            raise ValueError("Supplemental suite filename must match its suite name")
        for index, task in enumerate(bundle["tasks"]):
            key = suite + "/" + task["task_name"]
            if key in result or task["task_id"] != index:
                raise ValueError("Supplemental tasks must be unique with positional task indices")
            if not task.get("source_provenance"):
                raise ValueError("Supplemental Isaac tasks require explicit source provenance")
            result[key] = {"task_id": key, "suite": suite, "index": index,
                           "instruction": task["language_instruction"], "definition": task,
                           "config_dir": str(filename.parent), "supplemental": True}
    return result


def joint_goal_satisfied(position, interval):
    """Fixed environment predicate, independent of editable reward constraints."""
    lower, upper = interval
    if not lower < upper:
        raise ValueError("Invalid native joint interval")
    return (position >= lower) & (position <= upper)


def native_namespace(cfg):
    if cfg.get("success", {}).get("mode") in ("mujoco_libero_v1", "isaaclab_native_v1"):
        # A versioned contract (for example released placement) names its own namespace.
        return read(cfg["success"]["contract"])["namespace"]
    if any(t.get("supplemental") for t in selected(cfg)):
        return "RobotLearningLab + versioned supplemental Isaac joint predicates"
    return "RobotLearningLab"


def selected(cfg):
    all_tasks = inventory(cfg)
    missing = sorted(set(cfg["tasks"]) - all_tasks.keys())
    if missing:
        raise ValueError(f"Tasks absent from RobotLearningLab; no silent replacement: {missing}")
    return [copy.deepcopy(all_tasks[key]) for key in cfg["tasks"]]


def reward_config(cfg):
    from cadre.tasks import _experiment_config
    return _experiment_config(cfg["reward_config"])


def reward_session(descriptor, cfg, *, device):
    """Select the existing interpreter matching the configured aggregation."""
    reward = reward_config(cfg)
    aggregation = reward.get("aggregation")
    if cfg.get("constraint_program", {}).get("enabled", False):
        from cadre.rewards.program import ProgramConstraintScoreSession
        if aggregation != "continuous_constraint_sum":
            raise ValueError("Program v1 preserves the existing continuous constraint sum")
        session = ProgramConstraintScoreSession(descriptor, reward, device=device,
            diagnostics_mode=cfg["constraint_program"].get("diagnostics_mode", "basic"))
        if cfg.get("curriculum", {}).get("enabled"):
            from .curriculum import RewardSession
            return RewardSession(session, descriptor, cfg, reward, device)
        return session
    if any("program" in s["constraint"] for s in descriptor["stages"]):
        raise ValueError("Program descriptor requires its configured interpreter")
    if aggregation == "continuous_constraint_sum":
        from cadre.experiments.constraint_scores import ConstraintScoreSession
        return ConstraintScoreSession(descriptor, reward, device=device)
    if aggregation is None:
        from cadre.rewards.tensor_reward import TensorRewardSession
        return TensorRewardSession(descriptor, reward, device=device)
    raise ValueError(f"Unsupported reward aggregation: {aggregation}")


def ensure_frozen_method(cfg, output):
    """Opt-in method identity: code/prompt/language and experimental controls."""
    if not cfg.get("constraint_program", {}).get("enabled"):
        return None
    from cadre.feedback.program import PROMPT, response_schema
    from cadre.rewards.program import language_spec
    from cadre.training.records import write_json
    files = ["cadre/rewards/program.py", "cadre/feedback/program.py", "cadre/feedback/memory.py",
             "cadre/rewards/constraints.py", "cadre/rewards/tensor_constraints.py", "cadre/rewards/tensor_reward.py",
             "cadre/experiments/constraint_scores.py", "cadre/models/multitask_actor_critic.py",
             "cadre/training/multitask_ppo.py", "cadre/training/ppo.py", "cadre/training/buffer.py",
             "cadre/models/actor_critic.py", "cadre/tasks.py"]
    if backend_name(cfg) == "isaac_physx":
        files += [str(p.relative_to(SOURCE_ROOT)) for p in sorted((SOURCE_ROOT / "cadre_libero").glob("*.py"))]
    if cfg.get("isaaclab"):
        files += [str(p.relative_to(SOURCE_ROOT)) for p in sorted((SOURCE_ROOT / "cadre_isaaclab").glob("*.py"))]
    files += [str(p.relative_to(SOURCE_ROOT)) for p in (SOURCE_ROOT / "cadre/framework").rglob("*.py")]
    payload = {"source_root": str(SOURCE_ROOT), "simulation_backend": backend_name(cfg),
               "source_sha256": {f: hashlib.sha256((SOURCE_ROOT / f).read_bytes()).hexdigest() for f in files},
               "language": language_spec(), "prompt": PROMPT, "response_schema": response_schema(),
               "reward_config": reward_config(cfg), "native_contract": read(cfg["success"]["contract"]),
               "controls": {k: cfg.get(k) for k in ("tasks", "policy", "ppo", "popart", "language", "feedback",
                   "horizon", "rollout_steps", "training_episode_mode", "constraint_program", "comparison")}}
    if cfg.get("agent_runtime"):
        options = copy.deepcopy(cfg["agent_runtime"])
        rules = {key: {"path": str(path(options[key])),
                       "sha256": hashlib.sha256(path(options[key]).read_bytes()).hexdigest()}
                 for key in ("rules_path",)}
        payload["agent_runtime"] = {"profile": options, "frozen_rules": rules}
        from .stage_skills import catalog, build_manifest
        skill_catalog = catalog(cfg)
        if skill_catalog is not None:
            skill_root, skill_manifest = skill_catalog
            if build_manifest(skill_root) != skill_manifest:
                raise ValueError("Frozen stage policy differs from its reviewed index")
            payload["agent_runtime"]["stage_policy"] = skill_manifest
    if cfg.get("success_archive"):
        payload["success_archive"] = cfg["success_archive"]
    if cfg.get("curriculum", {}).get("enabled"):
        payload["curriculum"] = cfg["curriculum"]
        if cfg["curriculum"].get("reset"):
            filename = "cadre_libero/reset_curriculum.py"
            payload["source_sha256"][filename] = hashlib.sha256((SOURCE_ROOT / filename).read_bytes()).hexdigest()
    if cfg.get("runtime_optimizations"):
        payload["runtime_optimizations"] = cfg["runtime_optimizations"]
    if cfg.get("temporal_evidence", {}).get("enabled", False):
        payload["temporal_evidence"] = cfg["temporal_evidence"]
        payload["evidence_collection"] = {k: cfg.get(k) for k in ("eval_every", "eval_episodes", "checkpoint_every", "render")}
    if cfg.get("training_backend") == "rsl_rl":
        import importlib.metadata
        import inspect
        from rsl_rl.algorithms import PPO
        from rsl_rl.storage import RolloutStorage
        payload["rsl_rl"] = cfg["rsl_rl"]
        payload["rsl_runtime"] = {"version": importlib.metadata.version("rsl-rl-lib"),
            "tensordict_version": importlib.metadata.version("tensordict"),
            "source_sha256": {cls.__name__: hashlib.sha256(Path(inspect.getfile(cls)).read_bytes()).hexdigest()
                              for cls in (PPO, RolloutStorage)}}
    if cfg["feedback"].get("evidence_reading", {}).get("mode") == "bounded_v1" or cfg.get("agent_runtime"):
        import importlib.metadata
        payload["evidence_tokenizer"] = {"package": "tiktoken", "version": importlib.metadata.version("tiktoken"),
            "encoding": "o200k_base", "scope": "text and response schema; excludes images/provider framing"}
    payload["method_hash"] = digest(payload)
    target = method_artifact_path(cfg, output, "method_manifest_path", "method_manifest.json")
    if target.exists():
        if read(target) != payload:
            raise ValueError("Frozen experiment method changed; create a new version instead of mutating this run")
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        write_json(target, payload)
    return payload["method_hash"]
