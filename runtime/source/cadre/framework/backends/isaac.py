"""PhysX adapter for the LIBERO scenes on Isaac Lab and their reward bindings."""
import copy
import importlib.metadata
from pathlib import Path
from ..config import path, selected, read, digest, inventory, native_namespace, reward_session

ORDERED = "ordered_v1"
POOL_COUNTS = {"validation": 50, "test": 4096}


def validate_initial_states(cfg):
    """Declared official training states and validation/test pools (cfg['initial_states'])."""
    options = cfg.get("initial_states")
    if not options:
        if cfg.get("evaluation_pool"):
            raise ValueError("A final-test pool requires declared initial states")
        return
    if set(options) != {"official", "pools", "evaluation_coverage"}:
        raise ValueError("initial_states declares official, pools and evaluation_coverage")
    if options["evaluation_coverage"] != ORDERED:
        raise ValueError("Unknown evaluation coverage: " + str(options["evaluation_coverage"]))
    if not 0 < options["official"]["train_fraction"] < 1:
        raise ValueError("Invalid official training fraction")
    if set(options["pools"]) != {"validation", "test"}:
        raise ValueError("Declare exactly the validation and test pools")
    for name, pool in options["pools"].items():
        if pool.get("count") != POOL_COUNTS[name]:
            raise ValueError(f"Pool {name} requires exactly {POOL_COUNTS[name]} states")
    pool = cfg.get("evaluation_pool", "validation")
    if pool not in options["pools"]:
        raise ValueError("Unknown evaluation pool: " + str(pool))
    start, stop = evaluation_rows(cfg, options["pools"][pool]["count"])
    if cfg["eval_episodes"] != stop - start:
        raise ValueError("Ordered coverage evaluates every pool state exactly once: eval_episodes must equal its count")


def evaluation_rows(cfg, count):
    """The contiguous pool rows [start, stop) one evaluation covers: the whole pool, or one final-test batch."""
    rows = cfg.get("evaluation_rows")
    if rows is None:
        return 0, count
    if cfg.get("evaluation_pool") != "test":
        raise ValueError("Only a final test evaluates a batch of pool rows")
    if (not isinstance(rows, (list, tuple)) or len(rows) != 2 or any(type(v) is not int for v in rows)
            or not 0 <= rows[0] < rows[1] <= count):
        raise ValueError("evaluation_rows must be [start, stop) inside the pool")
    return rows[0], rows[1]


def training_rows(options, count):
    """Official states [0, cut) train; [cut, count) are held out, as in the MuJoCo partition."""
    return max(1, min(count - 1, int(count * options["official"]["train_fraction"])))


def preflight(cfg):
    tasks = selected(cfg)
    index = read(path(cfg["descriptor_root"]) / "index.json")
    failures = []
    for task in tasks:
        if task["task_id"] not in index:
            failures.append("No reviewed descriptor: " + task["task_id"])
        for filename, expected in task["definition"].get("source_provenance", {}).get("source_sha256", {}).items():
            import hashlib
            source = path(filename)
            if not source.is_file() or hashlib.sha256(source.read_bytes()).hexdigest() != expected:
                failures.append("Supplemental source missing or changed: " + filename)
        for obj in task["definition"]["objects"].values():
            kind = obj["type"]
            asset = path(cfg["dataset_root"]) / "libero/USD" / kind / (kind + ".usd")
            if not asset.is_file():
                failures.append(str(asset))
    versions = {}
    from cadre.envs.observation import ObservationSpec
    descriptors = read(cfg["initial_descriptors"]) if cfg.get("initial_descriptors") else {
        task["task_id"]: read(path(cfg["descriptor_root"]) / index[task["task_id"]])
        for task in tasks if task["task_id"] in index}
    spec = None
    missing = [task["task_id"] for task in tasks if task["task_id"] not in descriptors]
    if missing:
        failures.append("No initial descriptor for observation binding: " + ", ".join(missing))
    else:
        spec = ObservationSpec.from_descriptors(
            [descriptors[task["task_id"]] for task in tasks], cfg["policy"].get("observation"))
    declared = cfg.get("initial_states")
    if declared:
        from cadre_libero.initial_states import load
        for name, entry in [("official", declared["official"]), *declared["pools"].items()]:
            try:
                value = load(entry["path"], entry["sha256"])
                if value["task_id"] not in [t["task_id"] for t in tasks]:
                    failures.append(f"Initial states {name} belong to another task")
                elif name != "official" and len(value["rows"]) != entry["count"]:
                    failures.append(f"Pool {name} has {len(value['rows'])} states, declared {entry['count']}")
            except (OSError, ValueError) as error:
                failures.append(f"Initial states {name}: {error}")
    for name in ("isaacsim", "isaaclab", "torch"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return {"backend": "isaac_physx", "packages": versions, "available_tasks": len(inventory(cfg)),
            "observation_spec": spec.to_dict() if spec is not None else None,
            "selected_tasks": [t["task_id"] for t in tasks], "data_errors": failures,
            "missing_original_task": (None if "libero_90/KITCHEN_SCENE5_close_the_top_drawer_of_the_cabinet" in inventory(cfg)
                                      else "libero_90/KITCHEN_SCENE5_close_the_top_drawer_of_the_cabinet"),
            "ready_for_runtime_check": not failures and all(versions.values()),
            "native_success_namespace": native_namespace(cfg), "mujoco_benchmark_parity_validated": False}


def initialize(cfg, descriptors=None):
    from cadre_libero.runtime import IsaacRuntime
    from cadre_libero.bridge import StateBridge
    from cadre.envs.observation import ObservationSpec
    from cadre.feedback.revisions import _validate_descriptor
    runtime = IsaacRuntime(cfg)
    for group in runtime.groups:
        group.bridge = StateBridge(group, cfg)
        if descriptors is not None:
            # Saved Isaac binding/geometry must match the current USD adapter.
            saved = descriptors[group.task["task_id"]]
            if saved["provenance"]["isaac_conversion"] != group.bridge.descriptor["provenance"]["isaac_conversion"]:
                raise ValueError("Isaac geometry/provenance changed since checkpoint")
            group.bridge.descriptor = copy.deepcopy(saved)
        _validate_descriptor(group.bridge.descriptor)
        group.reward = reward_session(group.bridge.descriptor, cfg, device=cfg["device"])
        group.reward.reset(group.bridge.snapshot())
        if cfg.get("success", {}).get("mode") == "mujoco_libero_v1":
            from cadre_libero.native import IsaacNativeGoals
            group.native_goals = IsaacNativeGoals(cfg, group)
        if cfg.get("initial_states"):
            from cadre_libero.initial_states import DeclaredStates
            group.initial_states = DeclaredStates(group, cfg)
            group.initial_id = group.initial_states.initial_id
            group.reset()
    spec = ObservationSpec.from_descriptors([g.bridge.descriptor for g in runtime.groups],
                                           cfg["policy"].get("observation"))
    return runtime, spec



# Renders of one control step before its video frame is taken as unavailable.
FRAME_ATTEMPTS = 3


def video_camera(group):
    camera = group.scene.sensors.get("agentview_cam")
    if camera is None:
        camera = next((s for s in group.scene.sensors.values() if hasattr(s.data, "output") and "rgb" in s.data.output), None)
    if camera is None:
        raise RuntimeError("Camera-enabled evaluation produced no RGB sensor")
    return camera


def blank_frame(group):
    """A black image of the video camera's resolution."""
    import numpy as np
    camera = video_camera(group)
    return np.zeros((camera.cfg.height, camera.cfg.width, 3), dtype=np.uint8)


def render_frame(group):
    """The first environment's RGB image, or None when the camera produced no image this step."""
    camera = video_camera(group)
    for _ in range(FRAME_ATTEMPTS):
        rgb = camera.data.output["rgb"]
        if rgb.ndim == 4 and rgb.shape[1] > 0 and rgb.shape[2] > 0 and rgb.shape[3] >= 3:
            return rgb[0, ..., :3].cpu().numpy()
        # The renderer has not produced this step's image yet; render it again.
        camera.update(group.step_dt, force_recompute=True)
    return None
