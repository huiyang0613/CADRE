"""Official Isaac Lab task transport for the common CADRE learner and feedback."""
from __future__ import annotations

import copy
import importlib.metadata

from ..config import path, read, reward_session


def task(cfg):
    from cadre_isaaclab.scene import TASK
    value = read(path(cfg["task_config_root"]) / "task_definition.json")
    if cfg["tasks"] != [value["task_id"]] or value["task_id"] != TASK:
        raise ValueError("The declared native task is " + TASK)
    return value


def preflight(cfg):
    from cadre.envs.observation import ObservationSpec
    from cadre_isaaclab.initial_states import validate
    from cadre_isaaclab.native import contract, namespace
    failures = []
    versions = {}
    for name in ("isaacsim", "isaaclab", "torch"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    definition = task(cfg)
    index = read(path(cfg["descriptor_root"]) / "index.json")
    descriptors = read(cfg["initial_descriptors"]) if cfg.get("initial_descriptors") else {
        definition["task_id"]: read(path(cfg["descriptor_root"]) / index[definition["task_id"]])}
    spec = ObservationSpec.from_descriptors(list(descriptors.values()), cfg["policy"].get("observation"))
    for check in (validate, contract):
        try:
            check(cfg)
        except (ValueError, OSError, KeyError) as error:
            failures.append(str(error))
    return {"backend": "isaaclab_native", "packages": versions, "data_errors": failures,
            "selected_tasks": cfg["tasks"], "observation_spec": spec.to_dict(),
            "ready_for_runtime_check": not failures and all(versions.values()),
            "native_success_namespace": namespace()}


def initialize(cfg, descriptors=None):
    from cadre.envs.observation import ObservationSpec
    from cadre.feedback.revisions import _validate_descriptor
    from cadre_isaaclab.runtime import IsaacLabRuntime
    from cadre_isaaclab.bridge import StateBridge
    from cadre_isaaclab.initial_states import DeclaredStates
    from cadre_isaaclab.native import NativeGoals, contract
    definition = task(cfg)
    index = read(path(cfg["descriptor_root"]) / "index.json")
    registry = read(path(cfg["descriptor_root"]) / index[definition["task_id"]])
    runtime = IsaacLabRuntime(cfg, definition)
    try:
        group = runtime.groups[0]
        descriptor = copy.deepcopy(descriptors[definition["task_id"]]) if descriptors else (
            read(cfg["initial_descriptors"])[definition["task_id"]] if cfg.get("initial_descriptors") else registry)
        if descriptor["entities"] != registry["entities"] or descriptor["provenance"].get("isaaclab") != registry["provenance"].get("isaaclab"):
            raise ValueError("Checkpoint geometry differs from the frozen native registry")
        group.bridge = StateBridge(group, descriptor)
        _validate_descriptor(group.bridge.descriptor)
        group.native_goals = NativeGoals(group, contract(cfg))
        group.reward = reward_session(group.bridge.descriptor, cfg, device=cfg["device"])
        group.reward.reset(group.bridge.snapshot())
        if cfg.get("initial_states"):
            group.initial_states = DeclaredStates(group, cfg)
            group.initial_id = group.initial_states.initial_id
        group.reset()
        spec = ObservationSpec.from_descriptors([group.bridge.descriptor], cfg["policy"].get("observation"))
        return runtime, spec
    except BaseException:
        runtime.close()
        raise


def video_camera(group):
    camera = group.scene.sensors.get("agentview_cam")
    if camera is None:
        raise RuntimeError("Camera-enabled evaluation produced no RGB sensor")
    return camera


def render_frame(group):
    """The first environment's RGB image, or None when the camera produced no image this step."""
    from .isaac import FRAME_ATTEMPTS
    camera = video_camera(group)
    for _ in range(FRAME_ATTEMPTS):
        rgb = camera.data.output["rgb"]
        if rgb.ndim == 4 and rgb.shape[1] > 0 and rgb.shape[2] > 0 and rgb.shape[3] >= 3:
            return rgb[0, ..., :3].cpu().numpy()
        camera.update(group.step_dt, force_recompute=True)
    return None


def blank_frame(group):
    """A black image of the video camera's resolution."""
    import numpy as np
    camera = video_camera(group)
    return np.zeros((camera.cfg.height, camera.cfg.width, 3), dtype=np.uint8)
