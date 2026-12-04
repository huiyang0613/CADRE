"""The task's own termination term is the sole native-success authority.

The two-cube variant has no official term; pair_stacked applies cubes_stacked's rule,
thresholds and gripper check to the single pair cube_2 on cube_1.
"""
from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path

NAMESPACE = "Isaac Lab Isaac-Stack-Cube-Franka-v0 mdp.cubes_stacked"
PAIR_NAMESPACE = "Isaac Lab Isaac-Stack-Cube-Franka-v0 mdp.cubes_stacked rule, pair cube_2 on cube_1"
SCHEMA = "cadre.isaaclab_native_success.v1"


def namespace():
    from .scene import ALL_CUBES, CUBES
    return NAMESPACE if len(CUBES) == len(ALL_CUBES) else PAIR_NAMESPACE


def pair_stacked(env, xy_threshold=0.04, height_threshold=0.005, height_diff=0.0468, atol=0.0001, rtol=0.0001):
    """cubes_stacked (official defaults) restricted to cube_2 on cube_1, with both fingers open."""
    import torch
    robot, lower, upper = env.scene["robot"], env.scene["cube_1"], env.scene["cube_2"]
    diff = lower.data.root_pos_w - upper.data.root_pos_w
    stacked = torch.norm(diff[:, :2], dim=1) < xy_threshold
    stacked &= torch.norm(diff[:, 2:], dim=1) - height_diff < height_threshold
    stacked &= diff[:, 2] < 0.0
    gripper_ids, _ = robot.find_joints(env.cfg.gripper_joint_names)
    if len(gripper_ids) != 2:
        raise ValueError("Terminations only support parallel gripper for now")
    open_val = torch.tensor(env.cfg.gripper_open_val, dtype=torch.float32, device=env.device)
    for index in gripper_ids:
        stacked &= torch.isclose(robot.data.joint_pos[:, index], open_val, atol=atol, rtol=rtol)
    return stacked


def installed_root(package):
    """Package directory without importing it (importing needs a running Kit app)."""
    return Path(importlib.util.find_spec(package).submodule_search_locations[0])


def contract(cfg):
    from cadre.framework.config import path, read
    from .scene import select_cubes
    select_cubes(cfg)
    value = read(cfg["success"]["contract"])
    if value.get("schema") != SCHEMA or value["namespace"] != namespace():
        raise ValueError("Invalid Isaac Lab native-success contract")
    if value["tasks"] != cfg["tasks"]:
        raise ValueError("Native evaluator task identity changed")
    for filename, expected in value["source_sha256"].items():
        if hashlib.sha256(path(filename).read_bytes()).hexdigest() != expected:
            raise ValueError("Pinned native source changed: " + filename)
    for key, expected in value["installed_source_sha256"].items():
        package, relative = key.split("/", 1)
        if hashlib.sha256((installed_root(package) / relative).read_bytes()).hexdigest() != expected:
            raise ValueError("Installed Isaac Lab differs from frozen native source: " + key)
    return value


class NativeGoals:
    def __init__(self, group, value):
        self.group, self.contract = group, value

    def contacts(self):
        return self.group.bridge.snapshot()["contacts"]

    def evaluate(self, state=None):
        import torch
        from .scene import ALL_CUBES, CUBES
        if len(CUBES) == len(ALL_CUBES):
            from isaaclab_tasks.manager_based.manipulation.stack.mdp.terminations import cubes_stacked
            success = cubes_stacked(self.group)
        else:
            success = pair_stacked(self.group)
        if success.dtype != torch.bool or success.shape != (self.group.num_envs,):
            raise ValueError("Native success must be one boolean per world")
        return success.clone()

    def metadata(self):
        from .initial_states import digest
        full = namespace() == NAMESPACE
        return {"namespace": namespace(), "contract_sha256": digest(self.contract),
                "definition": ("unmodified Isaac Lab stack mdp.cubes_stacked with the official default thresholds" if full else
                               "mdp.cubes_stacked's rule and default thresholds for cube_2 on cube_1 (native.pair_stacked)"),
                "contact_semantics": "none; the official term reads cube poses and both gripper joints (open)",
                "full_simulator_parity_validated": False}
