"""Restorable physical states of the stacking scene: robot joints and cube root states, environment-local."""
from __future__ import annotations

from .scene import CUBES


def capture(group, ids):
    scene = group.scene
    robot = scene["robot"]
    states = {"joint_pos": robot.data.joint_pos[ids].clone(), "joint_vel": robot.data.joint_vel[ids].clone()}
    for cube in CUBES:
        root = scene[cube].data.root_state_w[ids].clone()
        root[:, :3] -= scene.env_origins[ids]
        states[cube] = root
    return states


def write(group, ids, states):
    """Write states (each tensor indexed like ids) into those worlds, as the reset-bank writer does."""
    if not len(ids):
        return
    scene = group.scene
    robot = scene["robot"]
    robot.set_joint_position_target(states["joint_pos"], env_ids=ids)
    robot.set_joint_velocity_target(states["joint_vel"], env_ids=ids)
    robot.write_joint_state_to_sim(states["joint_pos"], states["joint_vel"], env_ids=ids)
    for cube in CUBES:
        root = states[cube].clone()
        root[:, :3] += scene.env_origins[ids]
        scene[cube].write_root_state_to_sim(root, env_ids=ids)
