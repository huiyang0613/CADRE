# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab_playground.utils.decorators import subtask_termination

import isaaclab.utils.math as math_utils
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import FrameTransformer

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


@subtask_termination
def contact_force_in_gripper_frame(
    env: ManagerBasedRLEnv,
    contact_sensor_name: str = "contact_gripper",
    history_length: int = 4,
    left_gripper_frame_cfg: SceneEntityCfg = SceneEntityCfg("left_gripper_frame"),
    right_gripper_frame_cfg: SceneEntityCfg = SceneEntityCfg("right_gripper_frame"),
) -> torch.Tensor:
    """Convert contact forces from world coordinate system to gripper local coordinate system."""

    left_gripper_frame: FrameTransformer = env.scene[left_gripper_frame_cfg.name]
    right_gripper_frame: FrameTransformer = env.scene[right_gripper_frame_cfg.name]

    if contact_sensor_name in env.scene.keys() and env.scene[contact_sensor_name] is not None:
        # contact_force = env.scene[contact_sensor_name].data.net_forces_w  # shape:(N, 2, 3) for two fingers
        contact_force_history = env.scene[
            contact_sensor_name
        ].data.net_forces_w_history  # shape: (N, history_length, 2, 3) for two fingers
        contact_force_history = contact_force_history[:, :history_length, :, :]
        left_contact_w = contact_force_history[:, :, 0, :]  # shape: (N, history_length, 3)
        right_contact_w = contact_force_history[:, :, 1, :]  # shape: (N, history_length, 3)

        # Get gripper quaternion orientation in world coordinate system
        # target_quat_w shape is (N, M, 4), where M is the number of target frames
        # Assume we only have one target frame (gripper), so take index 0
        left_gripper_quat_w = left_gripper_frame.data.target_quat_w[:, 0, :]  # shape: (N, 4)
        right_gripper_quat_w = right_gripper_frame.data.target_quat_w[:, 0, :]  # shape: (N, 4)

        # Method 1: Use quaternion inverse transformation (recommended method)
        # Calculate rotation from world coordinate system to gripper local coordinate system
        left_gripper_quat_inv = math_utils.quat_inv(left_gripper_quat_w)  # shape: (N, 4)
        right_gripper_quat_inv = math_utils.quat_inv(right_gripper_quat_w)  # shape: (N, 4)

        # Convert force vectors from world coordinate system to gripper local coordinate system
        # Need to expand quaternions to the same dimensions as force history
        left_quat_expanded = left_gripper_quat_inv[:, None, :].expand(
            -1, history_length, -1
        )  # shape: (N, history_length, 4)
        right_quat_expanded = right_gripper_quat_inv[:, None, :].expand(
            -1, history_length, -1
        )  # shape: (N, history_length, 4)

        # Apply rotation transformation
        left_contact_local = math_utils.quat_apply(
            left_quat_expanded.reshape(-1, 4),  # reshape to (N*history_length, 4)
            left_contact_w.reshape(-1, 3),  # reshape to (N*history_length, 3)
        ).reshape(
            -1, history_length, 3
        )  # reshape back to (N, history_length, 3)

        right_contact_local = math_utils.quat_apply(
            right_quat_expanded.reshape(-1, 4),  # reshape to (N*history_length, 4)
            right_contact_w.reshape(-1, 3),  # reshape to (N*history_length, 3)
        ).reshape(
            -1, history_length, 3
        )  # reshape back to (N, history_length, 3)

        # Combine left and right gripper local coordinate forces
        contact_force_local = torch.stack(
            [left_contact_local, right_contact_local], dim=2
        )  # shape: (N, history_length, 2, 3)

        return contact_force_local

    else:
        # If there is no contact sensor, return zero values
        return torch.zeros((env.num_envs, history_length, 2, 3), device=env.device)


@subtask_termination
def object_grasped(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg,
    ee_frame_cfg: SceneEntityCfg,
    object_cfg: SceneEntityCfg,
    diff_threshold: float = 0.06,
    force_threshold: float = 1.0,
) -> torch.Tensor:
    """Check if an object is grasped by the specified robot."""

    robot: Articulation = env.scene[robot_cfg.name]
    ee_frame: FrameTransformer = env.scene[ee_frame_cfg.name]
    object: RigidObject = env.scene[object_cfg.name]

    object_pos = object.data.root_pos_w
    end_effector_pos = ee_frame.data.target_pos_w[:, 0, :]
    pose_diff = torch.linalg.vector_norm(object_pos - end_effector_pos, dim=1)

    if "contact_grasp" in env.scene.keys() and env.scene["contact_grasp"] is not None:
        contact_force_grasp = env.scene["contact_grasp"].data.force_matrix_w  # shape:(N, 2, 1, 3) for two fingers
        contact_force_norm = torch.linalg.vector_norm(
            contact_force_grasp.squeeze(2), dim=-1
        )  # shape: (N, 2) for two fingers
        contact_force_norm = torch.mean(contact_force_norm, dim=1)  # shape: (N,) average force of two fingers

        grasped = torch.logical_and(pose_diff < diff_threshold, contact_force_norm > force_threshold)
    elif (
        f"contact_grasp_{object_cfg.name}" in env.scene.keys()
        and env.scene[f"contact_grasp_{object_cfg.name}"] is not None
    ):
        contact_force_object = env.scene[
            f"contact_grasp_{object_cfg.name}"
        ].data.force_matrix_w  # shape:(N, 2, 1, 3) for two fingers
        contact_force_norm = torch.linalg.vector_norm(
            contact_force_object.squeeze(2), dim=-1
        )  # shape: (N, 2) for two fingers
        contact_force_norm = torch.mean(contact_force_norm, dim=1)  # shape: (N,) average force of two fingers
        grasped = torch.logical_and(pose_diff < diff_threshold, contact_force_norm > force_threshold)
    else:
        grasped = (pose_diff < diff_threshold).clone().detach()

    if "Suction" in env.unwrapped.cfg.env_name:
        # grasped = (pose_diff < diff_threshold).clone().detach()
        if hasattr(env, "_suction_cup"):  # not checking suction_cup status at ManagerBasedRLEnv initialization stage
            suction_cup_is_closed = torch.tensor([cup.is_closed() for cup in env._suction_cup], dtype=torch.bool)
            grasped = torch.logical_and(suction_cup_is_closed, grasped)
    else:
        gripper_joint_ids, _ = robot.find_joints(env.unwrapped.cfg.gripper_joint_names)
        grasped = torch.logical_and(
            grasped,
            torch.abs(torch.abs(robot.data.joint_pos[:, gripper_joint_ids[0]]) - env.unwrapped.cfg.gripper_open_val)
            > env.unwrapped.cfg.gripper_threshold,
        )
        grasped = torch.logical_and(
            grasped,
            torch.abs(torch.abs(robot.data.joint_pos[:, gripper_joint_ids[1]]) - env.unwrapped.cfg.gripper_open_val)
            > env.unwrapped.cfg.gripper_threshold,
        )

    return grasped