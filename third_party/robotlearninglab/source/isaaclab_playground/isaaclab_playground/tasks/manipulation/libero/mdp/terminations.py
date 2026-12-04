# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Common functions that can be used to activate certain terminations for the lift task.

The functions can be passed to the :class:`isaaclab.managers.TerminationTermCfg` object to enable
the termination introduced by the function.
"""

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab_playground.utils.decorators import subtask_termination

from isaaclab.assets import RigidObject
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


@subtask_termination
def libero_goals_reached(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    goals: list[dict] = [],
):
    """
    Check if a list of goals are achieved by the specified robot.
    e.g., close microwave, turn on stove, put on, put in, etc.
    """

    # robot: Articulation = env.scene[robot_cfg.name]

    # Initialize success as True for all environments
    success = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)

    for goal in goals:
        if "relationship" in goal:
            # relationship = goal["relationship"]  # TODO: need to add respective implementations for "ON" and "IN"
            obj_name = goal["ref_obj"]
            target_name = goal["target"]
            xy_threshold = goal["xy_threshold"]
            height_threshold = goal["height_threshold"]
            height_diff = goal["height_diff"]
            enable_force_threshold = goal["enable_force_threshold"]

            target: RigidObject = env.scene[target_name]
            object: RigidObject = env.scene[obj_name]
            pos_diff = object.data.root_pos_w - target.data.root_pos_w

            if "orientation" in goal:
                orientation = goal["orientation"]
                if orientation == "right":
                    pos_diff = pos_diff + torch.tensor([0.0, -0.05, 0.0], device=env.device)
                elif orientation == "left":
                    pos_diff = pos_diff + torch.tensor([0.0, 0.05, 0.0], device=env.device)
                elif orientation == "front":  # in the front of the flat_stove
                    pos_diff = pos_diff + torch.tensor([-0.35, 0.0, 0.0], device=env.device)

            height_dist = torch.linalg.vector_norm(pos_diff[:, 2:], dim=1)
            xy_dist = torch.linalg.vector_norm(pos_diff[:, :2], dim=1)

            success = torch.logical_and(
                success, torch.logical_and(xy_dist < xy_threshold, (height_dist - height_diff) < height_threshold)
            )

            if enable_force_threshold == "True" and (
                f"contact_{target_name}_{obj_name}" in env.scene.keys()
                and env.scene[f"contact_{target_name}_{obj_name}"] is not None
            ):
                contact_force_object = env.scene[
                    f"contact_{target_name}_{obj_name}"
                ].data.force_matrix_w  # net_forces_w shape: (N, 1, 1, 3)
                contact_force_norm = torch.linalg.vector_norm(contact_force_object.squeeze(2).squeeze(1), dim=1)

                success = torch.logical_and(success.clone().detach(), contact_force_norm > goal["force_threshold"])

        elif "operation" in goal:
            operation = goal["operation"]
            if goal["target"] == "flat_stove_1":
                turn_on_threshold = [0.5, 2.1]
                turn_off_threshold = [-0.05, 0.05]  # [-0.005, 0.005] is too tight
                stove = env.scene["flat_stove_1"]
                knob_joint_ids, _ = stove.find_joints("button")
                knob_pos = stove.data.joint_pos[:, knob_joint_ids[0]]
                if operation == "turnon":
                    turned_on = torch.logical_and(knob_pos > turn_on_threshold[0], knob_pos < turn_on_threshold[1])
                    success = torch.logical_and(success, turned_on)
                elif operation == "turnoff":
                    turned_off = torch.logical_and(knob_pos > turn_off_threshold[0], knob_pos < turn_off_threshold[1])
                    success = torch.logical_and(success, turned_off)
            elif goal["target"] == "white_cabinet_1":
                close_threshold = [-0.05, 0.05]  # [-0.005, 0.005] is too tight
                open_threshold = [-0.16, -0.14]
                cabinet = env.scene["white_cabinet_1"]
                cabinet_pos = cabinet.data.joint_pos[:, cabinet.find_joints("bottom_level")[0]].squeeze(1)
                if operation == "open":
                    opened = torch.logical_and(cabinet_pos > open_threshold[0], cabinet_pos < open_threshold[1])
                    success = torch.logical_and(success, opened)
                elif operation == "close":
                    closed = torch.logical_and(cabinet_pos > close_threshold[0], cabinet_pos < close_threshold[1])
                    success = torch.logical_and(success, closed)
            elif goal["target"] == "microwave_1":
                open_threshold = [-2.094, -1.3]
                close_threshold = [-0.2, 0.1]  # [-0.005, 0.005] is too tight
                microwave = env.scene["microwave_1"]
                microwave_pos = microwave.data.joint_pos[:, microwave.find_joints("microjoint")[0]].squeeze(1)
                if operation == "open":
                    opened = torch.logical_and(microwave_pos > open_threshold[0], microwave_pos < open_threshold[1])
                    success = torch.logical_and(success, opened)
                elif operation == "close":
                    closed = torch.logical_and(microwave_pos > close_threshold[0], microwave_pos < close_threshold[1])
                    success = torch.logical_and(success, closed)
            elif goal["target"] == "wooden_cabinet_1":
                close_threshold = [-0.05, 0.05]  # [-0.005, 0.005] is too tight
                open_threshold = [-0.20, -0.14]  # original: [-0.16, -0.14]
                cabinet = env.scene["wooden_cabinet_1"]
                if goal["layer"] == "top":
                    cabinet_pos = cabinet.data.joint_pos[:, cabinet.find_joints("top_level")[0]]
                elif goal["layer"] == "middle":
                    cabinet_pos = cabinet.data.joint_pos[:, cabinet.find_joints("middle_level")[0]]
                elif goal["layer"] == "bottom":
                    cabinet_pos = cabinet.data.joint_pos[:, cabinet.find_joints("bottom_level")[0]]
                if operation == "open":
                    opened = torch.logical_and(cabinet_pos > open_threshold[0], cabinet_pos < open_threshold[1])
                    success = torch.logical_and(success, opened)
                elif operation == "close":
                    closed = torch.logical_and(cabinet_pos > close_threshold[0], cabinet_pos < close_threshold[1])
                    success = torch.logical_and(success, closed)

    return success
