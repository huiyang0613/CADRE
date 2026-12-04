from __future__ import annotations

import torch
from typing import TYPE_CHECKING

import isaaclab.utils.math as math_utils
from isaaclab.managers import SceneEntityCfg
from isaaclab_tasks.manager_based.manipulation.stack.mdp.franka_stack_events import sample_object_poses

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def randomize_object_pose_by_groups(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    asset_cfgs: list[SceneEntityCfg],
    group_size: int = 1,
    min_separation: float = 0.0,
    pose_range: dict[str, tuple[float, float]] = {},
    max_sample_tries: int = 5000,
    debug: bool = False,
):
    """
    Randomize object poses, grouped by environment: objects in the same group have the same initial state, while objects in different groups are randomized.
    This event is only called by reset (parallel environments), not by reset_to (single or specific environment).

    Args:
        env: Manager based environment
        env_ids: Environment ID tensor
        asset_cfgs: Asset configuration list
        group_size: Number of environments in each group
        min_separation: Minimum separation distance between objects
        pose_range: Pose range dictionary, containing the ranges of x,y,z,roll,pitch,yaw
        max_sample_tries: Maximum number of sampling attempts
        debug: Whether to print debug information
    """
    if env_ids is None:
        return

    # Calculate the number of groups
    env_list = env_ids.tolist()
    # skip randomize by groups if reset_to is called with only one environment or specific environments
    if len(env_list) != env.cfg.scene.num_envs:
        return

    num_groups = (len(env_list) + group_size - 1) // group_size  # Round up to the nearest integer

    # Generate a pose for each group
    for group_idx in range(num_groups):
        # Determine the range of environments for the current group
        start_env_idx = group_idx * group_size
        end_env_idx = min(start_env_idx + group_size, len(env_list))
        group_envs = env_list[start_env_idx:end_env_idx]

        # Sample a pose for the current group (all environments in the group will share this pose)
        pose_list = sample_object_poses(
            num_objects=len(asset_cfgs),
            min_separation=min_separation,
            pose_range=pose_range,
            max_sample_tries=max_sample_tries,
        )

        # Apply the same pose to all environments in the group
        for cur_env in group_envs:
            # Set the pose for each object in the current environment
            for i in range(len(asset_cfgs)):
                asset_cfg = asset_cfgs[i]
                asset = env.scene[asset_cfg.name]

                # Write the pose to the simulation
                pose_tensor = torch.tensor([pose_list[i]], device=env.device)
                positions = pose_tensor[:, 0:3] + env.scene.env_origins[cur_env, 0:3]
                orientations = math_utils.quat_from_euler_xyz(pose_tensor[:, 3], pose_tensor[:, 4], pose_tensor[:, 5])
                asset.write_root_pose_to_sim(
                    torch.cat([positions, orientations], dim=-1), env_ids=torch.tensor([cur_env], device=env.device)
                )
                asset.write_root_velocity_to_sim(
                    torch.zeros(1, 6, device=env.device), env_ids=torch.tensor([cur_env], device=env.device)
                )
                if debug:
                    print(
                        f"[DEBUG]Set pose for {asset_cfg.name} in env_{cur_env}, Pos in base frame:"
                        f" {pose_tensor[:, 0:3].tolist()}, quat: {orientations.tolist()}"
                    )
