"""Official Isaac Lab Franka cube stacking with CADRE's 7D relative OSC action.

The arm action is the only change: it uses the OSC of the Isaac LIBERO tasks
(gains, scales, gravity-free links) instead of joint-position targets. Assets,
physics, the gripper, reset parameters and the success term stay official. The
two random reset events keep their parameters and are drawn from the group's
explicit generator, vectorized over worlds, as the LIBERO runtime does.

`cfg["stack_cubes"]` may declare the two-cube variant (cube_1, cube_2): cube_3, its
sensors, its drop termination and its reset sample are removed, and success is the
official stacking rule for that one pair (native.pair_stacked). Absent, all three stay.
"""
from __future__ import annotations

import importlib.metadata
import json
from types import SimpleNamespace

import torch

TASK = "Isaac-Stack-Cube-Franka-v0"
OFFICIAL_CFG = ("isaaclab_tasks.manager_based.manipulation.stack.config.franka.stack_joint_pos_env_cfg",
                "FrankaCubeStackEnvCfg")
ALL_CUBES = ("cube_1", "cube_2", "cube_3")
# The active cubes. select_cubes() narrows this list in place, so every module that
# imported it sees the declared variant.
CUBES = list(ALL_CUBES)
SIDES = ("left", "right")
# Cameras: the official visuomotor stacking table and wrist views.
CAMERAS = {"agentview_cam": ("{ENV_REGEX_NS}/agentview_cam", (1.0, 0.0, 0.4), (0.35355, -0.61237, -0.61237, 0.35355)),
           "eye_in_hand_cam": ("{ENV_REGEX_NS}/Robot/panda_hand/eye_in_hand_cam", (0.13, 0.0, -0.15),
                               (-0.70614, 0.03701, 0.03701, -0.70614))}


def select_cubes(cfg):
    """Activate the declared cubes: all three, or the two-cube prefix (cube_1, cube_2)."""
    names = list(cfg.get("stack_cubes", ALL_CUBES))
    if names not in (list(ALL_CUBES), list(ALL_CUBES[:2])):
        raise ValueError("stack_cubes must be cube_1..cube_3 or cube_1, cube_2")
    CUBES[:] = names
    return CUBES


def finger_sensor(side, cube):
    return f"isaaclab_{side}_{cube}"


def pair_sensor(upper, lower):
    """Sensor on the upper cube, filtered to the lower one: the force on upper."""
    return f"isaaclab_pair_{upper}_{lower}"


def cube_pairs():
    return [(upper, lower) for i, lower in enumerate(CUBES) for upper in CUBES[i + 1:]]


def randomize_joints(env, env_ids, mean, std, asset_cfg):
    """franka_stack_events.randomize_joint_by_gaussian_offset with the reset generator."""
    asset = env.scene[asset_cfg.name]
    joint_pos = asset.data.default_joint_pos[env_ids].clone()
    joint_vel = asset.data.default_joint_vel[env_ids].clone()
    joint_pos += mean + std * torch.randn(joint_pos.shape, device=joint_pos.device, generator=env.reset_generator)
    limits = asset.data.soft_joint_pos_limits[env_ids]
    joint_pos = joint_pos.clamp_(limits[..., 0], limits[..., 1])
    joint_pos[:, -2:] = asset.data.default_joint_pos[env_ids, -2:]
    asset.set_joint_position_target(joint_pos, env_ids=env_ids)
    asset.set_joint_velocity_target(joint_vel, env_ids=env_ids)
    asset.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=env_ids)


def sample_poses(count, num_objects, min_separation, pose_range, max_sample_tries, generator, device):
    """franka_stack_events.sample_object_poses for many worlds: uniform ranges, objects in
    order, a try is accepted when farther than min_separation (3D) from every earlier
    object, and the last allowed try is accepted regardless."""
    keys = ("x", "y", "z", "roll", "pitch", "yaw")
    bounds = torch.tensor([list(pose_range.get(k, (0., 0.)))[:2] for k in keys], device=device)
    poses = []
    for _ in range(num_objects):
        chosen = torch.zeros((count, 6), device=device)
        pending = torch.ones(count, dtype=torch.bool, device=device)
        tries = 0
        while bool(pending.any()):
            block = min(256, max_sample_tries - tries)
            samples = bounds[:, 0] + torch.rand((count, block, 6), device=device, generator=generator) * (bounds[:, 1] - bounds[:, 0])
            valid = torch.ones((count, block), dtype=torch.bool, device=device)
            for earlier in poses:
                valid &= (samples[..., :3] - earlier[:, None, :3]).norm(dim=-1) > min_separation
            tries += block
            if tries == max_sample_tries:
                valid[:, -1] = True
            found = pending & valid.any(1)
            first = valid.to(torch.int8).argmax(1)
            chosen[found] = samples[found, first[found]]
            pending &= ~found
        poses.append(chosen)
    return torch.stack(poses, 1)


def randomize_objects(env, env_ids, asset_cfgs, min_separation=0.0, pose_range={}, max_sample_tries=5000):
    """franka_stack_events.randomize_object_pose with the reset generator."""
    from isaaclab.utils.math import quat_from_euler_xyz
    if env_ids is None:
        return
    poses = sample_poses(len(env_ids), len(asset_cfgs), min_separation, pose_range, max_sample_tries,
                         env.reset_generator, env.device)
    for i, asset_cfg in enumerate(asset_cfgs):
        asset = env.scene[asset_cfg.name]
        pose = poses[:, i]
        root = torch.cat((pose[:, :3] + env.scene.env_origins[env_ids, :3],
                          quat_from_euler_xyz(pose[:, 3], pose[:, 4], pose[:, 5])), -1)
        asset.write_root_pose_to_sim(root, env_ids=env_ids)
        asset.write_root_velocity_to_sim(torch.zeros((len(env_ids), 6), device=env.device), env_ids=env_ids)


def official_cfg():
    import importlib
    module, name = OFFICIAL_CFG
    return getattr(importlib.import_module(module), name)()


def osc_action():
    """Identical to OscPoseLiberoCameraEnvCfg (pose_rel), the Isaac LIBERO action."""
    from isaaclab.controllers.operational_space_cfg import OperationalSpaceControllerCfg
    from isaaclab.envs.mdp.actions.actions_cfg import OperationalSpaceControllerActionCfg
    return OperationalSpaceControllerActionCfg(
        asset_name="robot", joint_names=["panda_joint.*"], body_name="panda_hand",
        controller_cfg=OperationalSpaceControllerCfg(
            target_types=["pose_rel"], impedance_mode="fixed", inertial_dynamics_decoupling=True,
            partial_inertial_dynamics_decoupling=False, gravity_compensation=False,
            motion_stiffness_task=(150.0,) * 6, motion_damping_ratio_task=(1.0,) * 6,
            nullspace_control="position", nullspace_stiffness=10.0),
        nullspace_joint_pos_target="default", position_scale=1.0 / 20.0, orientation_scale=1.0 / 2.0,
        body_offset=OperationalSpaceControllerActionCfg.OffsetCfg(pos=[0.0, 0.0, 0.1034]))


def make_cfg(cfg):
    import isaaclab.sim as sim_utils
    from isaaclab.sensors import CameraCfg, ContactSensorCfg
    select_cubes(cfg)
    result = official_cfg()
    for cube in ALL_CUBES[len(CUBES):]:
        setattr(result.scene, cube, None)
        delattr(result.terminations, cube + "_dropping")
    if len(CUBES) < len(ALL_CUBES):
        from .native import pair_stacked
        params = result.events.randomize_cube_positions.params
        params["asset_cfgs"] = [c for c in params["asset_cfgs"] if c.name in CUBES]
        result.terminations.success.func = pair_stacked
    result.scene.num_envs = cfg["envs_per_task"]
    result.scene.replicate_physics = False
    result.sim.device = cfg["device"]
    result.seed = cfg["seed"]
    result.episode_length_s = cfg["horizon"] * result.decimation * result.sim.dt
    robot = result.scene.robot
    robot.spawn.rigid_props.disable_gravity = True
    robot.spawn.activate_contact_sensors = True
    for name in ("panda_shoulder", "panda_forearm"):
        # OSC applies joint torques; the LIBERO OSC profile zeroes these PD gains.
        robot.actuators[name].stiffness = 0.0
        robot.actuators[name].damping = 0.0
    result.actions.arm_action = osc_action()
    result.events.randomize_franka_joint_state.func = randomize_joints
    result.events.randomize_cube_positions.func = randomize_objects
    for cube in CUBES:
        getattr(result.scene, cube).spawn.activate_contact_sensors = True
        for side in SIDES:
            setattr(result.scene, finger_sensor(side, cube), ContactSensorCfg(
                prim_path="{ENV_REGEX_NS}/Robot/panda_" + side + "finger", update_period=0.,
                history_length=1, filter_prim_paths_expr=[getattr(result.scene, cube).prim_path]))
    for upper, lower in cube_pairs():
        setattr(result.scene, pair_sensor(upper, lower), ContactSensorCfg(
            prim_path=getattr(result.scene, upper).prim_path, update_period=0., history_length=1,
            filter_prim_paths_expr=[getattr(result.scene, lower).prim_path]))
    if cfg["render"]["enabled"]:
        for name, (prim, position, rotation) in CAMERAS.items():
            setattr(result.scene, name, CameraCfg(
                prim_path=prim, update_period=0., height=cfg["render"]["height"], width=cfg["render"]["width"],
                data_types=["rgb"], spawn=sim_utils.PinholeCameraCfg(
                    focal_length=24.0, focus_distance=400.0, horizontal_aperture=20.955, clipping_range=(0.1, 2)),
                offset=CameraCfg.OffsetCfg(pos=position, rot=rotation, convention="ros")))
    # Shared transition(): official cube_*_dropping terminations are root z < -0.05.
    result.libero_config = SimpleNamespace(obj_of_interest=list(CUBES), objects=list(CUBES), goals=[])
    result.cadre_interaction_bodies = {}
    return result


def bind_contact_bodies(scene):
    """The official block USDs keep their rigid body below the spawned root prim. PhysX
    sensors and filters must name that body, one match per world; rebind them before
    the simulation starts (sensors resolve their paths when it does)."""
    from pxr import Usd, UsdPhysics
    bodies = {}
    for cube in CUBES:
        pattern = scene[cube].cfg.prim_path
        root = pattern.replace("env_.*", "env_0")
        found = [str(p.GetPath()) for p in Usd.PrimRange(scene.stage.GetPrimAtPath(root)) if p.HasAPI(UsdPhysics.RigidBodyAPI)]
        if len(found) != 1:
            raise ValueError(f"Expected one rigid body under {root}, got {found}")
        bodies[cube] = pattern + found[0][len(root):]
    for cube in CUBES:
        for side in SIDES:
            scene.sensors[finger_sensor(side, cube)].cfg.filter_prim_paths_expr = [bodies[cube]]
    for upper, lower in cube_pairs():
        sensor = scene.sensors[pair_sensor(upper, lower)]
        sensor.cfg.prim_path = bodies[upper]
        sensor.cfg.filter_prim_paths_expr = [bodies[lower]]
    return bodies


def plain(value):
    """JSON form of configuration values; callables by import path."""
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in sorted(value.items(), key=lambda item: str(item[0]))}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if callable(value) and hasattr(value, "__qualname__"):
        return getattr(value, "__module__", "") + ":" + value.__qualname__
    if hasattr(value, "to_dict"):
        return plain(value.to_dict())
    if hasattr(value, "__dict__"):
        return plain(vars(value))
    return str(value)


def environment_facts(scene_cfg):
    """Physical and control settings read from the constructed configuration."""
    robot = scene_cfg.scene.robot
    events = {name: {"func": plain(term.func), "mode": term.mode, "params": plain(term.params)}
              for name, term in vars(scene_cfg.events).items() if hasattr(term, "func")}
    terms = {name: {"func": plain(term.func), "params": plain(term.params)}
             for name, term in vars(scene_cfg.terminations).items() if hasattr(term, "func")}
    physx = scene_cfg.sim.physx
    value = {"task_id": TASK, "official_cfg": ":".join(OFFICIAL_CFG),
             "sim": {"dt": scene_cfg.sim.dt, "decimation": scene_cfg.decimation,
                     "render_interval": scene_cfg.sim.render_interval,
                     "physx": {k: getattr(physx, k) for k in ("bounce_threshold_velocity", "friction_correlation_distance",
                               "gpu_found_lost_aggregate_pairs_capacity", "gpu_total_aggregate_pairs_capacity")}},
             "robot": {"usd_path": robot.spawn.usd_path, "rigid_props": plain(robot.spawn.rigid_props),
                       "articulation_props": plain(robot.spawn.articulation_props),
                       "activate_contact_sensors": robot.spawn.activate_contact_sensors,
                       "init_state": plain(robot.init_state), "actuators": plain(robot.actuators)},
             "actions": {"arm_action": plain(scene_cfg.actions.arm_action),
                         "gripper_action": plain(scene_cfg.actions.gripper_action),
                         "policy_gripper_negative": "open", "native_binary_positive": "open"},
             "objects": {cube: {"usd_path": getattr(scene_cfg.scene, cube).spawn.usd_path,
                                "rigid_props": plain(getattr(scene_cfg.scene, cube).spawn.rigid_props),
                                "init_state": plain(getattr(scene_cfg.scene, cube).init_state)} for cube in CUBES},
             "table": {"usd_path": scene_cfg.scene.table.spawn.usd_path, "init_state": plain(scene_cfg.scene.table.init_state)},
             "events": events, "terminations": terms,
             "gripper": {"joint_names": list(scene_cfg.gripper_joint_names), "open_val": scene_cfg.gripper_open_val,
                         "threshold": scene_cfg.gripper_threshold},
             "packages": {name: importlib.metadata.version(name) for name in ("isaaclab", "isaacsim", "torch")}}
    return json.loads(json.dumps(value))


def verify_environment(scene_cfg, cfg):
    from cadre.framework.config import digest, read
    declared = cfg["isaaclab"]
    contract = read(declared["environment_contract"])
    if digest(contract) != declared["environment_contract_sha256"]:
        raise ValueError("Frozen Isaac Lab environment contract changed")
    facts = environment_facts(scene_cfg)
    # Rollout-size and render settings belong to the run, not the task.
    if facts != contract["native"] or cfg["horizon"] != contract["task_horizon"]:
        raise ValueError("Runtime environment differs from the frozen official settings or horizon")
