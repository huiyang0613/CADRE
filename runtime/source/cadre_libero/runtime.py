"""Heterogeneous task scenes advanced by ONE shared GPU PhysX simulation.

Import after AppLauncher. Each group reuses the upstream scene, Isaac Lab's
ActionManager and EventManager. Episode resets operate on individual worlds.
Reward/terminal states are captured before resetting, for correct PPO GAE.
"""
from __future__ import annotations

import math
import os
from contextlib import contextmanager
from types import SimpleNamespace

import torch
from isaaclab.scene import InteractiveScene
from isaaclab.sim import SimulationCfg, SimulationContext
from isaaclab.managers import ActionManager, EventManager
from isaaclab.sensors import Camera
from isaaclab.utils.math import quat_from_euler_xyz

from cadre.framework.config import path, selected, joint_goal_satisfied, invalid_physics_message


@contextmanager
def scoped_environment(values):
    previous = {k: os.environ.get(k) for k in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for k, v in previous.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

# Lower bounds of the GPU contact buffers per simulated world.
PHYSX_CAPACITY_PER_WORLD = {"gpu_found_lost_pairs_capacity": 768, "gpu_max_rigid_patch_count": 640,
                            "gpu_total_aggregate_pairs_capacity": 512}


def randomize_poses(env, env_ids, asset_cfgs, pose_range, group_size=1):
    """Upstream pose ranges, vectorized on CUDA, also on partial resets."""
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    bounds = torch.tensor([pose_range.get(k, (0., 0.)) for k in
                           ("x", "y", "z", "roll", "pitch", "yaw")], device=env.device)
    for asset_cfg in asset_cfgs:
        values = torch.rand((len(env_ids), 6), device=env.device,
                            generator=env.reset_generator) * (bounds[:, 1] - bounds[:, 0]) + bounds[:, 0]
        poses = torch.cat((values[:, :3] + env.scene.env_origins[env_ids],
                          quat_from_euler_xyz(*values[:, 3:].unbind(-1))), -1)
        asset = env.scene[asset_cfg.name]
        asset.write_root_pose_to_sim(poses, env_ids=env_ids)
        asset.write_root_velocity_to_sim(torch.zeros((len(env_ids), 6), device=env.device), env_ids=env_ids)
        # Named joint ranges are opt-in per task; without them the reset keeps the
        # default joint positions and draws no extra random numbers.
        ranges = pose_range.get("named_joint_pos_range", {})
        if ranges:
            positions = asset.data.default_joint_pos[env_ids].clone()
            for name, (lower, upper) in ranges.items():
                indices = asset.find_joints(name)[0]
                if len(indices) != 1:
                    raise ValueError(f"Ambiguous reset joint {asset_cfg.name}/{name}")
                joint = indices[0]
                limits = asset.data.joint_pos_limits[env_ids, joint]
                if bool(((limits[:, 0] > lower) | (limits[:, 1] < upper)).any()):
                    raise ValueError(f"Reset interval outside USD joint limits: {name}")
                positions[:, joint] = torch.rand(len(env_ids), device=env.device,
                    generator=env.reset_generator) * (upper - lower) + lower
            asset.write_joint_state_to_sim(positions, torch.zeros_like(positions), env_ids=env_ids)
            asset.set_joint_position_target(positions, env_ids=env_ids)


class RepresentativeCamera(Camera):
    """One camera for env_0, with scene-wide partial resets mapped to its row."""
    def reset(self, env_ids=None):
        if env_ids is not None:
            env_ids = torch.as_tensor(env_ids, device=self.device)
            env_ids = env_ids[env_ids == 0]
        return super().reset(env_ids)


class TaskScene(InteractiveScene):
    def __init__(self, cfg, namespace, offset, interaction_bodies):
        self.namespace = namespace
        from isaaclab.sensors import CameraCfg
        for item in vars(cfg).values():
            if isinstance(item, CameraCfg):
                # Only representative env_0 needs video; all worlds retain full state.
                item.prim_path = item.prim_path.replace("{ENV_REGEX_NS}", namespace + "/env_0")
                item.class_type = RepresentativeCamera
        super().__init__(cfg)
        # PhysX filters match rigid bodies, not arbitrary mesh descendants. Bind
        # each body separately so every filter has exactly one match per world.
        from pxr import Usd, UsdPhysics
        for sensor_name, sensor in self.sensors.items():
            if not sensor_name.startswith("cadre_"):
                continue
            object_name = sensor_name.split("_", 2)[2]
            root = self.env_prim_paths[0] + "/" + object_name
            body_paths = [str(p.GetPath()) for p in Usd.PrimRange(self.stage.GetPrimAtPath(root))
                          if p.HasAPI(UsdPhysics.RigidBodyAPI)]
            requested_body = interaction_bodies.get(object_name)
            if requested_body:
                body_paths = [p for p in body_paths if p.rsplit("/", 1)[-1] == requested_body]
            if not body_paths:
                raise ValueError(f"No rigid-body contact binding for {root}")
            sensor.cfg.filter_prim_paths_expr = [p.replace(self.env_prim_paths[0], self.env_regex_ns)
                                                  for p in body_paths]
        # Separate grids in world space; policy/reward use environment-local coordinates.
        from pxr import Gf, UsdGeom
        # The namespace is a Scope, not an Xform. Move each actual env root so
        # static fixtures/cameras and dynamic reset origins stay in one frame.
        self._default_env_origins += torch.tensor(offset, device=self.device)
        for prim_path, position in zip(self.env_prim_paths, self._default_env_origins.cpu().tolist()):
            xform = UsdGeom.Xformable(self.stage.GetPrimAtPath(prim_path))
            translations = [op for op in xform.GetOrderedXformOps() if op.GetOpType() == UsdGeom.XformOp.TypeTranslate]
            if len(translations) != 1:
                raise RuntimeError(f"Expected one environment translation op: {prim_path}")
            op = translations[0]
            vector = Gf.Vec3f if op.GetPrecision() == UsdGeom.XformOp.PrecisionFloat else Gf.Vec3d
            op.Set(vector(*position))

    @property
    def env_ns(self):
        return self.namespace

    def filter_collisions(self, global_prim_paths=None):
        # All task groups are filtered together after all grids have been spawned.
        self._global_prim_paths = list(set(self._global_prim_paths + (global_prim_paths or [])))


def make_cfg(cfg, task):
    values = {"LIBERO_CONFIG_DIR": str(path(task.get("config_dir", cfg["task_config_root"]))),
              "LIBERO_ASSETS_DATA_DIR": str(path(cfg["dataset_root"]) / "libero/USD"),
              "LIBERO_TASK_SUITE": task["suite"], "LIBERO_TASK_ID": str(task["index"]),
              "ROBOTLEARNINGLAB_ENABLE_TELEOP": "0", "LIBERO_OSC_TYPE": "pose_rel"}
    with scoped_environment(values):
        from isaaclab_playground.tasks.manipulation.libero.config.franka.franka_libero_env_cfg import OscPoseLiberoCameraEnvCfg
        from isaaclab.envs.mdp.actions.actions_cfg import BinaryJointPositionActionCfg
        from isaaclab.sensors import CameraCfg, ContactSensorCfg
        result = OscPoseLiberoCameraEnvCfg()
        result.scene.num_envs = cfg["envs_per_task"]
        result.scene.replicate_physics = False
        result.sim.device = cfg["device"]
        result.seed = cfg["seed"]
        result.episode_length_s = cfg["horizon"] * result.decimation * result.sim.dt
        for name, settings in task["definition"].get("isaac_articulation_overrides", {}).items():
            from isaaclab.actuators import ImplicitActuatorCfg
            asset = getattr(result.scene, name)
            asset.init_state.joint_pos = settings["initial_joint_positions"]
            movable = settings["movable_joints"]
            fixed = [j for j in asset.init_state.joint_pos if j not in movable]
            asset.actuators = {"cadre_passive": ImplicitActuatorCfg(joint_names_expr=movable,
                effort_limit_sim=0., velocity_limit_sim=2., stiffness=0., damping=0., friction=.01)}
            if fixed:
                asset.actuators["cadre_other_drawers"] = ImplicitActuatorCfg(joint_names_expr=fixed,
                    effort_limit_sim=10., velocity_limit_sim=2., stiffness=1000., damping=10.)
        # CADRE gripper sign: negative opens, positive closes.
        result.actions.gripper_action = BinaryJointPositionActionCfg(
            asset_name="robot", joint_names=["panda_finger.*"],
            open_command_expr={"panda_finger_.*": 0.04}, close_command_expr={"panda_finger_.*": 0.0})
        for name, value in list(vars(result.scene).items()):
            if name.startswith("contact_grasp_"):
                # The upstream many-finger filtered sensor violates the PhysX
                # one-sensor-body contract; our separate finger sensors replace it.
                setattr(result.scene, name, None)
            elif isinstance(value, CameraCfg) and not cfg["render"]["enabled"]:
                setattr(result.scene, name, None)
            elif isinstance(value, CameraCfg):
                value.width, value.height = cfg["render"]["width"], cfg["render"]["height"]
                value.data_types = ["rgb"]
        # Per-finger filters must have one sensor body (PhysX contact-filter contract).
        # Drawer tasks have empty obj_of_interest upstream, but still need handle contacts.
        for name in result.libero_config.objects:
            for side in ("left", "right"):
                setattr(result.scene, f"cadre_{side}_{name}", ContactSensorCfg(
                    prim_path="{ENV_REGEX_NS}/Robot/panda_" + side + "finger", update_period=0.,
                    history_length=1, filter_prim_paths_expr=["{ENV_REGEX_NS}/" + name]))
        result.cadre_interaction_bodies = {
            goal["target"]: "wooden_cabinet_" + goal["layer"] + "_handle" for goal in result.libero_config.goals
            if goal.get("target") == "wooden_cabinet_1" and "layer" in goal}
        result.cadre_interaction_bodies.update(task["definition"].get("interaction_bodies", {}))
        for name, value in vars(result.events).items():
            if hasattr(value, "func") and value.func.__name__ == "randomize_object_pose_by_groups":
                value.func = randomize_poses
        if cfg.get("success", {}).get("mode") == "mujoco_libero_v1":
            for name, value in vars(result.scene).items():
                if name.startswith("contact_") and isinstance(value, ContactSensorCfg):
                    # Detailed pair counts for native check_contact semantics.
                    value.max_contact_data_count_per_prim = 1024
        return result


class TaskGroup(SimpleNamespace):
    def initialize(self):
        self.action_manager = ActionManager(self.cfg.actions, self)
        self.event_manager = EventManager(self.cfg.events, self)
        self.episode_length_buf = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.episode_ids = torch.zeros_like(self.episode_length_buf)
        self.reset_generator = torch.Generator(device=self.device).manual_seed(self.seed)
        self.reset()

    def reset(self, ids=None):
        if ids is None:
            ids = torch.arange(self.num_envs, device=self.device)
        self.scene.reset(ids)
        self.event_manager.apply("reset", env_ids=ids, global_env_step_count=self.common_step_counter)
        if hasattr(self, "initial_states"):
            # Declared states replace the sampler's layout; a course reset may override them.
            self.initial_states.reset(ids)
        if hasattr(self, "reset_curriculum"):
            self.reset_curriculum.reset(ids)
        self.action_manager.reset(ids)
        self.episode_length_buf[ids] = 0
        if hasattr(self, "training_success_seen"):
            self.training_success_seen[ids] = False
            self.training_failure_seen[ids] = False
        self.episode_ids[ids] += 1
        self.scene.write_data_to_sim()
        if hasattr(self, "reset_curriculum") or hasattr(self, "initial_states"):
            # Refresh FK after joint teleports without advancing any other world.
            self.sim.physics_sim_view.update_articulations_kinematic()
        self.scene.update(0.)
        if hasattr(self, "bridge"):
            self.bridge.invalidate()
            mask = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
            mask[ids] = True
            self.reward.reset(self.bridge.snapshot(), mask=mask)

    def native_success(self, state=None):
        if hasattr(self, "native_goals"):
            return self.native_goals.evaluate(self.bridge.snapshot() if state is None else state)
        from isaaclab_playground.tasks.manipulation.libero.mdp.terminations import libero_goals_reached
        value = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        for goal in self.cfg.libero_config.goals:
            if "native_joint_interval" in goal:
                asset = self.scene[goal["target"]]
                indices = asset.find_joints(goal["joint"])[0]
                if len(indices) != 1:
                    raise ValueError("Native predicate requires one named joint")
                current = joint_goal_satisfied(asset.data.joint_pos[:, indices[0]], goal["native_joint_interval"])
            elif goal.get("target") == "wooden_cabinet_1" and "operation" in goal:
                # Upstream forgets squeeze here, broadcasting [N] & [N,1] to [N,N].
                cabinet = self.scene[goal["target"]]
                joint = cabinet.find_joints(goal["layer"] + "_level")[0][0]
                q = cabinet.data.joint_pos[:, joint]
                low, high = (-.20, -.14) if goal["operation"] == "open" else (-.05, .05)
                current = (q > low) & (q < high)
            else:
                current = libero_goals_reached(self, goals=[goal])
            if current.shape != value.shape:
                raise ValueError("Native success must have one boolean per environment")
            value &= current
        return value


class IsaacRuntime:
    def __init__(self, cfg):
        from pxr import UsdGeom
        import carb
        self.cfg = cfg
        self.physics_errors = []
        # Poll Kit's native log outside PhysX worker threads. Python logging
        # callbacks can deadlock USD physics loading when workers need the GIL.
        self._physics_log = open(carb.settings.get_settings().get("/log/file"))
        self._physics_log.seek(0, 2)
        tasks = selected(cfg)
        configs = [make_cfg(cfg, task) for task in tasks]
        sim_cfg = configs[0].sim
        sim_cfg.device = cfg["device"]
        sim_cfg.use_fabric = True
        for key, value in cfg.get("physics", {}).items():
            if not key.startswith("gpu_") or not hasattr(sim_cfg.physx, key) or type(value) is not int or value <= 0:
                raise ValueError(f"Invalid GPU PhysX capacity: {key}={value}")
            setattr(sim_cfg.physx, key, value)
        # Contact buffers grow with the number of worlds.
        worlds = cfg["envs_per_task"] * len(tasks)
        for key, per_world in PHYSX_CAPACITY_PER_WORLD.items():
            setattr(sim_cfg.physx, key, max(getattr(sim_cfg.physx, key), per_world * worlds))
        self.sim = SimulationContext(sim_cfg)
        physics = self.sim.get_physics_context()
        if not physics.use_gpu_pipeline or not physics.is_gpu_dynamics_enabled():
            raise RuntimeError("Both GPU PhysX dynamics and tensor pipeline are required")
        self.device = torch.device(cfg["device"])
        self.groups = []
        self.decimation = configs[0].decimation
        for i, (task, scene_cfg) in enumerate(zip(tasks, configs)):
            if scene_cfg.sim.dt != sim_cfg.dt or scene_cfg.decimation != self.decimation:
                raise ValueError("All task groups must use the same physical/control time step")
            # Shared non-environment lights/ground are spawned only once.
            for name, item in list(vars(scene_cfg.scene).items()):
                prim = getattr(item, "prim_path", "")
                if prim and "{ENV_REGEX_NS}" not in prim and self.sim.stage.GetPrimAtPath(prim):
                    setattr(scene_cfg.scene, name, None)
            offset = (i * (math.ceil(math.sqrt(cfg["envs_per_task"])) + 2) * 3., 0., 0.)
            scene = TaskScene(scene_cfg.scene, f"/World/task_{i}/envs", offset, scene_cfg.cadre_interaction_bodies)
            self.groups.append(TaskGroup(cfg=scene_cfg, task=task, sim=self.sim, scene=scene,
                device=cfg["device"], num_envs=cfg["envs_per_task"], seed=cfg["seed"] + i + 10000 * int(os.getenv("RANK", "0")),
                common_step_counter=0, physics_dt=sim_cfg.dt, step_dt=sim_cfg.dt * self.decimation,
                max_episode_length=cfg["horizon"], extras={}))
        all_paths = [p for g in self.groups for p in g.scene.env_prim_paths]
        global_paths = sorted({p for g in self.groups for p in g.scene._global_prim_paths})
        self.groups[0].scene.cloner.filter_collisions(
            self.groups[0].scene.physics_scene_path, "/World/cadre_collisions", all_paths, global_paths=global_paths)
        self.sim.reset()
        self.check_physics()
        for group in self.groups:
            group.scene.update(self.sim.get_physics_dt())
            if cfg.get("success", {}).get("mode") == "mujoco_libero_v1":
                from .native import apply_joint_limits
                apply_joint_limits(cfg, group)
            group.initialize()
            for fixture in ("table", "floor"):
                if fixture not in group.scene.keys():
                    continue
                positions, _ = group.scene[fixture].get_world_poses()
                expected = torch.tensor(getattr(group.cfg.scene, fixture).init_state.pos, device=self.device)
                if not torch.allclose(positions - group.scene.env_origins,
                                      expected.expand_as(positions), atol=2e-5):
                    raise RuntimeError(f"Static {fixture} and dynamic reset frames differ in {group.task['task_id']}")

    def advance(self, actions):
        """Return pre-reset physical states; caller bootstraps then resets done IDs."""
        chunks = actions.split(self.cfg["envs_per_task"])
        if len(chunks) != len(self.groups):
            raise ValueError("Action batch does not match task groups")
        for group, action in zip(self.groups, chunks):
            mapped = action.clamp(-1, 1).clone()
            mapped[:, -1] *= -1  # Isaac binary action is positive=open, CADRE is negative=open.
            group.action_manager.process_action(mapped)
        for _ in range(self.decimation):
            for group in self.groups:
                group.action_manager.apply_action()
                group.scene.write_data_to_sim()
            self.sim.step(render=False)
            self.check_physics()
            for group in self.groups:
                group.scene.update(group.physics_dt)
        if self.cfg["render"]["enabled"]:
            self.sim.render()
        for group in self.groups:
            group.common_step_counter += 1
            group.episode_length_buf += 1

    def check_physics(self):
        for message in self._physics_log.read().splitlines():
            if invalid_physics_message(message):
                self.physics_errors.append(message)
        if self.physics_errors:
            raise RuntimeError("PhysX reported invalid interactions; refuse to train: " + self.physics_errors[0])

    def close(self):
        # Isaac Lab 2.3 otherwise enters its interactive render-until-play loop
        # on STOP, hiding the original error in headless exception cleanup.
        self.sim._disable_app_control_on_stop_handle = True
        self.sim.stop()
        self.sim.clear_all_callbacks()
        SimulationContext.clear_instance()
        self._physics_log.close()
