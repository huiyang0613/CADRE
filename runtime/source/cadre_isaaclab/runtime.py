"""One official Isaac Lab task group on GPU PhysX; terminal states precede CADRE resets.

Import after AppLauncher. The scene, managers, per-world resets, action stepping
and the PhysX log check are the Isaac LIBERO runtime's; only the configuration
comes from the official task (scene.make_cfg).
"""
from __future__ import annotations

import os

import torch
from isaaclab.sim import SimulationContext

from cadre_libero.runtime import IsaacRuntime, TaskGroup, TaskScene

from .scene import TASK, bind_contact_bodies, make_cfg, verify_environment


class IsaacLabRuntime(IsaacRuntime):
    def __init__(self, cfg, task):
        import carb
        if cfg["tasks"] != [TASK]:
            raise ValueError("This adapter declares exactly " + TASK)
        self.cfg = cfg
        self.physics_errors = []
        self._physics_log = open(carb.settings.get_settings().get("/log/file"))
        self._physics_log.seek(0, 2)
        scene_cfg = make_cfg(cfg)
        if cfg.get("isaaclab"):
            verify_environment(scene_cfg, cfg)
        sim_cfg = scene_cfg.sim
        sim_cfg.device = cfg["device"]
        sim_cfg.use_fabric = True
        for key, value in cfg.get("physics", {}).items():
            if not key.startswith("gpu_") or not hasattr(sim_cfg.physx, key) or type(value) is not int or value <= 0:
                raise ValueError(f"Invalid GPU PhysX capacity: {key}={value}")
            setattr(sim_cfg.physx, key, value)
        self.sim = SimulationContext(sim_cfg)
        physics = self.sim.get_physics_context()
        if not physics.use_gpu_pipeline or not physics.is_gpu_dynamics_enabled():
            raise RuntimeError("Both GPU PhysX dynamics and tensor pipeline are required")
        self.device = torch.device(cfg["device"])
        self.decimation = scene_cfg.decimation
        for name, item in list(vars(scene_cfg.scene).items()):
            prim = getattr(item, "prim_path", "")
            if prim and "{ENV_REGEX_NS}" not in prim and self.sim.stage.GetPrimAtPath(prim):
                setattr(scene_cfg.scene, name, None)
        scene = TaskScene(scene_cfg.scene, "/World/task_0/envs", (0., 0., 0.), scene_cfg.cadre_interaction_bodies)
        bind_contact_bodies(scene)
        self.groups =[TaskGroup(cfg=scene_cfg, task=task, sim=self.sim, scene=scene, device=cfg["device"],
            num_envs=cfg["envs_per_task"], seed=cfg["seed"] + 10000 * int(os.getenv("RANK", "0")),
            common_step_counter=0, physics_dt=sim_cfg.dt, step_dt=sim_cfg.dt * self.decimation,
            max_episode_length=cfg["horizon"], extras={})]
        scene.cloner.filter_collisions(scene.physics_scene_path, "/World/cadre_collisions", list(scene.env_prim_paths),
                                       global_paths=sorted(scene._global_prim_paths))
        self.sim.reset()
        self.check_physics()
        group = self.groups[0]
        group.scene.update(self.sim.get_physics_dt())
        group.initialize()
        positions, _ = group.scene["table"].get_world_poses()
        expected = torch.tensor(scene_cfg.scene.table.init_state.pos, device=self.device)
        if not torch.allclose(positions - group.scene.env_origins, expected.expand_as(positions), atol=2e-5):
            raise RuntimeError("Static table and dynamic reset frames differ")
