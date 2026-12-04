"""Official stacking scene -> the unchanged CADRE snapshot schema and padded observation.

Cube collision bounds are measured from USD and must equal the taskpack registry.
Contacts come from filtered PhysX sensors: each finger against each cube, and each
upper cube against each lower cube. A lower cube supports an upper one when the contact force
on the upper cube points up and the upper cube is seated on the lower top face: its lowest point
within support.SEAT_TOLERANCE_M of that face and its center inside the face's horizontal footprint. A
side contact, whose force can tilt upward through friction, is not support.
"""
from __future__ import annotations

import copy

import numpy as np
import torch
from isaaclab.utils.math import matrix_from_quat

from cadre.envs.observation import rotation6
from cadre_libero.bridge import box_corners, collision_geometry

from .scene import CUBES, SIDES, cube_pairs, finger_sensor, pair_sensor
from .support import seated


def measured_pieces(scene, name):
    asset = scene[name]
    root = asset.cfg.prim_path.replace("env_.*", "env_0")
    return collision_geometry(scene.stage, root, asset.root_physx_view.prim_paths[0])


class StateBridge:
    def __init__(self, group, descriptor):
        self.group, self.scene, self.device = group, group.scene, torch.device(group.device)
        self.descriptor = copy.deepcopy(descriptor)
        if set(self.descriptor["entities"]) != set(CUBES):
            raise ValueError("The stacking registry must bind exactly " + ", ".join(CUBES))
        self.robot = self.scene["robot"]
        self.arm_ids = self.robot.find_joints("panda_joint[1-7]")[0]
        self.grip_ids = self.robot.find_joints("panda_finger_joint.*")[0]
        self.finger_ids = {side: self.robot.find_bodies("panda_" + side + "finger")[0][0] for side in SIDES}
        self.pieces = {name: measured_pieces(self.scene, name) for name in CUBES}
        self.geometry = {name: torch.as_tensor(np.concatenate([box_corners(p["lower"], p["upper"]) for p in pieces]),
                                               dtype=torch.float32, device=self.device)
                         for name, pieces in self.pieces.items()}
        for name, points in self.geometry.items():
            declared = self.descriptor["entities"][name]["local_collision_bounds"]
            for bound, measured in (("lower", points.amin(0)), ("upper", points.amax(0))):
                if not torch.allclose(measured.cpu(), torch.tensor(declared[bound]), atol=1e-6, rtol=0):
                    raise ValueError("Measured cube collision geometry differs from the taskpack: " + name)
        self._generation = 0
        self.invalidate()

    def invalidate(self, **kwargs):
        self._generation += 1
        self._state_cache = self._state_stamp = None

    def _stamp(self):
        return self.group.common_step_counter, self._generation

    def snapshot(self):
        stamp = self._stamp()
        if self._state_stamp != stamp or self._state_cache is None:
            self._state_cache, self._state_stamp = self._build_snapshot(), stamp
        return self._state_cache

    def _build_snapshot(self):
        n, origin = self.group.num_envs, self.scene.env_origins
        bodies, sites, fingers, contacts, support = {}, {}, {}, {}, {}
        for name in CUBES:
            data = self.scene[name].data
            position, rotation = data.root_pos_w - origin, matrix_from_quat(data.root_quat_w)
            bodies[name] = {"position": position.clone(), "rotation": rotation.clone(),
                            "corners": self.geometry[name][None] @ rotation.transpose(1, 2) + position[:, None],
                            "velocity": data.root_lin_vel_w.clone()}
            for site, info in self.descriptor["entities"][name].get("sites", {}).items():
                local = torch.tensor(info["position"], device=self.device, dtype=position.dtype)
                sites[site] = {"position": position + (rotation @ local[:, None]).squeeze(-1), "rotation": rotation.clone(),
                               "half_size": torch.tensor(info["half_size"], device=self.device).expand(n, -1)}
            fingers[name] = {}
            for side in SIDES:
                forces = self.scene.sensors[finger_sensor(side, name)].data.force_matrix_w
                if forces is None:
                    raise RuntimeError(f"Missing filtered finger forces for {name}")
                fingers[name][side] = forces.norm(dim=-1).flatten(1).amax(1) > .01
                fingers[name][side + "_force"] = forces.flatten(1, -2).sum(1).clone()
        for upper, lower in cube_pairs():
            force = self.scene.sensors[pair_sensor(upper, lower)].data.force_matrix_w.flatten(1, -2).sum(1)
            contacts[tuple(sorted((upper, lower)))] = force.norm(dim=-1) > .01
            # Normal force on the upper cube: upward when the lower cube supports it, seated on its top.
            support[(upper, lower)] = (force[:, 2] > .01) & seated(bodies[upper], bodies[lower], self.geometry[lower])
            support[(lower, upper)] = (force[:, 2] < -.01) & seated(bodies[lower], bodies[upper], self.geometry[upper])
        frame = self.scene["ee_frame"].data
        gripper = {"position": (frame.target_pos_w[:, 0] - origin).clone(),
                   "rotation": matrix_from_quat(frame.target_quat_w[:, 0]).clone(),
                   "aperture_fraction": (self.robot.data.joint_pos[:, self.grip_ids] / .04).clamp(0, 1).mean(-1)}
        for side, index in self.finger_ids.items():
            gripper[side + "_finger_body_position"] = (self.robot.data.body_pos_w[:, index] - origin).clone()
            gripper[side + "_finger_body_rotation"] = matrix_from_quat(self.robot.data.body_quat_w[:, index]).clone()
        return {"bodies": bodies, "sites": sites, "joints": {}, "finger_contacts": fingers,
                "contacts": contacts, "support_contacts": support, "gripper": gripper,
                "robot": {"arm_joint_position": self.robot.data.joint_pos[:, self.arm_ids].clone(),
                          "arm_joint_velocity": self.robot.data.joint_vel[:, self.arm_ids].clone(),
                          "finger_joint_position": self.robot.data.joint_pos[:, self.grip_ids].clone(),
                          "finger_joint_velocity": self.robot.data.joint_vel[:, self.grip_ids].clone()}}

    def observations(self, spec, state=None):
        state = self.snapshot() if state is None else state
        parts = [self.robot.data.joint_pos[:, self.arm_ids], self.robot.data.joint_vel[:, self.arm_ids],
                 state["gripper"]["position"], rotation6(state["gripper"]["rotation"]),
                 self.robot.data.joint_pos[:, self.grip_ids]]
        for keys, count, width, kind in zip(spec.names(self.descriptor), (spec.max_entities, spec.max_sites, spec.max_joints),
                                            (10, 13, 2), ("bodies", "sites", "joints")):
            values = torch.zeros((self.group.num_envs, count, width), device=self.device)
            for index, name in enumerate(keys):
                if kind == "joints":
                    raise ValueError("The stacking task has no articulated task joints")
                body = state[kind][name]
                values[:, index, :3] = body["position"]
                values[:, index, 3:9] = rotation6(body["rotation"])
                if kind == "sites":
                    values[:, index, 9:12] = body["half_size"]
                values[:, index, -1] = 1.
            parts.append(values.flatten(1))
        return torch.cat(parts, -1)
