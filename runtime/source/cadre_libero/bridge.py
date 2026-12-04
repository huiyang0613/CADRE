"""USD/PhysX -> existing CADRE tensor state and padded state observation.

Collision bounds are measured from USD at construction, then transformed on
CUDA. No MuJoCo body IDs, poses, joint axes or collision geometry are reused.
"""
from __future__ import annotations

import copy
import itertools
import numpy as np
import torch
from isaaclab.utils.math import matrix_from_quat
from pxr import Gf, Usd, UsdGeom, UsdPhysics

from cadre.envs.observation import rotation6
from cadre.framework.config import path, read, digest


def box_corners(lower, upper):
    return np.asarray(list(itertools.product(*zip(lower, upper))), dtype=np.float32)


def collision_geometry(stage, root, frame):
    """Collision mesh bounds in the meter-scaled, rotation-only rigid-body frame."""
    xforms = UsdGeom.XformCache(Usd.TimeCode.Default())
    matrix = xforms.GetLocalToWorldTransform(stage.GetPrimAtPath(frame)).RemoveScaleShear()
    inverse = matrix.GetInverse()
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render,
                                                   UsdGeom.Tokens.proxy], useExtentsHint=False)
    pieces = []
    for prim in Usd.PrimRange(stage.GetPrimAtPath(root), Usd.TraverseInstanceProxies()):
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        if not UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get():
            continue
        bound = cache.ComputeWorldBound(prim)
        r = bound.GetRange()
        if r.IsEmpty():
            continue
        points = [inverse.Transform(bound.GetMatrix().Transform(Gf.Vec3d(*map(float, p))))
                  for p in box_corners(r.GetMin(), r.GetMax())]
        values = np.asarray(points, dtype=np.float32)
        pieces.append({"path": str(prim.GetPath()), "lower": values.min(0), "upper": values.max(0)})
    if not pieces:
        raise ValueError(f"No measurable collision geometry: {root}")
    return pieces


class StateBridge:
    def __init__(self, group, cfg):
        self.group, self.scene, self.device = group, group.scene, torch.device(group.device)
        self.optimizations = cfg.get("runtime_optimizations", {})
        self._static_poses = {}
        self._state_cache = None
        self._state_stamp = None
        self._observation_cache = None
        self._observation_names = None
        self._generation = 0
        index = read(path(cfg["descriptor_root"]) / "index.json")
        self.descriptor = read(path(cfg["descriptor_root"]) / index[group.task["task_id"]])
        self.original_hash = digest(self.descriptor)
        self.bindings, self.geometry, self.pieces, self.sites, self.joints = {}, {}, {}, {}, {}
        self.entities = list(self.descriptor["entities"])
        self.robot = self.scene["robot"]
        self.program_observations = cfg.get("constraint_program", {}).get("enabled", False)
        if self.program_observations:
            self.finger_body_ids = {side: self.robot.find_bodies("panda_" + side + "finger")[0][0]
                                    for side in ("left", "right")}
        self.arm_ids = self.robot.find_joints("panda_joint[1-7]")[0]
        self.grip_ids = self.robot.find_joints("panda_finger_joint.*")[0]
        stage = self.scene.stage
        base = self.scene.env_prim_paths[0]
        for name, metadata in self.descriptor["entities"].items():
            asset_name = {"main_table": "table", "kitchen_table": "table"}.get(name, name)
            asset = self.scene[asset_name]
            root = getattr(self.group.cfg.scene, asset_name).prim_path.replace("env_.*", "env_0")
            if asset_name in self.scene.rigid_objects:
                frame = asset.root_physx_view.prim_paths[0]
                self.bindings[name] = (asset, None)
            elif asset_name in self.scene.articulations:
                body_name = asset.body_names[0]
                frame = self._find_body_prim(root, body_name)
                self.bindings[name] = (asset, 0)
            else:
                frame = root
                self.bindings[name] = (asset, "static")
            pieces = collision_geometry(stage, root, frame)
            self._geometry(name, pieces)
            lower = self.geometry[name].amin(0).tolist()
            upper = self.geometry[name].amax(0).tolist()
            metadata["local_collision_bounds"] = {"lower": lower, "upper": upper}
            for joint_name, joint_meta in metadata.get("joints", {}).items():
                short = joint_name.removeprefix(name + "_")
                ids = asset.find_joints(short)[0]
                if len(ids) != 1:
                    raise ValueError(f"Ambiguous joint binding: {joint_name}")
                self.joints[joint_name] = (asset, ids[0])
                joint_meta["range"] = asset.data.joint_pos_limits[0, ids[0]].tolist()
                old_body = joint_meta.get("body_name")
                if old_body:
                    layer = short.removesuffix("_level")
                    body_name = {"button": "knob", "microjoint": "microdoor"}.get(short, "drawer_" + layer)
                    found = asset.find_bodies(body_name)[0]
                    if len(found) != 1:
                        raise ValueError(f"No explicit USD drawer binding for {old_body}")
                    body_prim = self._find_body_prim(root, body_name)
                    self.bindings[old_body] = (asset, found[0])
                    body_pieces = collision_geometry(stage, body_prim, body_prim)
                    if short.endswith("_level"):
                        # USD attaches the handle as a separate rigid link with a
                        # fixed joint; it is not a child mesh of drawer_middle.
                        handle = self._find_body_prim(root, "wooden_cabinet_" + layer + "_handle")
                        body_pieces += collision_geometry(stage, handle, body_prim)
                    elif short == "microjoint":
                        # The microwave handle is likewise its own rigid link, fixed to the door.
                        handle = self._find_body_prim(root, "microhandle")
                        body_pieces += collision_geometry(stage, handle, body_prim)
                    self._geometry(old_body, body_pieces)
            # Rebind region slots to the current USD, preserving the fixed feature layout.
            for site_name, site in metadata.get("sites", {}).items():
                owner = site.get("body_name")
                if owner in self.bindings and owner != name and self.bindings[owner][1] not in (None, "static"):
                    # A region of a moving articulated link (a drawer interior) follows that link:
                    # its collision bounds without the handle, in the link frame.
                    pieces = [p for p in self.pieces[owner] if "handle" not in p["path"].lower()]
                    lo, hi = np.min([p["lower"] for p in pieces], 0), np.max([p["upper"] for p in pieces], 0)
                elif "local_position" in site:
                    # An interior the outer collision box cannot describe (the microwave's heating
                    # region): the registry's native site, in the root frame shared with USD.
                    owner = name
                    lo = np.asarray(site["local_position"]) - np.asarray(site["half_size"])
                    hi = np.asarray(site["local_position"]) + np.asarray(site["half_size"])
                else:
                    owner, lo, hi = name, np.asarray(lower), np.asarray(upper)
                position, half = (lo + hi) / 2, (hi - lo) / 2
                self.sites[site_name] = (owner, self._tensor(position), self._tensor(half))
                site["half_size"] = half.tolist()
        self._reground()

    def _tensor(self, values):
        return torch.as_tensor(values, dtype=torch.float32, device=self.device)

    def _find_body_prim(self, root, name):
        candidates = [str(p.GetPath()) for p in Usd.PrimRange(self.scene.stage.GetPrimAtPath(root))
                      if p.GetName() == name and p.HasAPI(UsdPhysics.RigidBodyAPI)]
        if len(candidates) != 1:
            raise ValueError(f"Expected one rigid body {root}/{name}, got {candidates}")
        return candidates[0]

    def _geometry(self, name, pieces):
        self.pieces[name] = pieces
        self.geometry[name] = self._tensor(np.concatenate([box_corners(p["lower"], p["upper"]) for p in pieces]))

    def _region(self, body, lower, upper, paths, label):
        return {"body": body, "position": ((lower + upper) / 2).tolist(),
                "rotation": np.eye(3).tolist(), "half_size": np.maximum((upper - lower) / 2, .002).tolist(),
                "geometry_source": label, "geom_names": paths}

    def _reground(self):
        for stage in self.descriptor["stages"]:
            c = stage["constraint"]
            body = c.get("interaction_body", c["subject"])
            c["geometry_source"] = "isaac_USD_collision_geometry"
            if c["operator"] in ("grasp_lift", "joint_target"):
                pieces = self.pieces[body]
                if c["operator"] == "joint_target":
                    pieces = [p for p in pieces if "handle" in p["path"].lower()]
                    if not pieces:
                        raise ValueError(f"Handle collision geometry missing for {body}; no drawer-center fallback")
                    pieces = [max(pieces, key=lambda p: np.prod(p["upper"] - p["lower"]))]
                    asset, joint = self.joints[c["joint"]]
                    c["joint_range"] = asset.data.joint_pos_limits[0, joint].tolist()
                    for goal in self.group.cfg.libero_config.goals:
                        if (goal.get("target") == c["subject"] and "native_joint_interval" in goal
                                and c["joint"] == c["subject"] + "_" + goal["joint"]):
                            from cadre.framework.config import reachable_joint_interval
                            c["target_interval"] = reachable_joint_interval(goal["native_joint_interval"], c["joint_range"])
                            c["target_predicate_source"] = {"source": "supplemental_Isaac_task_definition",
                                "native_interval": list(goal["native_joint_interval"]),
                                "reason": "Native goal intersected with USD limits; native solver overshoot tolerance remains unchanged"}
                elif "bowl" in self.descriptor["entities"][body]["category"]:
                    highest = max((p["lower"][2] + p["upper"][2]) / 2 for p in pieces)
                    rim = [p for p in pieces if (p["lower"][2] + p["upper"][2]) / 2 >= highest - .005]
                    pieces = list({p["path"]: p for axis in (0, 1) for sign in (-1, 1)
                                   for p in [max(rim, key=lambda p: sign * (p["lower"][axis] + p["upper"][axis]))]}.values())
                else:
                    points = self.geometry[body].cpu().numpy()
                    lo, hi = points.min(0), points.max(0)
                    center, half = (lo + hi) / 2, np.maximum((hi - lo) * .2, .005)
                    pieces = [{"lower": center - half, "upper": center + half, "path": "USD_collision_central_volume"}]
                c["phase_contract"]["interaction_regions"] = [self._region(body, p["lower"], p["upper"],
                    [p["path"]], "isaac_USD_collision_grasp_region") for p in pieces]
            elif c["operator"] == "in_region":
                # Container region is an explicit configurable initial approximation,
                # not a claim that the external AABB exactly describes the interior.
                name = c["reference"]
                native = self.descriptor["entities"].get(name, {}).get("sites", {}).get(c.get("site"), {})
                if "local_position" in native:
                    # The site's own interior (see the site rebinding above), not the outer box.
                    position, half = native["local_position"], native["half_size"]
                    source = "native_site_in_shared_root_frame"
                else:
                    points = self.geometry[name].cpu().numpy()
                    lo, hi = points.min(0), points.max(0)
                    inset = .008
                    lo[:2] += inset; hi[:2] -= inset
                    if (lo >= hi).any():
                        raise ValueError("Infeasible USD container bounds")
                    position, half = ((lo + hi) / 2).tolist(), ((hi - lo) / 2).tolist()
                    source = "isaac_USD_container_aabb_inset_8mm_requires_calibration"
                c.pop("site", None)
                c["reference_local_region"] = {"position": list(position), "rotation": np.eye(3).tolist(),
                                               "half_size": list(half)}
                c["geometry_source"] = source
            elif c["operator"] == "on_support":
                # Support contact plus live target collision footprint (same operator).
                c.pop("site", None)
                c.pop("reference_local_region", None)
        for i, final in enumerate(self.descriptor["final_constraints"]):
            matches = [s["constraint"] for s in self.descriptor["stages"] if s.get("persistent_final_goal")
                       and s["constraint"]["operator"] == final["operator"]
                       and s["constraint"]["subject"] == final["subject"]]
            self.descriptor["final_constraints"][i] = copy.deepcopy(matches[-1])
            self.descriptor["final_constraints"][i]["evaluation_scope"] = "final_goal"
        self.descriptor["provenance"]["isaac_conversion"] = {"source_descriptor_sha256": self.original_hash,
            "geometry": "USD_collision_geometry", "native_success": "RobotLearningLab predicate, independent of reward",
            "geometry_sha256": digest({name: points.cpu().numpy().round(6).tolist() for name, points in self.geometry.items()}),
            "container_region": "initial AABB with 8mm XY inset; needs physical validation",
            "joint_target_semantics": "native_goal_intersection_with_usd_limits.v1",
            "checkpoint_compatible_with_mujoco": False}
        if self.group.task.get("supplemental"):
            self.descriptor["provenance"]["isaac_conversion"].update(
                supplemental_task_sha256=digest(self.group.task["definition"]),
                native_success="Fixed supplemental Isaac task predicate; see task source_provenance")

    def invalidate(self, *, static=False):
        """Invalidate dynamic data after reset or an out-of-band scene edit.

        Normal task resets move rigid/articulated assets only. Relocating a
        static fixture or environment origin must additionally use static=True.
        Cache values are immutable snapshots: invalidation never edits tensors
        already retained by PPO or an evaluation trajectory.
        """
        self._generation += 1
        self._state_cache = self._state_stamp = self._observation_cache = None
        self._observation_names = None
        if static:
            self._static_poses.clear()

    def _stamp(self):
        return self.group.common_step_counter, self._generation

    def _pose(self, name):
        asset, index = self.bindings[name]
        if index == "static":
            if self.optimizations.get("static_pose_cache") and name in self._static_poses:
                return self._static_poses[name]
            pos, quat = asset.get_world_poses()
            if self.optimizations.get("static_pose_cache"):
                # XFormPrim defaults to per-prim CPU USD queries. Read fixed
                # fixtures once; retain the exact poses returned by that API.
                self._static_poses[name] = pos.clone(), quat.clone(), torch.zeros_like(pos)
                return self._static_poses[name]
            return pos, quat, torch.zeros_like(pos)
        if index is None:
            return asset.data.root_pos_w, asset.data.root_quat_w, asset.data.root_lin_vel_w
        return asset.data.body_pos_w[:, index], asset.data.body_quat_w[:, index], asset.data.body_lin_vel_w[:, index]

    def snapshot(self):
        """Read-only physical snapshot, shared within one control step."""
        if not self.optimizations.get("step_cache"):
            return self._build_snapshot()
        stamp = self._stamp()
        if self._state_stamp != stamp or self._state_cache is None:
            self._state_cache = self._build_snapshot()
            self._state_stamp = stamp
            self._observation_cache = None
        return self._state_cache

    def _build_snapshot(self):
        n, origin = self.group.num_envs, self.scene.env_origins
        bodies, sites, contacts, support, fingers = {}, {}, {}, {}, {}
        for name in self.bindings:
            pos, quat, velocity = self._pose(name)
            rotation = matrix_from_quat(quat)
            pos = pos - origin
            corners = self.geometry[name][None] @ rotation.transpose(1, 2) + pos[:, None]
            bodies[name] = {"position": pos.clone(), "rotation": rotation.clone(), "corners": corners,
                            "velocity": velocity.clone()}
        for name, (owner, local, half) in self.sites.items():
            body = bodies[owner]
            sites[name] = {"position": body["position"] + (body["rotation"] @ local[None, :, None]).squeeze(-1),
                           "rotation": body["rotation"], "half_size": half.unsqueeze(0).expand(n, -1)}
        zero = torch.zeros(n, dtype=torch.bool, device=self.device)
        for name in self.entities:
            fingers[name] = {}
            for side in ("left", "right"):
                sensor = self.scene.sensors.get(f"cadre_{side}_{name}")
                if sensor is None:
                    fingers[name][side] = zero.clone()
                else:
                    forces = sensor.data.force_matrix_w
                    if forces is None:
                        raise RuntimeError(f"Missing filtered finger forces for {name}")
                    fingers[name][side] = forces.norm(dim=-1).flatten(1).amax(1) > .01
                    if self.program_observations:
                        fingers[name][side + "_force"] = forces.flatten(1, -2).sum(1).clone()
        for goal in self.group.cfg.libero_config.goals:
            if "relationship" not in goal:
                continue
            subject, reference = goal["ref_obj"], goal["target"]
            forces = self.scene[f"contact_{reference}_{subject}"].data.force_matrix_w.flatten(1, -2).sum(1)
            contacts[tuple(sorted((subject, reference)))] = forces.norm(dim=-1) > .01
            # Sensor measures force on support; downward normal load is upward support on subject.
            support[(subject, reference)] = (forces[:, 2] < -.01)
        frame = self.scene["ee_frame"].data
        aperture = (self.robot.data.joint_pos[:, self.grip_ids] / .04).clamp(0, 1).mean(-1)
        gripper = {"position": (frame.target_pos_w[:, 0] - origin).clone(), "aperture_fraction": aperture}
        if self.program_observations:
            gripper["rotation"] = matrix_from_quat(frame.target_quat_w[:, 0]).clone()
            for side, index in self.finger_body_ids.items():
                gripper[side + "_finger_body_position"] = (self.robot.data.body_pos_w[:, index] - origin).clone()
                gripper[side + "_finger_body_rotation"] = matrix_from_quat(self.robot.data.body_quat_w[:, index]).clone()
        return {"bodies": bodies, "sites": sites,
                "joints": {name: asset.data.joint_pos[:, j].clone() for name, (asset, j) in self.joints.items()},
                "finger_contacts": fingers, "contacts": contacts, "support_contacts": support,
                "robot": {"arm_joint_position": self.robot.data.joint_pos[:, self.arm_ids].clone(),
                          "arm_joint_velocity": self.robot.data.joint_vel[:, self.arm_ids].clone(),
                          "finger_joint_position": self.robot.data.joint_pos[:, self.grip_ids].clone(),
                          "finger_joint_velocity": self.robot.data.joint_vel[:, self.grip_ids].clone()},
                "gripper": gripper}

    def observations(self, spec, state=None):
        state = self.snapshot() if state is None else state
        cacheable = self.optimizations.get("step_cache") and state is self._state_cache
        if cacheable and self._observation_cache is not None:
            stamp, cached_spec, observation = self._observation_cache
            if stamp == self._stamp() and cached_spec == spec:
                return observation
        frame = self.scene["ee_frame"].data
        parts = [self.robot.data.joint_pos[:, self.arm_ids], self.robot.data.joint_vel[:, self.arm_ids],
                 state["gripper"]["position"], rotation6(matrix_from_quat(frame.target_quat_w[:, 0])),
                 self.robot.data.joint_pos[:, self.grip_ids]]
        if self.optimizations.get("step_cache"):
            if self._observation_names is None or self._observation_names[0] != spec:
                self._observation_names = spec, spec.names(self.descriptor)
            names = self._observation_names[1]
        else:
            names = spec.names(self.descriptor)
        for keys, count, width, kind in zip(names, (spec.max_entities, spec.max_sites, spec.max_joints),
                                            (10, 13, 2), ("bodies", "sites", "joints")):
            values = torch.zeros((self.group.num_envs, count, width), device=self.device)
            for i, name in enumerate(keys):
                if kind == "joints":
                    asset, index = self.joints[name]
                    low, high = asset.data.joint_pos_limits[0, index]
                    values[:, i, 0] = (state[kind][name] - low) / (high - low).clamp_min(1e-8)
                else:
                    body = state[kind][name]
                    values[:, i, :3] = body["position"]
                    values[:, i, 3:9] = rotation6(body["rotation"])
                    if kind == "sites":
                        values[:, i, 9:12] = body["half_size"]
                values[:, i, -1] = 1.
            parts.append(values.flatten(1))
        observation = torch.cat(parts, -1)
        if cacheable:
            self._observation_cache = self._stamp(), spec, observation
        return observation


def portable_state(state, index):
    """Existing full trajectory schema consumed by CADRE's offline feedback."""
    out = {}
    for key, value in state.items():
        if key in ("contacts", "support_contacts", "native_contacts"):
            out[key] = [list(pair) for pair, flags in value.items() if bool(flags[index])]
        elif key == "joints":
            out[key] = {name: float(v[index]) for name, v in value.items()}
        elif key in ("gripper", "robot", "action"):
            out[key] = {name: v[index].cpu().tolist() for name, v in value.items()}
        else:
            out[key] = {name: {field: (v.cpu().tolist() if field == "half_size" and v.ndim == 1 else v[index].cpu().tolist())
                               for field, v in entry.items()} for name, entry in value.items()}
    return out
