"""Write declared LIBERO scene states into Isaac worlds without physics steps.

A state file (schema cadre.isaac_initial_states.v1) lists robot joint positions
and, per scene asset, a root pose in the environment frame plus articulation
joint positions. Rows are settled in Isaac once, offline, by
tools/settle_isaac_states.py; writing them at reset needs no integration.
"""
from __future__ import annotations

import torch

from cadre.framework.backends.isaac import training_rows
from cadre.framework.config import digest, path, read

SCHEMA = "cadre.isaac_initial_states.v1"
SETTLED = "cadre.isaac_settled_states.v1"


def load(filename, expected_hash=None, *, settled=True):
    value = read(path(filename))
    if value.get("schema") != (SETTLED if settled else SCHEMA):
        raise ValueError(f"Unsupported initial-state file: {filename}")
    if expected_hash is not None and digest(value) != expected_hash:
        raise ValueError(f"Initial-state file changed: {filename}")
    if not value["rows"]:
        raise ValueError(f"Initial-state file has no rows: {filename}")
    return value


class StateWriter:
    """Tensors for one state file, bound to one task group's assets."""

    def __init__(self, group, value):
        self.group, self.device = group, torch.device(group.device)
        scene = group.scene
        tensor = lambda values: torch.tensor(values, device=self.device, dtype=torch.float32)
        self.ids = [r["id"] for r in value["rows"]]
        self.robot = scene["robot"]
        self.robot_joints = [self._joint(self.robot, name) for name in value["robot_joint_names"]]
        self.robot_positions = tensor([r["robot_joint_position"] for r in value["rows"]])
        self.assets = {}
        for name, meta in value["assets"].items():
            asset = scene[name]
            if (meta["kind"] == "articulation") != (name in scene.articulations):
                raise ValueError(f"Asset kind differs from the Isaac scene: {name}")
            roots = tensor([r["objects"][name]["root_pose"] for r in value["rows"]])
            joints = [self._joint(asset, joint) for joint in meta["joints"]]
            positions = tensor([[r["objects"][name]["joint_position"][j] for j in meta["joints"]]
                                for r in value["rows"]]) if joints else None
            self.assets[name] = (asset, roots, joints, positions)
        dynamic = set(scene.rigid_objects) | set(scene.articulations) - {"robot"}
        if set(self.assets) != dynamic:
            raise ValueError(f"State file assets {sorted(self.assets)} differ from the scene {sorted(dynamic)}")

    @staticmethod
    def _joint(asset, name):
        found = asset.find_joints(name)[0]
        if len(found) != 1:
            raise ValueError(f"Ambiguous state joint: {name}")
        return found[0]

    def __len__(self):
        return len(self.ids)

    def write(self, env_ids, rows):
        """Write rows[i] into world env_ids[i]; velocities are zero."""
        if not len(env_ids):
            return
        origins = self.group.scene.env_origins[env_ids]
        positions = self.robot.data.default_joint_pos[env_ids].clone()
        positions[:, self.robot_joints] = self.robot_positions[rows]
        limits = self.robot.data.joint_pos_limits[env_ids]
        torch._assert_async(((positions >= limits[..., 0] - 1e-5) & (positions <= limits[..., 1] + 1e-5)).all(),
                            "Initial robot joints outside USD limits")
        self.robot.write_joint_state_to_sim(positions, torch.zeros_like(positions), env_ids=env_ids)
        self.robot.set_joint_position_target(positions, env_ids=env_ids)
        self.robot.set_joint_velocity_target(torch.zeros_like(positions), env_ids=env_ids)
        zero = torch.zeros((len(env_ids), 6), device=self.device)
        for asset, roots, joints, joint_positions in self.assets.values():
            pose = roots[rows].clone()
            pose[:, :3] += origins
            asset.write_root_pose_to_sim(pose, env_ids=env_ids)
            asset.write_root_velocity_to_sim(zero, env_ids=env_ids)
            if joints:
                q = asset.data.default_joint_pos[env_ids].clone()
                q[:, joints] = joint_positions[rows]
                asset.write_joint_state_to_sim(q, torch.zeros_like(q), env_ids=env_ids)
                asset.set_joint_position_target(q, env_ids=env_ids)


def capture(writer, env_ids):
    """Current robot, root and articulation state of env_ids in the state-file layout."""
    group = writer.group
    origins = group.scene.env_origins[env_ids]
    robot = writer.robot.data.joint_pos[env_ids][:, writer.robot_joints].cpu()
    objects = {}
    for name, (asset, _, joints, _) in writer.assets.items():
        root = asset.data.root_pose_w[env_ids].clone()
        root[:, :3] -= origins
        speed = asset.data.root_lin_vel_w[env_ids].norm(dim=-1)
        objects[name] = {"root_pose": root.cpu(), "speed": speed.cpu(),
                         "joint_position": asset.data.joint_pos[env_ids][:, joints].cpu() if joints else None}
    return robot, objects


class DeclaredStates:
    """Every reset starts from a declared state: random official training states in
    training, pool state k in evaluation world k (ordered coverage)."""

    def __init__(self, group, cfg):
        options = cfg["initial_states"]
        self.group, self.evaluation = group, cfg.get("runtime_mode") == "evaluation"
        if self.evaluation:
            self.pool = cfg.get("evaluation_pool", "validation")
            entry = options["pools"][self.pool]
            value = load(entry["path"], entry["sha256"])
            if len(value["rows"]) != entry["count"]:
                raise ValueError("Pool size differs from its declaration")
            from cadre.framework.backends.isaac import evaluation_rows
            self.start, stop = evaluation_rows(cfg, len(value["rows"]))
            self.allowed = stop - self.start
        else:
            self.pool = "official_training"
            value = load(options["official"]["path"], options["official"]["sha256"])
            self.allowed = training_rows(options, len(value["rows"]))
        self.writer = StateWriter(group, value)
        self.generator = torch.Generator(device=group.device).manual_seed(group.seed + 314159)
        self.last = torch.full((group.num_envs,), -1, device=group.device, dtype=torch.long)

    def reset(self, ids):
        if self.evaluation:
            rows = self.start + ids % self.allowed
        else:
            rows = torch.randint(self.allowed, (len(ids),), device=ids.device, generator=self.generator)
        self.writer.write(ids, rows)
        self.last[ids] = rows

    def initial_id(self, index):
        return self.writer.ids[int(self.last[index])]

    def description(self):
        return {"source": self.pool, "rows": self.allowed,
                "selection": "pool state k in world k" if self.evaluation else "uniform over official training states"}
