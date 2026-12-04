"""Hash-pinned physical start states of the official stacking scene.

A row stores the robot joint state and every cube root state in environment-local
coordinates, exactly as sampled by the official reset events; no demonstration or
hand-placed layout enters a pool. Training resets draw new samples from the same
events with the group's generator.
"""
from __future__ import annotations

import hashlib
import json

SCHEMA = "cadre.isaaclab_initial_states.v1"
ORDERED = "ordered_v1"
SAMPLER = "official_reset_events_v1"
TRAIN_SEEDS = (0, 1_000_000_000)
VALIDATION_SEEDS = tuple(range(1_000_000_000, 1_000_000_050))
TEST_SEEDS = tuple(range(1_100_000_000, 1_100_004_096))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def capture(group, index):
    """One world's physical state as plain lists."""
    from .scene import CUBES
    robot = group.scene["robot"].data
    origin = group.scene.env_origins[index]
    objects = {}
    for cube in CUBES:
        root = group.scene[cube].data.root_state_w[index].clone()
        root[:3] -= origin
        objects[cube] = root.cpu().tolist()
    return {"robot": {"joint_pos": robot.joint_pos[index].cpu().tolist(),
                      "joint_vel": robot.joint_vel[index].cpu().tolist()},
            "objects": objects}


def load(filename, expected_hash=None):
    from cadre.framework.config import path
    value = json.loads(path(filename).read_text())
    if value.get("schema") != SCHEMA or not value.get("rows"):
        raise ValueError(f"Invalid Isaac Lab state pool: {filename}")
    if expected_hash is not None and digest(value) != expected_hash:
        raise ValueError(f"Initial-state file changed: {filename}")
    rows = value["rows"]
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate state IDs")
    for row in rows:
        if digest(row["state"]) != row["state_sha256"]:
            raise ValueError("Physical state row hash changed: " + row["id"])
    if value.get("kind") != "reset_bank":
        if len({r["seed"] for r in rows}) != len(rows) or len({r["state_sha256"] for r in rows}) != len(rows):
            raise ValueError("Evaluation pools require distinct seeds AND physical states")
    return value


def validate(cfg):
    from cadre.framework.config import path
    options = cfg.get("initial_states")
    if not options or set(options) != {"training", "pools", "evaluation_coverage"}:
        raise ValueError("Declare official-event training resets, validation/test pools and ordered coverage")
    if options["evaluation_coverage"] != ORDERED or set(options["pools"]) != {"validation", "test"}:
        raise ValueError("Isaac Lab tasks require ordered_v1 validation/test coverage")
    if options["training"] != {"sampler": SAMPLER, "seed_range": list(TRAIN_SEEDS)}:
        raise ValueError("Training must use the declared official reset events")
    contract_sha = hashlib.sha256(path(cfg["isaaclab"]["environment_contract"]).read_bytes()).hexdigest()
    pools = {}
    for name, count in (("validation", 50), ("test", len(TEST_SEEDS))):
        entry = options["pools"][name]
        if entry["count"] != count:
            raise ValueError(f"{name} requires exactly {count} states")
        pool = load(entry["path"], entry["sha256"])
        if pool.get("environment_contract_sha256") != contract_sha:
            raise ValueError("State pool belongs to a different environment contract")
        if pool["task_id"] != cfg["tasks"][0] or len(pool["rows"]) != count or pool["kind"] != name:
            raise ValueError("Initial-state task, split or count mismatch")
        if any(type(r["seed"]) is not int or not TRAIN_SEEDS[1] <= r["seed"] < 2**31 for r in pool["rows"]):
            raise ValueError("Evaluation seed overlaps training or is invalid")
        pools[name] = pool
    if ({r["seed"] for r in pools["validation"]["rows"]} & {r["seed"] for r in pools["test"]["rows"]}
            or {r["state_sha256"] for r in pools["validation"]["rows"]} & {r["state_sha256"] for r in pools["test"]["rows"]}):
        raise ValueError("Validation/test leakage")
    active = cfg.get("evaluation_pool", "validation")
    if active not in pools:
        raise ValueError("ordered_v1 requires eval_episodes equal to the active pool size")
    from cadre.framework.backends.isaac import evaluation_rows
    start, stop = evaluation_rows(cfg, len(pools[active]["rows"]))
    if cfg["eval_episodes"] != stop - start:
        raise ValueError("ordered_v1 requires eval_episodes equal to the active pool size")


class StateWriter:
    def __init__(self, group, value):
        import torch
        from .scene import CUBES
        self.group = group
        rows = value["rows"]
        device = group.device
        self.joint_pos = torch.tensor([r["state"]["robot"]["joint_pos"] for r in rows], device=device)
        self.joint_vel = torch.tensor([r["state"]["robot"]["joint_vel"] for r in rows], device=device)
        self.objects = {cube: torch.tensor([r["state"]["objects"][cube] for r in rows], device=device) for cube in CUBES}

    def write(self, ids, rows):
        if not len(ids):
            return
        scene = self.group.scene
        robot = scene["robot"]
        position, velocity = self.joint_pos[rows], self.joint_vel[rows]
        robot.set_joint_position_target(position, env_ids=ids)
        robot.set_joint_velocity_target(velocity, env_ids=ids)
        robot.write_joint_state_to_sim(position, velocity, env_ids=ids)
        for cube, states in self.objects.items():
            root = states[rows].clone()
            root[:, :3] += scene.env_origins[ids]
            scene[cube].write_root_state_to_sim(root, env_ids=ids)


class DeclaredStates:
    def __init__(self, group, cfg):
        self.group = group
        self.evaluation = cfg.get("runtime_mode") == "evaluation"
        self.last_ids = [None] * group.num_envs
        if self.evaluation:
            entry = cfg["initial_states"]["pools"][cfg.get("evaluation_pool", "validation")]
            self.pool = load(entry["path"], entry["sha256"])
            from cadre.framework.backends.isaac import evaluation_rows
            self.start, stop = evaluation_rows(cfg, len(self.pool["rows"]))
            self.count = stop - self.start
            if group.num_envs not in (self.count, 2 * self.count):
                raise ValueError("Ordered evaluation uses one pool cohort, or two curriculum cohorts")
            self.writer = StateWriter(group, self.pool)

    def reset(self, ids):
        if self.evaluation:
            rows = self.start + ids % self.count
            self.writer.write(ids, rows)
            labels = [self.pool["rows"][i]["id"] for i in rows.cpu().tolist()]
        else:
            # The official reset events already sampled these worlds from the group generator.
            labels = [f"official_reset_seed_{self.group.seed}_episode_{int(self.group.episode_ids[i])}_world_{i}"
                      for i in ids.cpu().tolist()]
        for i, label in zip(ids.cpu().tolist(), labels):
            self.last_ids[i] = label

    def initial_id(self, index):
        return self.last_ids[index]
