#!/usr/bin/env python3
"""Validation/test pools and a near/middle/far reset bank for an official Isaac Lab task.

Pools: each seed resets one world through the official reset events (explicit
generator), and the physical state is saved, restored and compared. Every row
must stay put for ten zero-action control steps (gripper open).

Bank: demonstration-free. From a training-seed or validation start, the arm's own
OSC moves the grip point straight to a sampled point at a level distance from the
first cube to grasp (cube_2), keeping the initial gripper orientation; ten
zero-action steps then settle it. A row is admitted when the grip point ends
within its level and 1 cm of the target, no cube moved more than 2 mm and no
finger touches a cube.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import time

from isaaclab_scene import contract_cubes, open_scene, rel, scene_config, sha, write, zero_action

LEVELS = (("near", (.05, .1)), ("middle", (.1, .2)), ("far", (.2, .35)))
TARGET = "cube_2"
SETTLE_STEPS = 10
REACH_STEPS = 60


def restore(group, writer, ids, rows):
    writer.write(ids, rows)
    group.action_manager.reset(ids)
    group.scene.write_data_to_sim()
    group.sim.physics_sim_view.update_articulations_kinematic()
    group.scene.update(0.)
    group.bridge.invalidate()


def cube_positions(group):
    import torch
    from cadre_isaaclab.scene import CUBES
    return torch.stack([group.scene[c].data.root_pos_w - group.scene.env_origins for c in CUBES], 1)


def touching(group):
    state = group.bridge.snapshot()
    result = None
    for flags in state["finger_contacts"].values():
        for side in ("left", "right"):
            result = flags[side] if result is None else result | flags[side]
    return result


def sample(group, seeds, kind):
    """One official reset per seed, in world 0."""
    import torch
    from cadre_isaaclab.initial_states import capture, digest
    ids = torch.zeros(1, dtype=torch.long, device=group.device)
    rows = []
    for seed in seeds:
        group.reset_generator.manual_seed(seed)
        group.reset(ids)
        state = capture(group, 0)
        rows.append({"id": f"{kind}_seed_{seed}", "seed": seed, "state": state, "state_sha256": digest(state)})
    return rows


def settle_check(runtime, rows):
    """Restore every row, compare, and hold ten zero-action steps."""
    import torch
    from cadre_isaaclab.initial_states import StateWriter, capture
    group = runtime.groups[0]
    count = len(rows)
    ids = torch.arange(count, device=group.device)
    writer = StateWriter(group, {"rows": rows})
    restore(group, writer, ids, ids)
    errors = []
    for i, row in enumerate(rows):
        restored = capture(group, i)
        error = max(abs(a - b) for key in ("joint_pos", "joint_vel") for a, b in zip(restored["robot"][key], row["state"]["robot"][key]))
        error = max([error] + [abs(a - b) for c in row["state"]["objects"] for a, b in
                               zip(restored["objects"][c][:7], row["state"]["objects"][c][:7])])
        errors.append(error)
    start, grip = cube_positions(group)[:count].clone(), group.bridge.snapshot()["gripper"]["position"][:count].clone()
    for _ in range(SETTLE_STEPS):
        runtime.advance(zero_action(group))
    group.bridge.invalidate()
    moved = (cube_positions(group)[:count] - start).norm(dim=-1).amax(-1)
    drift = (group.bridge.snapshot()["gripper"]["position"][:count] - grip).norm(dim=-1)
    contact = touching(group)[:count]
    return errors, moved.tolist(), drift.tolist(), contact.tolist()


def reach(runtime, writer, bases, level, bounds, generator):
    import torch
    from cadre_isaaclab.initial_states import capture, digest
    group = runtime.groups[0]
    count = len(bases)
    ids = torch.arange(count, device=group.device)
    restore(group, writer, ids, ids)
    start = cube_positions(group)[:count].clone()
    grip = group.bridge.snapshot()["gripper"]["position"][:count].clone()
    cube = start[:, 1]
    direction = grip - cube
    direction /= direction.norm(dim=-1, keepdim=True)
    jitter = torch.randn((count, 3), device=group.device, generator=generator) * .01
    jitter -= (jitter * direction).sum(-1, keepdim=True) * direction
    lower, upper = bounds
    distances = lower + .01 + torch.rand(count, device=group.device, generator=generator) * (upper - lower - .02)
    target = cube + distances[:, None] * direction + jitter
    for _ in range(REACH_STEPS):
        action = zero_action(group)
        error = target - group.bridge.snapshot()["gripper"]["position"][:count]
        # CADRE OSC units: one action unit moves the grip point 5 cm.
        action[:count, :3] = (error / .05).clamp(-1, 1)
        runtime.advance(action)
        group.bridge.invalidate()
    reached = (group.bridge.snapshot()["gripper"]["position"][:count] - target).norm(dim=-1)
    for _ in range(SETTLE_STEPS):
        runtime.advance(zero_action(group))
    group.bridge.invalidate()
    state = group.bridge.snapshot()
    final = state["gripper"]["position"][:count]
    achieved = (final - state["bodies"][TARGET]["position"][:count]).norm(dim=-1)
    moved = (cube_positions(group)[:count] - start).norm(dim=-1).amax(-1)
    contact = touching(group)[:count]
    rows, diagnostics = [], []
    for i, base in enumerate(bases):
        reasons = []
        if float(reached[i]) > .01: reasons.append("reach_error")
        if not lower <= float(achieved[i]) < upper: reasons.append("distance")
        if float(moved[i]) > .002: reasons.append("object_displacement")
        if bool(contact[i]): reasons.append("finger_contact")
        record = {"seed": base["seed"], "level": level, "distance_m": float(achieved[i]),
                  "reach_error_m": float(reached[i]), "object_displacement_m": float(moved[i])}
        diagnostics.append({**record, "base": base["id"], "rejected": reasons})
        if not reasons:
            encoded = capture(group, i)
            rows.append({**record, "state": encoded, "state_sha256": digest(encoded)})
    return rows, diagnostics


def main():
    import torch
    from isaac_scene import isaac_app
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--taskpack", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, required=True, help="scratch folder for Kit logs")
    parser.add_argument("--seed", type=int, default=271828)
    args = parser.parse_args()
    import json
    from cadre_isaaclab.initial_states import SCHEMA, TEST_SEEDS, VALIDATION_SEEDS, digest
    states = args.taskpack / "inputs/initial_states"
    for name in ("validation", "test", "reset_bank"):
        if (states / f"{name}.json").exists():
            raise FileExistsError(states / f"{name}.json")
    contract = json.loads((args.taskpack / "inputs/environment_contract.json").read_text())
    descriptor = json.loads((args.taskpack / "source/descriptors/task_000.json").read_text())
    definition = json.loads((args.taskpack / "inputs/task_definition.json").read_text())
    cfg = scene_config(args.output, len(TEST_SEEDS), horizon=contract["task_horizon"], device=args.device,
                       cubes=contract_cubes(contract))
    with isaac_app(cfg):
        from cadre_isaaclab.initial_states import StateWriter
        runtime = open_scene(cfg, descriptor, definition)
        started = time.monotonic()
        try:
            group = runtime.groups[0]
            summary = {}
            pools = {}
            for kind, seeds in (("validation", VALIDATION_SEEDS), ("test", TEST_SEEDS)):
                rows = sample(group, seeds, kind)
                errors, moved, drift, contact = settle_check(runtime, rows)
                for row, error, m, d, c in zip(rows, errors, moved, drift, contact):
                    row.update(restore_max_abs_error=error, settle_object_displacement_m=m, settle_grip_drift_m=d, settle_finger_contact=c)
                bad = [r["id"] for r in rows if r["restore_max_abs_error"] > 1e-4 or r["settle_object_displacement_m"] > .002
                       or r["settle_grip_drift_m"] > .01 or r["settle_finger_contact"]]
                if bad or len({r["state_sha256"] for r in rows}) != len(rows):
                    raise ValueError(f"{kind}: states fail restoration/settling or repeat: {bad[:5]}")
                pools[kind] = {"schema": SCHEMA, "task_id": definition["task_id"], "kind": kind,
                               "generator": {"tool": rel(__file__), "sampler": "official reset events, one world per seed",
                                             "settle_control_steps": SETTLE_STEPS, "demonstrations_used": False},
                               "environment_contract_sha256": sha(args.taskpack / "inputs/environment_contract.json"), "rows": rows}
                summary[kind] = {"count": len(rows), "max_restore_error": max(errors), "max_settle_displacement_m": max(moved),
                                 "max_settle_grip_drift_m": max(drift)}
            # The bank is written after the pools so its hash names the final validation file.
            write(states / "validation.json", pools["validation"])
            write(states / "test.json", pools["test"])
            train_bases = sample(group, range(100, 150), "train")
            generator = torch.Generator(device=group.device).manual_seed(args.seed)
            rows, diagnostics = [], []
            for split, bases in (("train", train_bases), ("heldout", pools["validation"]["rows"])):
                writer = StateWriter(group, {"rows": bases})
                for level, bounds in LEVELS:
                    for sample_index in range(4):
                        accepted, checked = reach(runtime, writer, bases, level, bounds, generator)
                        for row in accepted:
                            row.update(split=split, id=f"{split}_{level}_seed_{row['seed']}_sample_{sample_index}")
                        rows += accepted
                        diagnostics += [{**d, "split": split, "sample": sample_index} for d in checked]
                    print(split, level, "accepted", sum(r["split"] == split and r["level"] == level for r in rows), flush=True)
            counts = {f"{split}/{level}": sum(r["split"] == split and r["level"] == level for r in rows)
                      for split in ("train", "heldout") for level, _ in LEVELS}
            if min(counts.values()) < 10:
                write(states / "reset_bank_rejected.json", diagnostics)
                raise ValueError("Too few admitted reach states: " + str(counts))
            write(states / "reset_bank.json", {"schema": SCHEMA, "task_id": definition["task_id"], "kind": "reset_bank",
                  "target": TARGET, "levels": [{"id": level, "distance_m": list(bounds)} for level, bounds in LEVELS],
                  "generator": {"tool": rel(__file__), "seed": args.seed, "demonstrations_used": False,
                                "rule": "official starts; the robot's OSC moves the grip point straight to a level-distance point from cube_2 with the initial orientation",
                                "reach_control_steps": REACH_STEPS, "settle_control_steps": SETTLE_STEPS,
                                "admission": "grip point within 1 cm of its target and inside the level, cube displacement <= 2 mm, no finger-cube contact",
                                "counts": counts, "seconds": time.monotonic() - started},
                  "validation_pool_sha256": sha(states / "validation.json"), "rows": rows, "diagnostics": diagnostics})
            summary["reset_bank"] = counts
            summary["canonical_sha256"] = {name: digest(json.loads((states / f"{name}.json").read_text()))
                                           for name in ("validation", "test", "reset_bank")}
            write(states / "states_receipt.json", summary)
            print(summary, flush=True)
        finally:
            runtime.close()


if __name__ == "__main__":
    main()
