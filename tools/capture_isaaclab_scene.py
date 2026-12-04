#!/usr/bin/env python3
"""Capture measured official Isaac Lab scene facts, labelled cameras and initialization checks."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from isaaclab_scene import contract_cubes, open_scene, rel, scene_config, sha, write, zero_action


def cpu(state):
    return {k: cpu(v) for k, v in state.items()} if isinstance(state, dict) else (
        state.detach().cpu().clone() if hasattr(state, "detach") else state)


def frame(runtime, group, name):
    runtime.sim.render()
    group.scene.update(group.step_dt)
    camera = group.scene[name]
    camera.update(max(group.step_dt, camera.cfg.update_period), force_recompute=True)
    return camera.data.output["rgb"][0, ..., :3].cpu().numpy()


def main():
    import imageio.v2 as imageio
    import torch
    from isaac_scene import isaac_app
    from generate_initialization import CAMERAS, image_name, label
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--taskpack", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--decomposition", type=Path, help="recorded for the reward phase; the goal comes from the instruction")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--size", type=int, default=384)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    contract = json.loads((args.taskpack / "inputs/environment_contract.json").read_text())
    descriptor = json.loads((args.taskpack / "source/descriptors/task_000.json").read_text())
    definition = json.loads((args.taskpack / "inputs/task_definition.json").read_text())
    if args.decomposition and json.loads(args.decomposition.read_text())["task_id"] != definition["task_id"]:
        raise ValueError("Decomposition belongs to another task")
    # The contract's cubes: all three, or the two-cube variant (cube_2 on cube_1).
    cfg = scene_config(args.output / "kit", 1, horizon=contract["task_horizon"], device=args.device, render=True,
                       size=args.size, cubes=contract_cubes(contract))
    with isaac_app(cfg, cameras=True):
        from cadre.framework.state import portable_state
        from cadre_isaaclab.initial_states import StateWriter, capture, load
        from cadre_isaaclab.native import namespace
        from cadre_isaaclab.scene import CUBES
        from build_isaaclab_states import restore
        from cadre_isaaclab.native import NativeGoals
        runtime = open_scene(cfg, descriptor, definition)
        try:
            group = runtime.groups[0]
            bridge = group.bridge
            ids = torch.zeros(1, dtype=torch.long, device=group.device)
            validation = load(args.taskpack / "inputs/initial_states/validation.json")
            bank = load(args.taskpack / "inputs/initial_states/reset_bank.json")
            states, sources = {}, {}
            group.reset_generator.manual_seed(100)
            group.reset(ids)
            initial = {"id": "train_seed_100", "seed": 100, "state": capture(group, 0)}
            samples = {"official_initial_train": initial, "official_initial_heldout": validation["rows"][0]}
            samples.update({"reset_" + level: next(r for r in bank["rows"] if r["level"] == level and r["split"] == "train")
                            for level in ("near", "middle", "far")})
            for name, row in samples.items():
                restore(group, StateWriter(group, {"rows": [row]}), ids, ids)
                states[name], sources[name] = cpu(bridge.snapshot()), row["id"]
            # The instruction names this goal; the native rule verifies the constructed state.
            pairs = [(upper, base) for upper, base in (("cube_2", "cube_1"), ("cube_3", "cube_2")) if upper in CUBES]
            goal = json.loads(json.dumps(initial))
            lower = descriptor["entities"]["cube_1"]["local_collision_bounds"]
            height = lower["upper"][2] - lower["lower"][2]
            for upper, base in pairs:
                pose = list(goal["state"]["objects"][base])
                pose[2] += height
                goal["state"]["objects"][upper] = pose[:7] + [0.] * 6
            restore(group, StateWriter(group, {"rows": [goal]}), ids, ids)
            for _ in range(10):
                runtime.advance(zero_action(group))
            bridge.invalidate()
            native = NativeGoals(group, None).evaluate().cpu().tolist()
            if native != [True]:
                raise ValueError("Constructed instructed goal failed the native evaluator: " + str(native))
            states["instructed_goal"] = cpu(bridge.snapshot())
            sources["instructed_goal"] = " and ".join(f"{upper} on {base}" for upper, base in pairs) + ", gripper open, 10 control steps"
            for pair in pairs:
                if not bool(states["instructed_goal"]["support_contacts"][pair][0]):
                    raise ValueError("Cube support force has the wrong direction: " + str(pair))
            portable = portable_state(states["official_initial_train"], 0)
            initial_facts = {k: v for k, v in portable.items() if k != "contacts"}
            for values in initial_facts["bodies"].values():
                values.pop("corners", None)
            images = {camera: image_name(camera) for camera in CAMERAS}
            facts = {"schema": "cadre.isaaclab_initial_scene_input.v1", "task_id": definition["task_id"],
                     "instruction": definition["instruction"],
                     "backend": "official Isaac Lab Isaac-Stack-Cube-Franka-v0 on GPU PhysX, with the 7D relative OSC action of the Isaac LIBERO tasks",
                     "coordinate_convention": {"positions": "environment-local metres", "rotations": "3x3 body-to-world matrices", "world_up": "+Z"},
                     "scene_entities": bridge.descriptor["entities"], "identity_bindings": bridge.descriptor["bindings"],
                     "initial_state": initial_facts, "articulated_parts": {},
                     "robot": {"kind": "single Franka Panda arm with parallel gripper", "gripper_reference": "gripper",
                               "grip_point": "state.gripper.position: the official end-effector frame (panda_hand + 0.1034 m) between the fingertips",
                               "aperture": "state.gripper.aperture_fraction: 1 fully open, 0 closed", "joint_state": "state.robot.arm_joint_position / arm_joint_velocity [7] (rad, rad/s) and finger_joint_position / finger_joint_velocity [2]",
                               "finger_bodies": "state.gripper.left_finger_body_position and right_finger_body_position",
                               "contact_observation_interface": {
                                   "tuple_keyed_maps": ["state.contacts", "state.support_contacts"],
                                   "tuple_keyed_map_access": "Read one pair with a two-name list path element, exactly as the pair is listed in state_interface, e.g. [\"state\", \"support_contacts\", [\"cube_2\", \"cube_1\"]]; roles such as $subject may appear inside the pair.",
                                   "support_contacts": "(upper, lower) is true when lower supports upper: the contact force on upper from lower points up by more than 0.01 N and upper is seated on lower's top face (lowest point within 0.01 m of it, center inside its horizontal footprint); a side contact is not support. (lower, upper) is the same with the force pointing down.",
                                   "contacts": "unordered pairs, listed sorted; true when the two bodies touch with more than 0.01 N.",
                                   "readable_finger_contacts": "state.finger_contacts.<entity>.left/right are bool tensors; left_force/right_force are 3D force tensors.",
                                   "other_readable_fields": "The measured body/site poses, body corners and velocities, gripper pose and aperture shown in state_interface use ordinary string keys and are readable. The robot's arm and finger joint positions and velocities (state.robot) are readable; a static robot has every arm joint speed near 0."}},
                     "native_success": {"namespace": namespace(), "rule": (
                         "cube_2 above cube_1 and cube_3 above cube_2: horizontal distance < 0.04 m, height difference < 0.0518 m and positive, both gripper fingers fully open (0.04 m within 1e-4)"
                         if len(pairs) == 2 else
                         "cube_2 above cube_1: horizontal distance < 0.04 m, height difference within 0.005 m of 0.0468 m with cube_2 higher, both gripper fingers fully open (0.04 m within 1e-4)")},
                     "supported_operators": ["grasp_lift", "in_region", "on_support", "directional_region", "joint_target"],
                     "operator_field_contracts": {
                         "grasp_lift": {"subject": "object entity ID", "reference": "gripper"},
                         "on_support": {"subject": "supported entity ID", "reference": "support entity ID", "site": "named surface site owned by reference"},
                         "in_region": {"subject": "contained entity ID", "reference": "container entity ID", "site": "named region site owned by reference"}},
                     "images": images, "image_semantics": "official table and wrist camera poses at the recorded initial state, with entity labels in side panels",
                     "prohibited_inputs_used": False, "compiled_decomposition_provided": False,
                     "old_reward_implementation_provided": False, "historical_memory_provided": False,
                     "source_refs": {"initial_state": sources["official_initial_train"], "geometry": bridge.descriptor["provenance"]["isaaclab"]}}
            write(args.output / "input.json", facts)
            write(args.output / "registry_descriptor.json", bridge.descriptor)
            torch.save(states, args.output / "states.pt")
            restore(group, StateWriter(group, {"rows": [initial]}), ids, ids)
            for name in CAMERAS:
                raw = frame(runtime, group, name)
                imageio.imwrite(args.output / ("raw_" + image_name(name)), raw)
                label(raw, args.output / image_name(name), f"{name} / {definition['task_id']}", facts)
            files = ["input.json", "registry_descriptor.json", "states.pt"] + [image_name(camera) for camera in CAMERAS]
            write(args.output / "capture.json", {"schema": "cadre.isaaclab_scene_capture.v1", "task_id": definition["task_id"],
                  "taskpack": rel(args.taskpack), "tool": rel(__file__), "states": sources, "native_goal_evaluation": native,
                  "decomposition_sha256": sha(args.decomposition) if args.decomposition else None,
                  "reset_bank_sha256": sha(args.taskpack / "inputs/initial_states/reset_bank.json"),
                  "files": {name: sha(args.output / name) for name in files}})
            print({"states": list(states), "native_goal": native, "output": rel(args.output)}, flush=True)
        finally:
            runtime.close()


if __name__ == "__main__":
    main()
