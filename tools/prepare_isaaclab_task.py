#!/usr/bin/env python3
"""Freeze the official Isaac Lab stacking scene: settings, geometry, success source pins.

Writes, under taskpacks/<name>/:
- inputs/task_definition.json and inputs/environment_contract.json: the task identity,
  every physical/control setting read from the constructed official configuration,
  the frozen horizon and the SHA-256 of each top-level asset file;
- source/descriptors/: the scene registry (cube collision bounds measured from USD);
- inputs/native_success.json: the official termination term with its sources copied
  under native_sources/ and pinned by hash;
- inputs/reward_config.json and inputs/task_bundle.json.

Initial states (tools/build_isaaclab_states.py), R0, courses and the training
configuration are added by later steps.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import urllib.request

from isaaclab_scene import ROOT, PROJECT, open_scene, rel, scene_config, sha, write

NATIVE_SOURCES = ("isaaclab_tasks/manager_based/manipulation/stack/mdp/terminations.py",
                  "isaaclab_tasks/manager_based/manipulation/stack/mdp/franka_stack_events.py",
                  "isaaclab_tasks/manager_based/manipulation/stack/stack_env_cfg.py",
                  "isaaclab_tasks/manager_based/manipulation/stack/config/franka/stack_joint_pos_env_cfg.py",
                  "isaaclab_assets/robots/franka.py")
INSTRUCTION = ("Stack the red cube (cube_2) on the blue cube (cube_1), then stack the green cube (cube_3) "
               "on the red cube, and open the gripper to release it.")
PAIR_INSTRUCTION = "Stack the red cube (cube_2) on the blue cube (cube_1) and open the gripper to release it."
COLORS = {"cube_1": "blue", "cube_2": "red", "cube_3": "green"}


def asset_digest(url):
    import hashlib
    with urllib.request.urlopen(url, timeout=60) as response:
        data = response.read()
    return {"url": url, "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}


def registry(measured):
    import numpy as np
    from cadre_libero.bridge import box_corners
    from cadre_isaaclab.initial_states import digest
    from cadre_isaaclab.scene import CUBES, TASK
    entities = {}
    for name in CUBES:
        points = np.concatenate([box_corners(p["lower"], p["upper"]) for p in measured[name]])
        low, high = points.min(0), points.max(0)
        entities[name] = {"category": COLORS[name] + " cube", "body_name": name,
                          "local_collision_bounds": {"lower": low.tolist(), "upper": high.tolist()},
                          "joints": {}, "sites": {name + "_top": {
                              "body": name, "position": [0., 0., float(high[2])], "rotation": np.eye(3).tolist(),
                              "half_size": [float(high[0]), float(high[1]), 0.],
                              "geometry_source": "Isaac Lab USD collision top surface"}}}
    pieces = {name: [{k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in piece.items()}
                     for piece in measured[name]] for name in CUBES}
    return {"schema_version": "cadre.descriptor.v1", "reward_version": "pending_R0", "task_id": TASK,
            "suite": "isaaclab", "instruction": instruction(), "status": "pending",
            "source": {"dataset_relative_path": None, "bddl_relative_path": None, "preview_paths": {}},
            "provenance": {"generator": "native_isaaclab_scene_registry_v1", "visual_agent_used": False,
                           "goal_section_used": False, "obj_of_interest_used": False,
                           "isaaclab": {"geometry": "Isaac Lab USD collision bounds", "geometry_sha256": digest(pieces),
                                        "demonstrations_used": False, "checkpoint_compatible_with_other_backends": False}},
            "bindings": {COLORS[name] + " cube": {"phrase": COLORS[name] + " cube", "candidates": [name], "instances": [name],
                                                 "identity_scope": "native_task_instance"} for name in CUBES},
            "entities": entities, "stages": [], "final_constraints": [], "issues": []}


def instruction():
    from cadre_isaaclab.scene import ALL_CUBES, CUBES
    return INSTRUCTION if len(CUBES) == len(ALL_CUBES) else PAIR_INSTRUCTION


def main():
    from isaac_scene import isaac_app
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--name", default="stack_cube_isaaclab_v1")
    parser.add_argument("--horizon", type=int, required=True, help="explicitly selected, frozen episode budget")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, required=True, help="scratch folder for Kit logs")
    parser.add_argument("--cubes", nargs="+", default=None, help="cube_1 cube_2 for the two-cube variant")
    args = parser.parse_args()
    target = ROOT / "taskpacks" / args.name
    if target.exists():
        raise FileExistsError("Taskpack inputs are immutable: " + str(target))
    cfg = scene_config(args.output, 1, horizon=args.horizon, device=args.device, cubes=args.cubes)
    with isaac_app(cfg):
        from cadre_isaaclab.bridge import StateBridge, measured_pieces
        from cadre_isaaclab.native import NAMESPACE, SCHEMA, installed_root, namespace
        from cadre_isaaclab.scene import CUBES, TASK, environment_facts, make_cfg
        facts = environment_facts(make_cfg(cfg))
        if abs(args.horizon * facts["sim"]["dt"] * facts["sim"]["decimation"] - 30.0) > 1e-9:
            raise ValueError("This declared task uses the official 30 s episode")
        runtime = open_scene(cfg)
        try:
            group = runtime.groups[0]
            # The registry pins these measured bounds; every later run re-measures and compares.
            scene = registry({name: measured_pieces(group.scene, name) for name in CUBES})
            StateBridge(group, scene)
        finally:
            runtime.close()
        assets = {"robot": facts["robot"]["usd_path"], "table": facts["table"]["usd_path"],
                  **{name: value["usd_path"] for name, value in facts["objects"].items()}}
        asset_pins = {name: asset_digest(url) for name, url in assets.items()}
        full = namespace() == NAMESPACE
        write(target / "inputs/task_definition.json", {"task_id": TASK, "suite": "isaaclab", "instruction": instruction(), "index": 0})
        write(target / "inputs/environment_contract.json", {"schema": "cadre.isaaclab_environment.v1", "native": facts,
              "task_horizon": args.horizon, "assets": asset_pins,
              "declared_changes": {"arm_action": "joint-position targets replaced by the 7D relative OSC of the Isaac LIBERO tasks "
                                                  "(gains, scales, gravity-free robot links, zero arm PD gains)",
                                   "reset_sampling": "official event parameters, drawn from the group's explicit generator and vectorized over worlds",
                                   "sensors": "filtered finger-cube and cube-cube contact sensors; cameras only when rendering"},
              "observation_rule": "robot + decomposition-referenced entities/sites; shared CADRE ObservationSpec",
              "state_coordinates": "environment-local metres, wxyz quaternion converted to body-to-world matrices",
              "contact_threshold_newton": .01,
              "success": ("unmodified mdp.cubes_stacked with its default thresholds" if full else
                          "mdp.cubes_stacked's rule and default thresholds for cube_2 on cube_1, both fingers open (native.pair_stacked)"),
              "seed_protocol": "training: official reset events from the group generator; validation/test: one world per disjoint seed, restored by state"})
        write(target / "source/descriptors/task_000.json", scene)
        write(target / "source/descriptors/index.json", {TASK: "task_000.json"})
        pinned, installed = {}, {}
        for name in NATIVE_SOURCES:
            package, relative = name.split("/", 1)
            source = installed_root(package) / relative
            destination = target / "native_sources" / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)
            pinned[rel(destination)] = installed[name] = sha(destination)
        write(target / "inputs/native_success.json", {"schema": SCHEMA, "namespace": namespace(), "tasks": [TASK],
              "source_sha256": pinned, "installed_source_sha256": installed,
              "definition": ("Call the installed, hash-pinned stack mdp.cubes_stacked(env) directly; no CADRE goal rewrite" if full else
                             "cadre_isaaclab.native.pair_stacked: the pinned mdp.cubes_stacked rule and defaults for cube_2 on cube_1")})
        reward = Path(__file__).resolve().parents[1] / "taskpacks/pick_place_salad_isaac_v1/inputs/reward_config.json"
        shutil.copyfile(reward, target / "inputs/reward_config.json")
        write(target / "inputs/task_bundle.json", {"schema": "cadre.isaaclab_taskpack.v1", "task_id": TASK,
              "task_definition": "inputs/task_definition.json", "scene_registry": "source/descriptors/task_000.json",
              "environment_contract": "inputs/environment_contract.json", "native_success": "inputs/native_success.json",
              "reward_config": "inputs/reward_config.json", "inherit_memory": False, "inherit_checkpoint": False,
              "provenance": {"reward_config": {"path": rel(reward), "sha256": sha(reward)}}})
        print({"taskpack": rel(target), "dt": facts["sim"]["dt"], "decimation": facts["sim"]["decimation"],
               "horizon": args.horizon, "assets": {k: v["sha256"][:12] for k, v in asset_pins.items()}}, flush=True)


if __name__ == "__main__":
    main()
