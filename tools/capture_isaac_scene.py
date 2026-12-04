#!/usr/bin/env python3
"""Capture the measured Isaac scene that the shared initialization Agent reads.

Writes, into --output:
- input.json: instruction and measured facts (entity registry with USD collision
  bounds and joint limits, the initial state, articulated parts and their
  collision pieces, robot interface) at the first official training state;
- registry_descriptor.json: the scene registry after USD regrounding; R0 is
  assembled on it, so its Isaac geometry provenance matches the runtime bridge;
- <camera>_initial_scene.png: labelled renders of the same state;
- states.pt: execution-check states (official training and held-out starts,
  near/middle/far bank starts and, with --decomposition, the instructed goal: the joint
  targets of the final stages and of the stages they depend on, contained objects at their
  region's centre, supported objects on their support's top face, settled to rest);
- capture.json: hashes of every written and consumed file.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from isaac_scene import PROJECT, isaac_app, open_scene, rel, scene_config

GRIPPER = 'gripper'
# Instructed-goal settle: a placed subject must come to rest (m/s) within this many control steps.
GOAL_REST_SPEED = 0.01
GOAL_SETTLE_MAX_STEPS = 100
# A supported subject starts this far above its support's top face, then settles onto it.
SUPPORT_DROP_M = 0.005


def goal_constraints(decomposition):
    """Final constraints plus the joint targets of the stages they depend on, joints first."""
    stages = {s['id']: s for s in decomposition['stages']}
    needed, todo = set(), [s['id'] for s in decomposition['stages'] if s.get('persistent_final_goal')]
    while todo:
        stage = todo.pop()
        if stage not in needed:
            needed.add(stage)
            todo += stages[stage].get('depends_on', [])
    joints = [stages[s]['constraint'] for s in stages if s in needed and stages[s]['constraint']['operator'] == 'joint_target']
    final = [c for c in decomposition['final_constraints'] if c['operator'] != 'joint_target']
    seen, out = set(), []
    for c in joints + [c for c in decomposition['final_constraints'] if c['operator'] == 'joint_target'] + final:
        key = json.dumps(c, sort_keys=True)
        if key not in seen:
            seen.add(key); out.append(c)
    return out


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def world(state, index):
    """One world of a batched snapshot, as CPU tensors with a leading dimension of 1."""
    import torch
    if torch.is_tensor(state):
        return state[index:index+1].detach().cpu().clone()
    if isinstance(state, dict):
        return {key: world(value, index) for key, value in state.items()}
    return state


def articulated_parts(bridge, registry, state):
    """Collision pieces of every moving body, in its body frame (USD bounds)."""
    import numpy as np
    rounded = lambda values: [round(float(v), 5) for v in values]
    parts = {}
    for entity in registry['entities'].values():
        for joint, info in entity.get('joints', {}).items():
            body = info['body_name']
            pose = state['bodies'][body]
            position, rotation = pose['position'][0].numpy(), pose['rotation'][0].numpy()
            geoms = []
            for piece in bridge.pieces[body]:
                lower, upper = np.asarray(piece['lower']), np.asarray(piece['upper'])
                center = (lower + upper) / 2
                geoms.append({'name': piece['path'].split('/envs/env_0/')[-1], 'type': 'collision_bounds',
                              'collision': True, 'half_size': rounded((upper - lower) / 2),
                              'body_local_position': rounded(center), 'body_local_quaternion_wxyz': [1., 0., 0., 0.],
                              'initial_world_center': rounded(position + rotation @ center)})
            parts[body] = {'joint': joint, 'initial_world_position': rounded(position),
                           'initial_world_rotation': [rounded(r) for r in rotation], 'geoms': geoms}
    return parts


def scene_facts(task_id, instruction, registry, state, parts, images, receipt):
    from cadre_libero.bridge import portable_state
    portable = portable_state(state, 0)
    strip = lambda value: {k: v for k, v in value.items() if k != 'corners'}
    initial = {'bodies': {k: strip(v) for k, v in portable['bodies'].items()},
               'sites': {k: strip(v) for k, v in portable['sites'].items()},
               'joints': portable['joints'], 'gripper': portable['gripper'],
               'support_contacts': portable['support_contacts'], 'finger_contacts': portable['finger_contacts']}
    return {'schema': 'cadre.isaac_initial_scene_input.v1', 'task_id': task_id, 'instruction': instruction,
        'backend': 'LIBERO task in Isaac Lab (GPU PhysX) with USD assets; the world frame is shared with LIBERO',
        'coordinate_convention': {'positions': 'environment-local metres', 'rotations': '3x3 body-to-world matrices', 'world_up': '+Z'},
        'body_keys': {'valid': sorted(portable['bodies']),
                      'rule': 'state.bodies keys and every interaction_regions[].body are names from initial_state.bodies; '
                              'scene_entities.<id>.body_name is the native LIBERO name and is not a state key'},
        'scene_entities': registry['entities'], 'identity_bindings': registry['bindings'],
        'initial_state': initial, 'articulated_parts': parts,
        'robot': {'kind': 'single Panda arm with parallel gripper', 'gripper_reference': GRIPPER,
                  'grip_point': 'state.gripper.position: the end-effector frame between the fingertips',
                  'aperture': 'state.gripper.aperture_fraction: 1 fully open, 0 closed', 'joint_state': 'state.robot.arm_joint_position / arm_joint_velocity [7] (rad, rad/s) and finger_joint_position / finger_joint_velocity [2]',
                  'finger_bodies': 'state.gripper.left_finger_body_position and right_finger_body_position'},
        'supported_operators': ['grasp_lift', 'in_region', 'on_support', 'directional_region', 'joint_target'],
        'operator_field_contracts': {
            'grasp_lift': {'subject': 'object entity ID', 'reference': GRIPPER},
            'in_region': {'subject': 'contained entity ID', 'reference': 'container entity ID', 'site': 'named region site owned by reference'},
            'on_support': {'subject': 'supported entity ID', 'reference': 'support entity ID', 'site': 'named surface site owned by reference'},
            'joint_target': {'subject': 'joint-owning entity ID', 'reference': 'same entity ID, never the joint name',
                             'joint': 'recorded joint name', 'joint_range': 'recorded joint range',
                             'interaction_body': 'recorded moving body name',
                             'coordinate_frame': 'joint_local', 'target_value': 'recorded semantic endpoint if instructed; no invented tolerance'}},
        'image_semantics': 'renders of the Isaac scene at the first official training state, after two zero-action control steps',
        'images': images,
        'omitted': ['body and site corner lists (use local_collision_bounds)', 'raw contact list'],
        'prohibited_inputs_used': False, 'compiled_decomposition_provided': False,
        'old_reward_implementation_provided': False, 'historical_memory_provided': False,
        'source_refs': {'isaac_geometry_sha256': registry['provenance']['isaac_conversion']['geometry_sha256'],
                        'scene_registry_sha256': hashlib.sha256(json.dumps(registry['entities'], sort_keys=True).encode()).hexdigest(),
                        'initial_state': receipt}}


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--taskpack', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--decomposition', type=Path, help='adds the instructed goal state of its final constraints')
    parser.add_argument('--size', type=int, default=384, help='the render size of the Isaac method profile')
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from generate_initialization import CAMERAS, CHECK_LEVELS, image_name, label
    taskpack, output = args.taskpack.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    cfg = scene_config(taskpack, output/'kit', 8, render=True)
    cfg['render'].update(width=args.size, height=args.size)
    decomposition = json.loads(args.decomposition.read_text()) if args.decomposition else None
    with isaac_app(cfg, cameras=True):
        import torch
        from cadre.framework.backends.isaac import training_rows
        from cadre_libero.initial_states import StateWriter, load
        import imageio.v2 as imageio
        runtime = open_scene(cfg)
        group = runtime.groups[0]
        bridge = group.bridge
        registry = bridge.descriptor
        task = group.task
        states_dir = taskpack/'inputs/initial_states'
        official, bank = load(states_dir/'official.json'), load(states_dir/'reset_bank.json')
        cut = training_rows({'official': {'train_fraction': bank['partition']['train_init_fraction']}}, len(official['rows']))
        rows = {'official_initial_train': (official, 0), 'official_initial_heldout': (official, cut)}
        for level in CHECK_LEVELS:
            rows['reset_' + level] = (bank, next(i for i, r in enumerate(bank['rows']) if r['level'] == level and r['split'] == 'train'))
        if decomposition:
            if decomposition['task_id'] != task['task_id']:
                raise ValueError('The decomposition belongs to another task')
            rows['instructed_goal'] = (official, 0)
        labels = list(rows)
        ids = torch.arange(group.num_envs, device=group.device)
        group.scene.reset(ids)
        group.event_manager.apply('reset', env_ids=ids, global_env_step_count=group.common_step_counter)
        group.action_manager.reset(ids)
        writers = {id(official): StateWriter(group, official), id(bank): StateWriter(group, bank)}
        for index, label_name in enumerate(labels):
            value, row = rows[label_name]
            writers[id(value)].write(ids[index:index+1], torch.tensor([row], device=group.device))
        def refresh():
            group.scene.write_data_to_sim()
            group.sim.physics_sim_view.update_articulations_kinematic()
            group.scene.update(0.)
            bridge.invalidate()
        goals = {}
        goal_settle = None
        if decomposition:
            # The instructed goal: the joints of the final stages and of their prerequisite stages at
            # their targets (a drawer opens before the bowl goes in), then every contained object at
            # its region's centre and every supported object on its support's top face.
            index = labels.index('instructed_goal')
            world_id = ids[index:index+1]
            refresh()
            current = bridge.snapshot()
            placed_any = False
            for constraint in goal_constraints(decomposition):
                if constraint['operator'] != 'joint_target' and not placed_any:
                    # Regions owned by moving links follow the joints set above.
                    refresh()
                    current = bridge.snapshot()
                    placed_any = True
                if constraint['operator'] == 'joint_target':
                    asset, joint = bridge.joints[constraint['joint']]
                    q = asset.data.joint_pos[index:index+1].clone()
                    q[:, joint] = constraint['target_value']
                    asset.write_joint_state_to_sim(q, torch.zeros_like(q), env_ids=world_id)
                    goals[constraint['joint']] = constraint['target_value']
                elif constraint['operator'] == 'in_region' and constraint.get('site') in current['sites']:
                    asset = group.scene[constraint['subject']]
                    pose = asset.data.root_pose_w[index:index+1].clone()
                    # The subject's collision centre, not its root (a mug's root is its base), goes to the
                    # region centre, so a tall object does not start inside the container's ceiling.
                    bounds = registry['entities'][constraint['subject']]['local_collision_bounds']
                    local = (torch.tensor(bounds['lower'], device=group.device) + torch.tensor(bounds['upper'], device=group.device)) / 2
                    offset = current['bodies'][constraint['subject']]['rotation'][index].reshape(3, 3) @ local
                    pose[:, :3] = (current['sites'][constraint['site']]['position'][index] - offset
                                   + group.scene.env_origins[index])
                    asset.write_root_pose_to_sim(pose, env_ids=world_id)
                    asset.write_root_velocity_to_sim(torch.zeros((1, 6), device=group.device), env_ids=world_id)
                    goals[constraint['subject']] = {'site': constraint['site'], 'position': (pose[0, :3] - group.scene.env_origins[index]).tolist()}
                elif constraint['operator'] == 'on_support' and constraint.get('reference') in current['bodies']:
                    asset = group.scene[constraint['subject']]
                    support = current['bodies'][constraint['reference']]
                    site = current['sites'].get(constraint.get('site'))
                    center = (site['position'][index] if site is not None else support['position'][index]).clone()
                    lower = registry['entities'][constraint['subject']]['local_collision_bounds']['lower'][2]
                    center[2] = support['corners'][index][:, 2].max() - lower + SUPPORT_DROP_M
                    pose = asset.data.root_pose_w[index:index+1].clone()
                    pose[:, :3] = center + group.scene.env_origins[index]
                    asset.write_root_pose_to_sim(pose, env_ids=world_id)
                    asset.write_root_velocity_to_sim(torch.zeros((1, 6), device=group.device), env_ids=world_id)
                    goals[constraint['subject']] = {'support': constraint['reference'], 'site': constraint.get('site'),
                                                    'position': (pose[0, :3] - group.scene.env_origins[index]).tolist()}
                else:
                    raise ValueError(f"No instructed goal state for final {constraint['operator']} constraints")
        refresh()
        bridge.invalidate()
        snapshot = bridge.snapshot()
        states = {name: world(snapshot, index) for index, name in enumerate(labels)}
        if any(isinstance(goal, dict) for goal in goals.values()):
            # A placed object rests in its container with real contacts: settle for at least the
            # reset settle time, then until every placed subject is at rest (success contracts
            # can require a resting subject), within a fixed limit.
            zero = torch.zeros((group.num_envs, 7), device=group.device)
            goal_index, placed = labels.index('instructed_goal'), [n for n, g in goals.items() if isinstance(g, dict)]
            for step in range(1, GOAL_SETTLE_MAX_STEPS + 1):
                runtime.advance(zero)
                bridge.invalidate()
                snapshot = bridge.snapshot()
                speed = max(float(snapshot['bodies'][n]['velocity'][goal_index].norm()) for n in placed)
                if step >= 10 and speed <= GOAL_REST_SPEED:
                    break
            goal_settle = {'control_steps': step, 'max_subject_speed': speed, 'rest_speed': GOAL_REST_SPEED,
                           'at_rest': speed <= GOAL_REST_SPEED}
            if not goal_settle['at_rest']:
                # An instructed goal that does not settle is not a success state; stop before any R0 call.
                raise ValueError(f'The instructed goal did not come to rest within {GOAL_SETTLE_MAX_STEPS} control steps: '
                                 f'max subject speed {speed:.3f} m/s')
            states['instructed_goal'] = world(snapshot, goal_index)
        torch.save(states, output/'states.pt')
        parts = articulated_parts(bridge, registry, states['official_initial_train'])
        source = {'official': official['rows'][0]['id'], 'official_sha256': sha(states_dir/'official.json')}
        images = {camera: image_name(camera) for camera in CAMERAS}
        facts = scene_facts(task['task_id'], task['instruction'], registry, states['official_initial_train'], parts, images, source)
        (output/'input.json').write_text(json.dumps(facts, indent=2) + '\n')
        (output/'registry_descriptor.json').write_text(json.dumps(registry, indent=2) + '\n')
        zero = torch.zeros((group.num_envs, 7), device=group.device)
        for _ in range(2):
            runtime.advance(zero)
        for camera in CAMERAS:
            sensor = group.scene.sensors[camera]
            sensor.update(group.step_dt, force_recompute=True)
            raw = sensor.data.output['rgb'][0, ..., :3].cpu().numpy()
            imageio.imwrite(output/('raw_' + image_name(camera)), raw)
            label(raw, output/image_name(camera), f'{camera} / {task["task_id"]}', facts)
        files = ['input.json', 'registry_descriptor.json', 'states.pt'] + [image_name(c) for c in CAMERAS]
        receipt = {'schema': 'cadre.isaac_scene_capture.v1', 'task_id': task['task_id'], 'taskpack': rel(taskpack),
                   'tool': rel(__file__), 'states': {name: rows[name][0]['rows'][rows[name][1]]['id'] for name in labels},
                   'instructed_goal': goals or None, 'instructed_goal_settle': goal_settle,
                   'decomposition_sha256': sha(args.decomposition) if args.decomposition else None,
                   'official_states_sha256': sha(states_dir/'official.json'), 'reset_bank_sha256': sha(states_dir/'reset_bank.json'),
                   'isaac_conversion': registry['provenance']['isaac_conversion'],
                   'files': {name: sha(output/name) for name in files}}
        (output/'capture.json').write_text(json.dumps(receipt, indent=2) + '\n')
        runtime.close()


if __name__ == '__main__':
    main()
