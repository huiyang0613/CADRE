#!/usr/bin/env python3
"""Check a task (and its simulator adapter) against the CADRE environment contract.

    # static checks of a taskpack (no simulator, no GPU)
    python tools/check_environment.py --taskpack taskpacks/<name> [--initialization initializations/<name>/<id>]

    # open a few worlds through the backend and check what they produce (GPU)
    python tools/check_environment.py --config configs/tasks/<name>/config.json --runtime [--envs 4 --steps 20]

The contract is cadre/envs/interface.py. The report is printed as
JSON; the exit status is non-zero when any check fails.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('CADRE_ROOT', str(ROOT))
os.environ.setdefault('OMNI_KIT_ACCEPT_EULA', 'YES')
sys.path.insert(0, str(ROOT/'runtime/source'))
sys.path.insert(1, str(ROOT/'third_party/robotlearninglab/source/isaaclab_playground'))
sys.path.insert(0, str(ROOT/'tools'))

KINDS = {'cadre.taskpack.v1': 'libero', 'cadre.isaaclab_taskpack.v1': 'isaaclab'}
STATE_SCHEMAS = {'libero': 'cadre.isaac_settled_states.v1'}
POOL_SIZES = {'validation': 50, 'test': 4096}


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_taskpack(pack, initialization=None):
    problems, notes = [], {}
    inputs = pack/'inputs'

    def need(path):
        if not path.is_file():
            problems.append(f'missing {path.relative_to(pack)}')
            return False
        return True

    if not need(inputs/'task_bundle.json'):
        return problems, notes
    bundle = read(inputs/'task_bundle.json')
    kind = KINDS.get(bundle.get('schema'))
    if kind is None:
        return [f"unknown taskpack schema {bundle.get('schema')!r}; expected one of {sorted(KINDS)}"], notes
    task = bundle['task_id']
    notes.update(task=task, kind=kind)
    for name in ('task_settings.json', 'native_success.json', 'reward_config.json'):
        need(inputs/name)
    if kind != 'libero':
        need(inputs/'environment_contract.json')
    if (inputs/'task_settings.json').is_file():
        settings = read(inputs/'task_settings.json')
        for key in ('environments', 'updates', *(('horizon', 'train_fraction', 'physics') if kind == 'libero' else ())):
            if key not in settings:
                problems.append(f'task_settings.json has no {key}')

    if (inputs/'native_success.json').is_file():
        contract = read(inputs/'native_success.json')
        for filename, expected in contract.get('source_sha256', {}).items():
            source = ROOT/filename
            if not source.is_file() or sha(source) != expected:
                problems.append(f'native_success.json pin missing or changed: {filename}')
        notes['pinned_sources'] = len(contract.get('source_sha256', {}))
    registry = pack/('source/cadre_libero/configs/descriptors' if kind == 'libero' else 'source/descriptors')
    if need(registry/'index.json'):
        index = read(registry/'index.json')
        if task not in index:
            problems.append(f'the scene registry index does not list {task}')
        elif need(registry/index[task]):
            descriptor = read(registry/index[task])
            entities = descriptor.get('entities', {})
            if not entities:
                problems.append('the scene registry declares no entities')
            for name, entity in entities.items():
                if kind != 'libero' and 'local_collision_bounds' not in entity:
                    problems.append(f'registry entity {name} has no local_collision_bounds')
            notes['entities'] = sorted(entities)
            notes['sites'] = sorted(s for e in entities.values() for s in e.get('sites', {}))
            notes['joints'] = sorted(j for e in entities.values() for j in e.get('joints', {}))
    states = inputs/'initial_states'
    for name in ('validation', 'test', 'reset_bank', *(('official',) if kind == 'libero' else ())):
        if not need(states/f'{name}.json'):
            continue
        value = read(states/f'{name}.json')
        if value.get('task_id') != task:
            problems.append(f'initial_states/{name}.json belongs to {value.get("task_id")}')
        if kind in STATE_SCHEMAS and value.get('schema') != STATE_SCHEMAS[kind]:
            problems.append(f'initial_states/{name}.json has schema {value.get("schema")}, expected {STATE_SCHEMAS[kind]}')
        rows = len(value.get('rows', []))
        notes[f'{name}_rows'] = rows
        if name in POOL_SIZES and rows != POOL_SIZES[name]:
            problems.append(f'initial_states/{name}.json has {rows} states; CADRE uses {POOL_SIZES[name]}')
        if name == 'reset_bank':
            levels = value.get('levels') or [{'id': k} for k in value.get('generator', {}).get('levels_remaining_steps', {})]
            if len(levels) != 3:
                problems.append(f'the reset bank declares {len(levels)} levels; CADRE uses near, middle and far plus original starts')
            if not rows:
                problems.append('the reset bank has no states')
    if initialization is not None:
        missing = [n for n in ('r0_descriptors.json', 'courses.json') if not (initialization/n).is_file()]
        problems += [f'the initialization has no {n}' for n in missing]
        if not missing:
            if list(read(initialization/'r0_descriptors.json')) != [task]:
                problems.append('the initialization R0 is not a reward for this task')
            notes['courses'] = [c['id'] for c in read(initialization/'courses.json')]
        receipt = read(initialization/'receipt.json') if (initialization/'receipt.json').is_file() else None
        if receipt is not None and not missing:
            if receipt.get('status') != 'awaiting_reward_review' or receipt.get('task_id') != task:
                problems.append('the initialization was not admitted for this task')
            for name, key in (('r0_descriptors.json', 'r0_sha256'), ('courses.json', 'courses_sha256')):
                if sha(initialization/name) != receipt.get(key):
                    problems.append(f'initialization {name} differs from its receipt')
            if (states/'reset_bank.json').is_file() and receipt.get('reset_bank_sha256') != sha(states/'reset_bank.json'):
                problems.append('the initialization was checked on another reset bank')
    return problems, notes


def check_runtime(config, envs, steps, device):
    import torch
    from cadre.envs.interface import validate_state
    from cadre.framework.config import load, path
    from cadre.framework.backends import get_backend
    cfg = load(config)
    cfg.update(envs_per_task=envs, eval_episodes=min(envs, cfg['eval_episodes']), device=device or cfg['device'])
    cfg['render'] = {**cfg['render'], 'enabled': False}
    launcher = None
    if cfg.get('simulation_backend', 'isaac_physx') == 'isaac_physx':
        from isaaclab.app import AppLauncher
        launcher = AppLauncher({'headless': True, 'device': cfg['device'], 'enable_cameras': False,
                                'distributed': False, 'multi_gpu': False, 'fast_shutdown': True})
    problems, notes = [], {}
    runtime = None
    try:
        backend = get_backend(cfg)
        # Open the scene with the frozen R0, as training does; its curriculum names R0 diagnostics.
        descriptors = read(path(cfg['initial_descriptors'])) if cfg.get('initial_descriptors') else None
        if descriptors is not None:
            descriptors = {task: descriptors[task] for task in cfg['tasks']}
        runtime, spec = backend.initialize(cfg, descriptors)
        group = runtime.groups[0]
        group.reset()

        def inspect(label):
            state = group.bridge.snapshot()
            problems.extend(f'{label}: {p}' for p in validate_state(state, group.num_envs, group.bridge.descriptor))
            observation = group.bridge.observations(spec, state)
            if tuple(observation.shape) != (group.num_envs, spec.dimension) or not bool(torch.isfinite(observation).all()):
                problems.append(f'{label}: observation {tuple(observation.shape)} is not a finite [N, {spec.dimension}] tensor')
            success = group.native_success(state) if hasattr(group, 'native_goals') else group.native_success()
            if success.dtype != torch.bool or tuple(success.shape) != (group.num_envs,):
                problems.append(f'{label}: native success is {success.dtype} {tuple(success.shape)}, expected bool [N]')
            return state

        inspect('after reset')
        for _ in range(steps):
            actions = torch.rand(group.num_envs, 7, device=group.device) * 2 - 1
            runtime.advance(actions)
        inspect(f'after {steps} random steps')
        notes.update(backend=cfg.get('simulation_backend', 'isaac_physx'), task=group.task.get('task_id'),
                     worlds=group.num_envs, observation_dimension=spec.dimension, step_dt=group.step_dt,
                     optional_methods=[m for m in ('initial_id', 'failure_mask', 'physical_snapshot') if hasattr(group, m)])
    except Exception as error:
        import traceback
        problems.append(f'{type(error).__name__}: {error}')
        notes['traceback'] = traceback.format_exc()[-4000:]
    finally:
        if runtime is not None:
            runtime.close()
    return problems, notes, launcher


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--taskpack', type=Path)
    parser.add_argument('--initialization', type=Path)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--runtime', action='store_true', help='open worlds through the backend (needs the GPU)')
    parser.add_argument('--envs', type=int, default=4)
    parser.add_argument('--steps', type=int, default=20)
    parser.add_argument('--device', help='override the configuration device, e.g. cuda:1')
    args = parser.parse_args()
    if not args.taskpack and not (args.config and args.runtime):
        parser.error('give --taskpack, or --config with --runtime')
    report, launcher = {'passed': True}, None
    if args.taskpack:
        problems, notes = check_taskpack(args.taskpack.resolve(), args.initialization.resolve() if args.initialization else None)
        report['taskpack'] = {'problems': problems, **notes}
        report['passed'] &= not problems
    if args.config and args.runtime:
        problems, notes, launcher = check_runtime(args.config.resolve(), args.envs, args.steps, args.device)
        report['runtime'] = {'problems': problems, **notes}
        report['passed'] &= not problems
    print(json.dumps(report, indent=2), flush=True)
    if launcher is not None:
        sys.stdout.flush()
        # Kit's fast shutdown exits with status 0; keep the verdict.
        os._exit(0 if report['passed'] else 1)
    sys.exit(0 if report['passed'] else 1)


if __name__ == '__main__':
    main()
