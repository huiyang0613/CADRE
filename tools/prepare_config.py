#!/usr/bin/env python3
"""Freeze a CADRE training configuration.

method profile (configs/method/cadre_v1.json)  +  taskpack  +  admitted initialization  +  placement
    -> configs/tasks/<name>/config.json (+ provenance.json, frozen initial/reference descriptors)

Every method setting comes from the method profile and is not exposed here. The taskpack supplies the
task: its environment, native success, validation/test pools, reset bank and inputs/task_settings.json
(horizon, environments, update budget, simulator capacities and the task's own controller options).
The initialization supplies R0 and the declared curriculum. The command line only places the run:
the main GPU, the two trial GPUs (L3 and L4 reward candidates; the two seed retries use the same cards),
the seed and the feedback provider.

Taskpack kinds (inputs/task_bundle.json schema):
    cadre.taskpack.v1            LIBERO task on Isaac Lab (GPU PhysX)
    cadre.isaaclab_taskpack.v1   official Isaac Lab task

The feedback CLI is stored by name (default: `claude`, or `codex` for --provider codex_cli) and resolved on
PATH when a run starts; pass --cli to name another executable.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT  # the CADRE repository is the project root
os.environ.setdefault('CADRE_ROOT', str(PROJECT))
sys.path.insert(0, str(ROOT/'runtime/source'))
METHOD = ROOT/'configs/method/cadre_v1.json'
KINDS = {'cadre.taskpack.v1': 'libero', 'cadre.isaaclab_taskpack.v1': 'isaaclab'}


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rel(path):
    return str(Path(path).resolve().relative_to(PROJECT))


def card(value):
    if not value.isdigit():
        raise argparse.ArgumentTypeError('a GPU index')
    return value


def main():
    from cadre.envs.observation import ObservationSpec, decomposition_observation
    from cadre.framework import agent_transport as transport
    from cadre.framework.config import digest, load
    from cadre.framework.curriculum_spec import DATA_ADAPTER
    from cadre.framework import method_profile
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--taskpack', type=Path, required=True)
    parser.add_argument('--initialization', type=Path, required=True, help='admitted reward_curriculum output')
    parser.add_argument('--name', required=True, help='configuration name; the run is runs/<name>')
    parser.add_argument('--main-card', type=card, required=True, help='GPU of the main learner')
    parser.add_argument('--trial-cards', type=card, nargs=2, required=True, metavar=('A', 'B'),
                        help='GPUs of the two concurrent trials (L3/L4 candidates, or the two seed retries)')
    parser.add_argument('--environments', type=int, help="environments per learner (default: the task's setting)")
    parser.add_argument('--updates', type=int, help="main-learner update budget (default: the task's setting)")
    parser.add_argument('--seed', type=int)
    parser.add_argument('--ablation', choices=method_profile.ABLATIONS,
                        help='disable one component for a controlled comparison (absent: the full method)')
    parser.add_argument('--provider', choices=transport.PROVIDERS, default='claude_cli')
    parser.add_argument('--cli', help='claude or codex executable name or path (default: by provider, found on PATH)')
    parser.add_argument('--model')
    parser.add_argument('--effort')
    parser.add_argument('--success-contract', type=Path,
                        help="LIBERO success contract (default: the taskpack's inputs/native_success.json)")
    args = parser.parse_args()
    if args.trial_cards[0] == args.trial_cards[1]:
        parser.error('the two trial GPUs must differ')

    taskpack = args.taskpack.resolve()
    inputs = taskpack/'inputs'
    bundle = read(inputs/'task_bundle.json')
    kind = KINDS[bundle['schema']]
    task = bundle['task_id']
    settings = read(inputs/'task_settings.json')
    descriptors = read(args.initialization/'r0_descriptors.json')
    courses = read(args.initialization/'courses.json')
    if list(descriptors) != [task]:
        raise ValueError(f'The initialization R0 is not a reward for {task}')
    states = inputs/'initial_states'
    # A freshly generated initialization carries its generation receipt; it must still match R0 and the curriculum.
    if (args.initialization/'receipt.json').is_file():
        receipt = read(args.initialization/'receipt.json')
        if receipt['status'] != 'awaiting_reward_review' or receipt['task_id'] != task:
            raise ValueError('The initialization was not admitted for this task')
        if (sha(args.initialization/'r0_descriptors.json') != receipt['r0_sha256']
                or sha(args.initialization/'courses.json') != receipt['courses_sha256']):
            raise ValueError('The admitted initialization changed')
        if receipt['reset_bank_sha256'] != sha(states/'reset_bank.json'):
            raise ValueError('The initialization was checked on another reset bank')
    folder = ROOT/'configs/tasks'/args.name
    if folder.exists():
        raise FileExistsError('Frozen configurations are immutable; choose a new name: ' + str(folder))

    if kind == 'libero':
        from cadre_libero.reset_curriculum import STATE_BANK
        schema, state_digest, names = 'cadre.isaac_settled_states.v1', digest, ('official', 'validation', 'test', 'reset_bank')
    else:
        from cadre_isaaclab import initial_states as module
        from cadre_isaaclab.reset_curriculum import STATE_BANK
        schema, state_digest, names = module.SCHEMA, module.digest, ('validation', 'test', 'reset_bank')
    loaded = {name: read(states/f'{name}.json') for name in names}
    if any(v['task_id'] != task or v['schema'] != schema for v in loaded.values()):
        raise ValueError(f'Initial states must be {schema} states of {task}')

    cfg = read(METHOD)
    cfg.pop('_comment', None)
    cfg['schema_version'] = 'cadre.experiment.v3'
    if args.ablation:
        cfg['ablation'] = args.ablation
    init = folder/'initialization'
    write(init/'initial_descriptors.json', descriptors)
    write(init/'reference_descriptors.json', descriptors)
    # LIBERO scenes read their USD assets from the RobotLearningLab dataset (CADRE_DATA_ROOT, default data/).
    data_root = os.environ.get('CADRE_DATA_ROOT', 'data') + '/RobotLearningLab_Dataset'
    cfg.update(tasks=[task], output=rel(ROOT/'runs')+'/'+args.name, dataset_root=data_root,
               initial_descriptors=rel(init/'initial_descriptors.json'), reward_config=rel(inputs/'reward_config.json'),
               supplemental_task_configs=[rel(taskpack/p) for p in settings.get('supplemental_task_configs', [])],
               device=f'cuda:{args.main_card}', expected_world_size=1,
               envs_per_task=args.environments or settings['environments'],
               updates=args.updates or settings['updates'], seed=cfg['seed'] if args.seed is None else args.seed)
    pools = {name: {'path': rel(states/f'{name}.json'), 'sha256': state_digest(loaded[name]), 'count': len(loaded[name]['rows'])}
             for name in ('validation', 'test')}
    cfg['initial_states'] = {**cfg['initial_states'], 'pools': pools}
    cfg['eval_episodes'] = pools['validation']['count']
    reset_levels = [*loaded['reset_bank'].get('levels', []), {'id': 'original', 'distance_m': None}]

    if kind == 'libero':
        cfg.update(simulation_backend='isaac_physx', controller='osc_relative', horizon=settings['horizon'],
                   task_config_root=rel(inputs/'task_configs'), descriptor_root=rel(taskpack/'source/cadre_libero/configs/descriptors'))
        success_contract = (args.success_contract or inputs/'native_success.json').resolve()
        from cadre_libero.native import contract as native_contract
        native_contract({'success': {'contract': str(success_contract)}, 'tasks': [task]})
        cfg['success'] = {'mode': 'mujoco_libero_v1', 'contract': rel(success_contract)}
        cfg['initial_states']['official'] = {'path': rel(states/'official.json'), 'sha256': digest(loaded['official']),
                                             'train_fraction': settings['train_fraction']}
        comparison = ('isaac_libero_declared_task_v1', 'LIBERO task in Isaac Lab (GPU PhysX) with its native LIBERO goal predicate')
    else:
        environment = read(inputs/'environment_contract.json')
        if settings.get('horizon', environment['task_horizon']) != environment['task_horizon']:
            raise ValueError('The task horizon is frozen in its environment contract')
        cfg.update(horizon=environment['task_horizon'], task_config_root=rel(inputs), descriptor_root=rel(taskpack/'source/descriptors'))
        contract = {'environment_contract': rel(inputs/'environment_contract.json'), 'environment_contract_sha256': digest(environment)}
        cfg.update(simulation_backend='isaac_physx', controller='osc_relative')
        cfg['initial_states']['training'] = {'sampler': module.SAMPLER, 'seed_range': list(module.TRAIN_SEEDS)}
        cfg['isaaclab'] = contract
        if args.success_contract:
            raise ValueError('--success-contract applies to LIBERO taskpacks only')
        cfg['success'] = {'mode': 'isaaclab_native_v1', 'contract': rel(inputs/'native_success.json')}
        if 'stack_cubes' in settings:
            cfg['stack_cubes'] = settings['stack_cubes']
        comparison = ('isaaclab_official_task_v1', 'Isaac Lab task (GPU PhysX) with its termination term as native success')
    cfg['physics'] = settings['physics']
    if 'archive_ring_device' in settings:
        cfg['success_archive']['ring_device'] = settings['archive_ring_device']

    cfg['policy']['observation'] = decomposition_observation(descriptors)
    cfg['curriculum'].update(course_adapter=DATA_ADAPTER, courses=courses,
        reference_descriptors=rel(init/'reference_descriptors.json'), reference_descriptor_hash=digest(descriptors))
    cfg['curriculum']['reset'].update(mode=STATE_BANK, bank=rel(states/'reset_bank.json'),
                                      bank_hash=state_digest(loaded['reset_bank']), levels=reset_levels)
    # Device groups are indexed by level - 1. Only the L3/L4 slots train: reward candidates and the two
    # seed retries (reseed_branches.slots takes the first configured levels) both use A and B.
    a, b = args.trial_cards
    cfg['agent_runtime']['multilevel']['parallel']['device_groups'] = [[args.main_card], [args.main_card], [a], [b]]
    feedback = cfg['feedback']
    feedback.update(provider=args.provider, cli_path=args.cli or ('codex' if args.provider == 'codex_cli' else 'claude'))
    if args.provider == 'codex_cli':
        feedback.update(model=args.model or transport.DEFAULT_CODEX_MODEL, effort=args.effort or transport.DEFAULT_CODEX_EFFORT)
    else:
        feedback.update(model=args.model or feedback['model'], effort=args.effort or feedback['effort'])
    feedback['parallel_environments_per_task'] = cfg['envs_per_task']
    observation = ObservationSpec.from_descriptors(list(descriptors.values()), cfg['policy']['observation'])
    cfg['rsl_rl']['retained_components'][0] = (
        f'Single-task {observation.dimension}D decomposition-referenced entity/site/joint input plus robot '
        'proprioception; separate 256/256 tanh actor and critic; Gaussian std1.')
    cfg['comparison'] = {'mode': comparison[0], 'policy_initialization': f"fresh_seed_{cfg['seed']}",
                         'environment': comparison[1] + '; validation and test pools; shared initialization, '
                                        'decomposition observation rule and reset bank'}
    config_path = folder/'config.json'
    write(config_path, cfg)
    load(config_path)
    # The launcher reads <config>.provenance.json: R0 identity, fresh initialization and pinned states.
    write(config_path.with_suffix('.provenance.json'), {'schema': 'cadre.config_provenance.v1', 'config_sha256': sha(config_path),
        'method_profile': {'path': rel(METHOD), 'sha256': sha(METHOD)},
        'taskpack': {'path': rel(taskpack), 'task_settings_sha256': sha(inputs/'task_settings.json')},
        'shared_initialization': {'path': rel(args.initialization), 'r0_sha256': sha(args.initialization/'r0_descriptors.json'),
                                  'courses_sha256': sha(args.initialization/'courses.json')},
        'initial_reward_identity_checks': [{'path': rel(init/'initial_descriptors.json'), 'sha256': sha(init/'initial_descriptors.json')}],
        'initial_reward_canonical_sha256': digest(descriptors),
        'initialization': {'policy': 'fresh', 'update': 0, 'checkpoint': None, 'memory_imported': False},
        'initial_states': {name: {'path': rel(states/f'{name}.json'), 'sha256': sha(states/f'{name}.json'),
                                  'rows': len(v['rows'])} for name, v in loaded.items()},
        'observation_dimension': observation.dimension,
        'placement': {'main': cfg['device'], 'trials': [f'cuda:{a}', f'cuda:{b}'], 'envs_per_task': cfg['envs_per_task'],
                      'updates': cfg['updates'], 'seed': cfg['seed']},
        'ablation': args.ablation,
        'success_contract': {'path': cfg['success']['contract'], 'sha256': sha(ROOT/cfg['success']['contract'])}})
    print(json.dumps({'config': rel(config_path), 'kind': kind, 'observation_dimension': observation.dimension,
                      'courses': [c['id'] for c in courses]}))


if __name__ == '__main__':
    main()
