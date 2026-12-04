#!/usr/bin/env python3
"""Evaluate one checkpoint once on every state of a run's declared final-test pool.

    python tools/final_test.py --run runs/<run>/attempts/attempt_0001 --checkpoint <checkpoint>
    python tools/final_test.py --config configs/tasks/<task>/config.json --checkpoint checkpoints/<task>/policy.pt

--config stages a test-only run under runs/ from a frozen configuration, with the same frozen inputs as a
training launch, and tests the checkpoint there.

The run's declared initial states must be unchanged (their hashes are checked
when the pool is loaded). The test runs the deterministic policy for one
episode per test state with the in-training evaluation settings and reports
native success; no curriculum is scheduled. RGB recording is off. All test
states run in one simulation unless --batch-size splits the pool into
contiguous batches; each batch is simulated in its own process and the merged
result must cover every test state exactly once. Its result never feeds back
into training, feedback or candidate selection.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT
os.environ.setdefault('CADRE_ROOT', str(PROJECT))
os.environ.setdefault('OMNI_KIT_ACCEPT_EULA', 'YES')
sys.path.insert(0, str(ROOT/'runtime/source'))
sys.path.insert(1, str(PROJECT/'third_party/robotlearninglab/source/isaaclab_playground'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def wilson(successes, n, z=1.959964):
    if not n:
        return None
    p = successes/n
    centre = (p + z*z/(2*n))/(1 + z*z/n)
    half = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))/(1 + z*z/n)
    return [max(0., centre-half), min(1., centre+half)]


def validate_pools(test):
    """The pool format of the run's backend; hashes are checked as the pool loads."""
    if test.get('isaaclab'):
        # Official Isaac Lab tasks declare reset-event training starts and their own pool format.
        from cadre_isaaclab.initial_states import validate
    else:
        from cadre.framework.backends.isaac import validate_initial_states as validate
    validate(test)


def protocol(test):
    success = ('the official Isaac Lab termination as native success' if test.get('isaaclab')
               else 'LIBERO native success')
    return 'deterministic policy; one full-horizon episode per test state; ' + success + '; no curriculum; no RGB recording'


def evaluate_rows(test, checkpoint, output, update):
    """Evaluate the test configuration in this process's simulation; write and return its episodes."""
    from isaaclab.app import AppLauncher
    (output/'kit_logs').mkdir(parents=True)
    launcher = AppLauncher({'headless': True, 'device': test['device'], 'enable_cameras': test['render']['enabled'],
                            'distributed': False, 'multi_gpu': False, 'fast_shutdown': True,
                            'kit_args': '--/validate/p2p/enabled=false --/validate/iommu/enabled=false '
                                        f"--/log/file={output/'kit_logs/final_test.log'}"})
    try:
        from cadre.framework.train import evaluate
        report = evaluate(test, checkpoint)
        task = report['tasks'][0]
        result = {'task_id': task['task_id'], 'rows': test.get('evaluation_rows'), 'episodes': task['episodes'],
                  'report': str(output/'evaluations'/f'update_{update:06d}'/'report.json')}
        (output/'episodes.json').write_text(json.dumps(result)+'\n')
        return result
    except BaseException:
        import traceback
        traceback.print_exc(); sys.stderr.flush()
        (output/'failed.json').write_text(json.dumps({'traceback': traceback.format_exc()}, indent=2))
        # Kit's fast shutdown exits with code 0; keep a failed test nonzero.
        os._exit(1)
    finally:
        launcher.app.close()


def stage(configuration, name, device):
    """Freeze a test-only run from a configuration: the inputs a training launch copies, no training state."""
    from datetime import datetime, timezone
    sys.path.insert(0, str(ROOT/'tools'))
    from experiment_store import prepare
    from launch_training import freeze
    from cadre.framework.config import load
    from cadre.training.records import write_json
    configuration = configuration.resolve()
    name = name or (configuration.parent.name + '_test_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
    if Path(name).name != name or name in ('.', '..'):
        raise ValueError('experiment-id must be one new directory name')
    run = freeze(prepare(configuration, ROOT/'runs'/name), None)
    cfg = load(run/'config.json')
    if device:
        cfg['device'] = device
    write_json(run/'resolved_config.json', cfg)
    return run


def batches(count, size):
    size = count if size is None else size
    if type(size) is not int or size < 1:
        raise ValueError('--batch-size must be a positive integer')
    return [[start, min(start+size, count)] for start in range(0, count, size)]


def main():
    import torch
    from cadre.framework.config import read
    parser = argparse.ArgumentParser(__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--run', type=Path, help='run directory holding resolved_config.json')
    source.add_argument('--config', type=Path, help='frozen configuration; stages a test-only run under runs/')
    parser.add_argument('--experiment-id', help='with --config: name of the staged run (default: <task>_test_<UTC time>)')
    parser.add_argument('--device', help='with --config: CUDA device of the test (default: the configuration\'s)')
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--pool', choices=['test', 'validation'], default='test',
                        help='test: the final test; validation: a re-evaluation that never touches the test pool')
    parser.add_argument('--batch-size', type=int, default=None,
                        help='test states per simulation (default: all); each batch runs in its own process')
    parser.add_argument('--rows', type=int, nargs=2, default=None, help=argparse.SUPPRESS)
    parser.add_argument('--batch-output', type=Path, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.config is not None:
        args.run = stage(args.config, args.experiment_id, args.device)
    elif args.experiment_id or args.device:
        parser.error('--experiment-id and --device apply only with --config')
    cfg = read(args.run/'resolved_config.json')
    declared = cfg.get('initial_states')
    if not declared or len(cfg['tasks']) != 1:
        raise ValueError('The run declares no final-test pool for its single task')
    entry = declared['pools'][args.pool]
    update = int(torch.load(args.checkpoint, map_location='cpu', weights_only=False)['update'])
    from cadre.framework.train import fixed_evaluation_config
    # Same held-out seed offset as in-training evaluations. Without video the temporal-evidence
    # manifest, which audits RGB replays for feedback, does not apply; trajectories are still recorded.
    # The success archive collects feedback evidence, which a final test never provides.
    test = fixed_evaluation_config(cfg)
    test.update(evaluation_pool=args.pool, eval_episodes=entry['count'], expected_world_size=1)
    test['render'] = {**test['render'], 'enabled': False}
    test['temporal_evidence'] = {**test.get('temporal_evidence', {}), 'enabled': False}
    test['success_archive'] = {**test.get('success_archive', {}), 'enabled': False}
    if args.rows is not None:
        # One batch of a final test, launched by the parent process below.
        if list(args.rows) != [0, entry['count']]:
            test.update(evaluation_rows=list(args.rows))
        test.update(eval_episodes=args.rows[1]-args.rows[0], output=str(args.batch_output))
        validate_pools(test)
        evaluate_rows(test, args.checkpoint, args.batch_output, update)
        return
    output = args.run/'final_test'/f'{args.pool}_update_{update:06d}'
    if output.exists():
        raise FileExistsError('This checkpoint already has a final test: '+str(output))
    plan = batches(entry['count'], args.batch_size)
    if args.pool != 'test' and len(plan) > 1:
        raise ValueError('Only the final test runs in batches')
    # Each batch runs in its own process: Kit's shutdown ends the process that started it.
    results = []
    for start, stop in plan:
        folder = output/'batches'/f'rows_{start:05d}_{stop:05d}'
        folder.parent.mkdir(parents=True, exist_ok=True)
        code = subprocess.run([sys.executable, str(Path(__file__).resolve()), '--run', str(args.run),
                               '--checkpoint', str(args.checkpoint), '--pool', args.pool,
                               '--rows', str(start), str(stop), '--batch-output', str(folder)]).returncode
        if code or not (folder/'episodes.json').is_file():
            raise RuntimeError(f'Final-test batch [{start}, {stop}) failed; see {folder}')
        results.append(json.loads((folder/'episodes.json').read_text()))
    episodes = [e for r in results for e in r['episodes']]
    if len(episodes) != entry['count'] or len({e['init_index'] for e in episodes}) != entry['count']:
        raise ValueError('The final test did not cover every test state exactly once')
    successes = sum(e['native_success'] for e in episodes)
    receipt = {'schema': 'cadre.final_test.v1', 'task_id': results[0]['task_id'], 'update': update,
        'backend': test.get('simulation_backend', 'isaac_physx'),
        'checkpoint': {'path': str(args.checkpoint), 'sha256': sha(args.checkpoint)},
        'pool': {'name': args.pool, **entry}, 'configuration_sha256': sha(args.run/'resolved_config.json'),
        'protocol': protocol(test), 'batches': plan,
        'episodes': len(episodes), 'unique_states': len({e['init_index'] for e in episodes}),
        'successes': successes, 'success_rate': successes/len(episodes),
        'wilson_95': wilson(successes, len(episodes)), 'per_state': episodes,
        'reports': [r['report'] for r in results]}
    (output/'final_test.json').write_text(json.dumps(receipt, indent=2)+'\n')
    print(json.dumps({k: receipt[k] for k in ('task_id', 'update', 'episodes', 'unique_states', 'successes',
                                               'success_rate', 'wilson_95')}), flush=True)


if __name__ == '__main__':
    main()
