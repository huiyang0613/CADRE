#!/usr/bin/env python3
"""Validate or launch a fresh CADRE experiment from a configuration frozen by tools/prepare_config.py.

    python tools/train.py --config configs/tasks/<name>/config.json --check-only
    python tools/train.py --config configs/tasks/<name>/config.json [--experiment-id <run>]

Run with the Python environment that has Isaac Lab installed (see README.md, Installation).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT
os.environ['CADRE_ROOT'] = str(PROJECT)
sys.path.insert(0, str(ROOT/'runtime/source'))


def check(configuration):
    # Local validation imports no simulator and makes no model request.
    from cadre.framework.config import load
    from cadre.framework.backends import get_backend
    from cadre.framework.parallel_trials import resolve_devices
    from launch_training import canonical_hash, explicit_path, sha
    cfg = load(configuration)
    provenance = json.loads(configuration.with_suffix('.provenance.json').read_text())
    if provenance['config_sha256'] != sha(configuration):
        raise ValueError('Configuration differs from its provenance')
    if provenance['initialization'] != {**provenance['initialization'], 'policy': 'fresh',
                                        'update': 0, 'checkpoint': None, 'memory_imported': False}:
        raise ValueError('Use explicit recovery tools for checkpoint continuation')
    for row in provenance['initial_reward_identity_checks']:
        source = explicit_path(row['path'])
        if sha(source) != row['sha256'] or canonical_hash(source) != provenance['initial_reward_canonical_sha256']:
            raise ValueError('R0 changed')
    if canonical_hash(explicit_path(cfg['curriculum']['reference_descriptors'])) != provenance['initial_reward_canonical_sha256']:
        raise ValueError('Fixed initial task reference changed')
    for name, row in provenance['initial_states'].items():
        if sha(explicit_path(row['path'])) != row['sha256']:
            raise ValueError('Initial states changed: ' + name)
    native = json.loads(explicit_path(cfg['success']['contract']).read_text())
    for source, expected in native['source_sha256'].items():
        if not explicit_path(source).is_file() or sha(explicit_path(source)) != expected:
            raise ValueError('Pinned native source missing or changed: ' + source)
    if not (explicit_path(cfg['descriptor_root'])/'index.json').is_file():
        raise ValueError('Scene registry index missing: ' + cfg['descriptor_root'])
    cli = cfg['feedback']['cli_path']
    if not os.access(cli if os.sep in cli else (shutil.which(cli) or ''), os.X_OK):
        raise ValueError('Configured feedback CLI is not on PATH or not executable: ' + cli)
    result = get_backend(cfg).preflight(cfg)
    if result['data_errors'] or not all(result['packages'].values()):
        raise ValueError(json.dumps(result, indent=2))
    result['resources'] = resolve_devices(cfg)
    return cfg, result


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--check-only', action='store_true',
                        help='check configuration, R0, initial states and GPU mapping; write nothing')
    parser.add_argument('--experiment-id')
    args = parser.parse_args()
    configuration = args.config.resolve()
    cfg, result = check(configuration)
    print(json.dumps({'local_checks_passed': True, 'backend': cfg['simulation_backend'], 'task': cfg['tasks'][0],
        'observation_dimension': result['observation_spec']['dimension'], 'model': cfg['feedback']['model'],
        'effort': cfg['feedback'].get('effort'), 'packages': result['packages'], 'training_started': False}, indent=2), flush=True)
    if args.check_only:
        return
    from experiment_store import prepare
    name = args.experiment_id or (configuration.parent.name + '_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
    if Path(name).name != name or name in ('.', '..'):
        parser.error('experiment-id must be one new directory name')
    root = ROOT/'runs'/name
    configuration = prepare(configuration, root)
    provider = root/'preflight/provider'
    subprocess.run([sys.executable, str(ROOT/'tools/check_provider.py'), '--config', str(configuration),
                    '--output', str(provider)], cwd=PROJECT, check=True)
    subprocess.run([sys.executable, str(ROOT/'tools/launch_training.py'), '--config', str(configuration),
                    '--provider-check', str(provider/'receipt.json'), '--python', sys.executable], cwd=PROJECT, check=True)
    print('Dashboard: ' + str(root/'index.html'))
    print('Stop: touch ' + str(root/'attempts/attempt_0001/STOP'))


if __name__ == '__main__':
    main()
