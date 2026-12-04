"""Concurrent matched trials with explicit GPU ownership and bounded shutdown.

Isaac's physics and Vulkan devices share physical indices here. Workers retain
the full identity device order and each single-rank branch names its own GPU.
The single-card mode instead runs main training and all four branches on one
declared GPU: branches split the main environment count, at most
max_concurrent_workers branch processes run at once and evaluations on that
GPU are serialized. Each Isaac process holds about 4 GiB of fixed Kit memory,
so four branches plus one evaluation exceed a 22 GiB card.
"""
from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


# Main learner and every trial branch each own one GPU; all are single-rank.
EXECUTION = 'parallel_matched_checkpoint_v1'
EXECUTIONS = (EXECUTION,)
BRANCHES = 4
DDP_ENV = ('RANK', 'LOCAL_RANK', 'WORLD_SIZE', 'MASTER_ADDR', 'MASTER_PORT',
           'LOCAL_WORLD_SIZE', 'TORCHELASTIC_RUN_ID', 'GROUP_RANK', 'ROLE_RANK',
           'ROLE_WORLD_SIZE', 'TORCHELASTIC_RESTART_COUNT', 'TORCHELASTIC_MAX_RESTARTS',
           'TORCHELASTIC_ERROR_FILE')


class ParallelStopped(RuntimeError):
    """Explicit user stop; never publish a comparison or resume training."""


def write(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def validate_policy(cfg):
    multilevel = cfg.get('agent_runtime', {}).get('multilevel', {})
    parallel = multilevel.get('parallel')
    if multilevel.get('execution') != EXECUTION or not isinstance(parallel, dict):
        raise ValueError('An explicit parallel matched-checkpoint policy is required')
    if type(cfg.get('expected_world_size')) is not int or cfg['expected_world_size'] != 1:
        raise ValueError('Isaac parallel trials require an explicitly versioned single-rank topology')
    groups = parallel.get('device_groups')
    if (not isinstance(groups, list) or len(groups) != 4
            or any(not isinstance(group, list) or len(group) != 1 for group in groups)
            or any(not isinstance(value, str) or not value.isdigit() or str(int(value)) != value
                   for group in groups for value in group)):
        raise ValueError('Declare four single-device GPU groups for L1 through L4')
    levels = multilevel.get('levels', [3, 4])
    if len({groups[level-1][0] for level in levels}) != len(levels):
        # Only the configured levels' groups train branches; an unused level's group is ignored.
        raise ValueError('Parallel GPU groups must be disjoint')
    for key in ('poll_seconds', 'shutdown_grace_seconds'):
        value = parallel.get(key)
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0 or value > 60:
            raise ValueError(f'Parallel {key} must be finite and in (0, 60]')
    return parallel


def branch_topology(cfg):
    """Every branch keeps the main learner's single-rank topology and environment count."""
    validate_policy(cfg)
    return cfg['expected_world_size'], cfg.get('envs_per_task')


def topology_transition(source_cfg, target_cfg):
    """Account for repartitioning without claiming equivalent PPO dynamics."""
    def shape(cfg):
        return {key: cfg[key] for key in ('expected_world_size', 'envs_per_task', 'rollout_steps')}
    source, target = shape(source_cfg), shape(target_cfg)
    samples = lambda v: v['expected_world_size'] * v['envs_per_task'] * v['rollout_steps']
    if (samples(source) != samples(target)
            or source_cfg['rsl_rl']['algorithm'] != target_cfg['rsl_rl']['algorithm']):
        raise ValueError('Topology conversion changed global samples or PPO hyperparameters')
    changed = source != target
    differences = ['local_advantage_normalization', 'minibatch_partitioning',
                   'rank_dependent_reset_seeds', 'floating_point_reductions'] if changed else []
    if samples(source) != samples(target):
        differences = ['samples_per_update', 'minibatch_size', *differences]
    return {'source': source, 'target': target, 'global_samples_per_task_update': samples(source),
            'target_global_samples_per_task_update': samples(target),
            'topology_changed': changed, 'numerically_equivalent': not changed,
            'differences': differences,
            'physical_resume': 'fresh_episodes', 'exact_distributed_continuation': False,
            'rng_limit': 'Only checkpoint-writer streams are saved; per-rank and simulator/reset streams are not recovered.'}


def gpu_inventory():
    """Read device identities without importing CUDA or simulator contexts."""
    result = subprocess.run(['nvidia-smi', '--query-gpu=index,uuid', '--format=csv,noheader,nounits'],
        check=True, capture_output=True, text=True, timeout=15)
    rows = []
    for line in result.stdout.splitlines():
        parts = [part.strip() for part in line.split(',')]
        if len(parts) != 2 or not parts[0].isdigit() or not parts[1].startswith('GPU-'):
            raise ValueError('Malformed NVIDIA GPU inventory')
        rows.append({'index': parts[0], 'uuid': parts[1]})
    rows.sort(key=lambda item: int(item['index']))
    if (not rows or len({r['index'] for r in rows}) != len(rows)
            or len({r['uuid'] for r in rows}) != len(rows)
            or [int(r['index']) for r in rows] != list(range(len(rows)))):
        raise ValueError('GPU inventory requires unique contiguous physical indices and UUIDs')
    return rows


def resolve_devices(cfg):
    policy = validate_policy(cfg)
    inventory = gpu_inventory()
    def resolve(alias):
        found = [row for row in inventory if alias == row['index'] or
                 (alias.startswith('GPU-') and row['uuid'].startswith(alias))]
        if len(found) != 1:
            raise ValueError(f'Missing or ambiguous GPU identifier: {alias}')
        return found[0]
    groups = [[resolve(alias) for alias in group] for group in policy['device_groups']]
    multilevel = cfg['agent_runtime']['multilevel']
    used = [groups[level-1] for level in multilevel.get('levels', [3, 4])]
    if len({row['uuid'] for group in used for row in group}) != len(used):
        raise ValueError('GPU aliases resolve to overlapping physical devices')
    inherited = os.environ.get('CUDA_VISIBLE_DEVICES')
    if inherited is not None:
        visible = [resolve(alias.strip())['uuid'] for alias in inherited.split(',') if alias.strip()]
        if visible != [row['uuid'] for row in inventory]:
            raise ValueError('Isaac parallel rendering requires unmasked or full identity CUDA device ordering')
    return {'groups': groups, 'inventory': inventory, 'inherited_cuda_visible_devices': inherited,
            'worker_cuda_device_order': 'PCI_BUS_ID',
            'worker_cuda_visible_devices': ','.join(row['uuid'] for row in inventory),
            'worker_visibility': 'full_identity_UUID_order; no per-worker subset mask',
            'device_binding': 'single-rank cfg.device uses the physical CUDA/Vulkan GPU index'}


@contextlib.contextmanager
def evaluation_slot(cfg, log=None):
    """Fixed evaluations run on the learner's own GPU; no slot is shared between learners."""
    yield


def stop_requested(cfg):
    root = Path(cfg['output'])
    if (root/'STOP').exists():
        return True
    status = root/'status.json'
    return status.is_file() and json.loads(status.read_text()).get('status') == 'stopped_by_user'


def check_stopped(root):
    if stop_requested({'output': str(root)}):
        raise ParallelStopped('Parallel comparison stopped by user')


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _pid_alive(pid):
    if type(pid) is not int or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


def _group_alive(pgid):
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False


def _command(job):
    folder = Path(job['folder'])
    # Torchrun detaches even a single rank into another session. A direct worker
    # keeps its evaluator descendants in our owned group and retains the lock.
    return [sys.executable, '-m', 'cadre.framework.train', '--config', str(folder/'config.json'),
            '--mode', 'train', '--resume', str(job.get('resume') or folder/'start.pt')]


NONFINITE_REASON = 'nonfinite_simulator_state'


def reject_nonfinite(folder, attempts):
    """Reject a candidate whose own training reached a non-finite simulator state.

    The candidate is reported at its last fixed evaluation and checkpoint, and it is not
    eligible for selection. Without a fixed evaluation after its start nothing can be
    reported, and the failure stays a comparison failure (None).
    """
    folder = Path(folder)
    branch = json.loads((folder/'config.json').read_text()).get('_agent_branch') or {}
    start = branch.get('start_update')
    if type(start) is not int:
        return None
    reports = []
    for file in (folder/'evaluations').glob('update_*/report.json'):
        report = json.loads(file.read_text())
        if report['update'] > start:
            reports.append((report['update'], file, report))
    if not reports:
        return None
    update, report_file, report = max(reports, key=lambda item: item[0])
    # The evaluated policy, located by name inside this branch (a copied branch keeps its old paths).
    checkpoint = folder/'checkpoints'/Path(report['checkpoint']).name
    if not checkpoint.is_file():
        return None
    record = {'schema': 'cadre.branch_rejection.v1', 'reason': NONFINITE_REASON, 'update': update,
        'start_update': start, 'promoted': False, 'action': 'rejected', 'recovery_required': True,
        'recovery_reason': NONFINITE_REASON,
        'learning_origin_update': branch.get('learning_origin_update', start),
        'ppo_updates': update-start, 'checkpoint': {'path': str(checkpoint), 'sha256': _sha(checkpoint)},
        'evaluation': {'path': str(report_file), 'sha256': _sha(report_file)},
        'configuration': {'path': str(folder/'config.json'), 'sha256': _sha(folder/'config.json')},
        'failures': [{'path': str(file), 'sha256': _sha(file)}
                     for file in sorted(folder.glob('failed_*.json')) + sorted(folder.glob('failed_attempt_*/failed_*.json'))],
        'attempts': attempts,
        'policy': 'selection-ineligible candidate; reported at its last fixed evaluation, later updates are not used',
        'new_reward_proposals': 0, 'policy_selection_performed': False}
    write(folder/'branch_rejected.json', record)
    return record


def _lock_fds():
    value = os.environ.get('CADRE_LOCK_FD')
    if value is None:
        return ()
    if not value.isdigit():
        raise ValueError('Invalid inherited CADRE supervisor lock descriptor')
    descriptor = int(value)
    os.fstat(descriptor)
    return (descriptor,)


def _shutdown(workers, grace):
    """Reap leaders and terminate complete process groups, including evaluators."""
    for worker in workers:
        try:
            os.killpg(worker['process'].pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    deadline = time.monotonic() + grace
    while time.monotonic() < deadline:
        for worker in workers:
            worker['process'].poll()
        if not any(_group_alive(worker['process'].pid) for worker in workers):
            break
        time.sleep(min(.05, max(0, deadline-time.monotonic())))
    for worker in workers:
        if _group_alive(worker['process'].pid):
            try:
                os.killpg(worker['process'].pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        worker['process'].wait(timeout=5)


def run_parallel(cfg, jobs, comparison_dir, command_builder=None):
    """Run prepared branches together; any failed worker invalidates selection."""
    # Imported here: the launcher executes this file on its own to read the device policy.
    from . import gpu_guard
    policy = validate_policy(cfg)
    resources = resolve_devices(cfg)
    comparison_dir = Path(comparison_dir)
    jobs = sorted(jobs, key=lambda job: job['level'])
    levels = [job['level'] for job in jobs]
    if len(set(levels)) != len(levels) or any(type(level) is not int or level not in range(1, 5) for level in levels):
        raise ValueError('Parallel jobs require unique L1 through L4 identities')
    descriptors = _lock_fds()
    completed_jobs = []
    for job in jobs:
        folder = Path(job['folder'])
        if folder.resolve() != folder.absolute() or folder.parent != comparison_dir or folder.name != f'L{job["level"]}':
            raise ValueError('Parallel worker folder must match its comparison and level')
        branch = job['config']
        expected_device = 'cuda:' + resources['groups'][job['level']-1][0]['index']
        world, environments = branch_topology(cfg)
        if (branch.get('expected_world_size') != world or branch.get('device') != expected_device
                or (environments is not None and branch.get('envs_per_task') != environments)):
            raise ValueError('Parallel branch topology/device differs from its declared GPU group')
        receipt = folder/'worker_run.json'
        if receipt.exists():
            prior = json.loads(receipt.read_text())
            if _pid_alive(prior.get('pid')) or (type(prior.get('pgid')) is int and _group_alive(prior['pgid'])):
                raise RuntimeError(f'Parallel worker still owns a live process: {folder}')
            if ((folder/'branch_complete.json').is_file() and prior.get('status') == 'completed'
                    and prior.get('exit_code') == 0 and prior.get('level') == job['level']
                    and prior.get('configuration') == str(folder/'config.json')
                    and prior.get('configuration_sha256') == _sha(folder/'config.json')
                    and prior.get('device') == expected_device
                    and prior.get('devices') == resources['groups'][job['level']-1]):
                completed_jobs.append(job['level'])
                continue
            raise ValueError(f'Interrupted branch requires explicit recovery; evidence retained: {folder}')
        if (folder/'worker.log').exists():
            raise ValueError(f'Interrupted branch requires explicit recovery; evidence retained: {folder}')
    if stop_requested(cfg):
        raise ParallelStopped('Parallel comparison stopped by user before launch')
    record_path = comparison_dir/'parallel_execution.json'
    if record_path.exists():
        prior = json.loads(record_path.read_text())
        if (completed_jobs == levels and prior.get('status') == 'completed' and prior.get('levels') == levels
                and prior.get('resources') == resources and prior.get('workers') == [
                    json.loads((Path(job['folder'])/'worker_run.json').read_text()) for job in jobs]):
            check_stopped(cfg['output'])
            return prior
        raise ValueError('Existing parallel execution requires explicit recovery; evidence retained')
    if completed_jobs:
        raise ValueError('Completed branches have no complete matching parallel execution receipt')
    limit = policy.get('max_concurrent_workers', len(jobs))
    record = {'schema': 'cadre.parallel_execution.v1', 'status': 'starting',
              'coordinator_pid': os.getpid(), 'levels': levels, 'resources': resources,
              'max_concurrent_workers': limit,
              'matched_training_cap': cfg['agent_runtime']['multilevel']['max_trial_updates'],
              'selection_order': 'fixed PPO update; wall-clock completion order is ignored',
              'workers': [], 'started_at': time.time()}
    write(record_path, record)
    workers, handlers, claims = [], {}, []
    stopped = False
    def stop(signum, frame):
        nonlocal stopped
        stopped = True
    def check_stop():
        if stopped or stop_requested(cfg):
            raise ParallelStopped('Parallel comparison stopped by user')
    def launch(job, attempt=0):
        check_stop()
        folder = Path(job['folder'])
        gpu_guard.wait_for_room(int(job['config']['device'].split(':')[1]), check_stop, policy['poll_seconds'])
        env = dict(os.environ)
        for key in DDP_ENV:
            env.pop(key, None)
        env['CUDA_DEVICE_ORDER'] = resources['worker_cuda_device_order']
        env['CUDA_VISIBLE_DEVICES'] = resources['worker_cuda_visible_devices']
        command = (command_builder or _command)(job)
        # Resolve every fallible metadata input before creating a process.
        receipt = {'schema': 'cadre.parallel_worker.v1', 'level': job['level'],
                   'status': 'running', 'coordinator_pid': os.getpid(), 'command': command,
                   'device': job['config']['device'], 'devices': resources['groups'][job['level']-1],
                   'configuration': str(folder/'config.json'),
                   'configuration_sha256': _sha(folder/'config.json'), 'started_at': time.time()}
        with (folder/'worker.log').open('x') as log:
            process = subprocess.Popen(command, cwd=job['config']['agent_runtime']['source_root'],
                env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True, pass_fds=descriptors)
            workers.append({'process': process, 'folder': folder, 'receipt': receipt, 'job': job,
                            'attempt': attempt})
        receipt.update(pid=process.pid, pgid=process.pid)
        record['workers'].append(receipt)
        write(folder/'worker_run.json', receipt)
        write(record_path, record)
    pending = list(jobs)
    try:
        for sig in (signal.SIGINT, signal.SIGTERM):
            handlers[sig] = signal.signal(sig, stop)
        # Own every card for the whole comparison, in index order, before any worker starts.
        for index in sorted({int(job['config']['device'].split(':')[1]) for job in jobs}):
            claims.append(gpu_guard.claim(index, check_stop, policy['poll_seconds']))
        while pending and len(workers) < limit:
            launch(pending.pop(0))
        record['status'] = 'running'
        write(record_path, record)
        while True:
            check_stop()
            finished = not pending
            for worker in workers:
                code = worker['process'].poll()
                if code is None:
                    finished = False
                elif worker['receipt']['status'] != 'running':
                    continue
                elif code != 0:
                    # A continued branch carries copied progress that a restart would move aside.
                    if (worker['attempt'] >= gpu_guard.MAX_RETRIES or not gpu_guard.transient(worker['folder'])
                            or worker['job'].get('resume')):
                        rejection = (reject_nonfinite(worker['folder'], worker['attempt']+1)
                                     if gpu_guard.nonfinite(worker['folder']) else None)
                        if rejection is None:
                            raise subprocess.CalledProcessError(code, worker['receipt']['command'])
                        # Other candidates keep training; this one is reported but cannot be selected.
                        worker['receipt'].update(status='rejected', exit_code=code, finished_at=time.time(),
                            rejection=NONFINITE_REASON)
                        write(worker['folder']/'worker_run.json', worker['receipt'])
                        write(record_path, record)
                        continue
                    # An allocation or simulator-start failure: start the branch again from its prepared state.
                    worker['receipt'].update(status='retried', exit_code=code, finished_at=time.time())
                    write(worker['folder']/'worker_run.json', worker['receipt'])
                    gpu_guard.archive_attempt(worker['folder'], worker['attempt'] + 1)
                    workers.remove(worker)
                    deadline = time.monotonic() + gpu_guard.RETRY_WAIT_SECONDS
                    while time.monotonic() < deadline:
                        check_stop()
                        time.sleep(policy['poll_seconds'])
                    launch(worker['job'], worker['attempt'] + 1)
                    finished = False
                    break
                elif worker['receipt']['status'] == 'running':
                    worker['receipt'].update(status='completed', exit_code=code, finished_at=time.time())
                    write(worker['folder']/'worker_run.json', worker['receipt'])
            running = sum(worker['receipt']['status'] == 'running' for worker in workers)
            while pending and running < limit:
                launch(pending.pop(0))
                running, finished = running + 1, False
            if finished:
                break
            time.sleep(policy['poll_seconds'])
        check_stop()
        # A torchrun leader exiting does not authorize orphan simulator children.
        if any(_group_alive(worker['process'].pid) for worker in workers):
            raise RuntimeError('Parallel worker exited with live descendants; comparison is incomplete')
        record.update(status='completed', finished_at=time.time())
        write(record_path, record)
        return record
    except BaseException as error:
        _shutdown(workers, policy['shutdown_grace_seconds'])
        for worker in workers:
            if worker['receipt']['status'] == 'running':
                worker['receipt'].update(status='stopped_by_user' if isinstance(error, ParallelStopped) else 'cancelled',
                    exit_code=worker['process'].returncode, finished_at=time.time())
                write(worker['folder']/'worker_run.json', worker['receipt'])
        record.update(status='stopped_by_user' if isinstance(error, ParallelStopped) else 'failed',
                      error=f'{type(error).__name__}: {error}', finished_at=time.time())
        write(record_path, record)
        raise
    finally:
        for held in claims:
            held.release()
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
