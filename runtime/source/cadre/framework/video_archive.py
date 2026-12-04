"""Optional success-video jobs; raw success capture and fixed evaluations are separate."""
from __future__ import annotations

import argparse
import copy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

POLICY = 'representative_async_v1'
BOUNDED = 'bounded_v1'
DERIVED = {'video_status', 'video_frames', 'max_root_pose_copy_error', 'render_method'}


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def local(path, root):
    path, root = Path(path).absolute(), Path(root).absolute()
    if not path.is_relative_to(root) or path.resolve() != path:
        raise ValueError('Success video input leaves its explicit archive or uses a symlink')
    return path


def identity(record):
    return digest({k: v for k, v in record.items() if k not in DERIVED})


def validate_options(options):
    if not options:
        return
    base = {'enabled', 'selection', 'video'}
    if 'ring_device' in options:
        # The episode ring stays on the simulator card unless a large scene needs host memory.
        if options['ring_device'] != 'cpu':
            raise ValueError('success_archive.ring_device may only be "cpu"')
        base = base | {'ring_device'}
    if type(options.get('enabled')) is not bool:
        raise ValueError('Success capture needs an explicit enabled flag')
    if options.get('selection') == BOUNDED:
        # Every evaluation success is kept; training successes are capped per rank and evaluation window.
        limit = options.get('training_per_window')
        if type(limit) is not int or not 1 <= limit <= 1000:
            raise ValueError('Bounded success capture needs a training_per_window between 1 and 1000')
        base = base | {'training_per_window'}
    elif options.get('selection') != 'all':
        raise ValueError('Success capture must preserve every raw successful episode or declare bounded_v1')
    if options.get('video') == 'recorded_states_at_evaluation':
        if set(options) != base:
            raise ValueError('Unknown success-video option')
        return
    if (options.get('video') != POLICY or set(options) != base | {'representatives_per_task'}
            or type(options['representatives_per_task']) is not int
            or not 1 <= options['representatives_per_task'] <= 10):
        raise ValueError('Async success videos need a per-task limit between 1 and 10')


def is_original_start(init_index):
    value = str(init_index or '')
    return value.startswith('original') or '/' not in value


def representatives(records, limit):
    """Prefer evaluation examples, cover both start cohorts, then vary duration."""
    result = []
    tasks = sorted({row['task_id'] for _, row in records})
    for task in tasks:
        pool = sorted(((p, row) for p, row in records if row['task_id'] == task),
            key=lambda item: (item[1]['mode'] != 'evaluation', item[1]['steps'], str(item[0])))
        selected = []
        for original in (False, True):
            # Original starts: declared official states (no level/split path).
            group = [item for item in pool if is_original_start(item[1].get('init_index')) == original]
            if group and len(selected) < limit:
                preferred_mode = group[0][1]['mode']
                group = [item for item in group if item[1]['mode'] == preferred_mode]
                selected.append(group[len(group)//2])
        rest = [item for item in pool if item not in selected]
        while rest and len(selected) < limit:
            # Include a longer successful prefix as well as the median examples.
            item = max(rest, key=lambda item: (item[1]['steps'], str(item[0])))
            selected.append(item); rest.remove(item)
        result.extend(selected)
    return result


def make_job(cfg, name, records, *, window=None, source='representative'):
    output = Path(cfg['output']); archive = output/'successes'
    filename = archive/'video_jobs'/f'{name}.json'
    if filename.exists():
        old = read(filename)
        if old['window'] != window or old['source'] != source:
            raise ValueError('Success-video job identity changed')
        return filename
    refs = []
    for path, record in records:
        path = local(path, archive)
        trajectory = local(path.parent/record['trajectory'], archive)
        refs.append({'record': str(path), 'identity': identity(record),
            'trajectory': str(trajectory), 'trajectory_sha256': hashlib.sha256(trajectory.read_bytes()).hexdigest()})
    snapshot = copy.deepcopy(cfg)
    config = archive/'render_configs'/f'{digest(snapshot)}.json'
    if not config.exists(): write(config, snapshot)
    write(filename, {'schema': 'cadre.success_video_job.v1', 'id': name, 'source': source,
        'window': window, 'config': str(config), 'records': refs, 'attempts': 0,
        'status': 'queued' if refs else 'completed', 'raw_capture': 'all_preserved',
        'remaining_videos': 'on_demand', 'created_at': time.time()})
    return filename


def selected_records(cfg, job):
    archive = Path(cfg['output'])/'successes'
    result = []
    for item in job['records']:
        path = local(item['record'], archive)
        record = read(path)
        trajectory = local(item['trajectory'], archive)
        if (identity(record) != item['identity'] or trajectory != path.parent/record['trajectory']
                or hashlib.sha256(trajectory.read_bytes()).hexdigest() != item['trajectory_sha256']):
            raise ValueError('Queued success-video evidence changed')
        video = local(path.parent/record['video'], archive)
        if record['video_status'] != 'rendered' or not video.exists(): result.append((path, record))
    return result


def render_environment():
    env = dict(os.environ)
    for key in ('RANK', 'LOCAL_RANK', 'WORLD_SIZE', 'MASTER_ADDR', 'MASTER_PORT',
                'LOCAL_WORLD_SIZE', 'TORCHELASTIC_RUN_ID', 'GROUP_RANK', 'ROLE_RANK',
                'ROLE_WORLD_SIZE', 'TORCHELASTIC_ERROR_FILE'):
        env.pop(key, None)
    return env


def start_worker(cfg):
    output = Path(cfg['output']); source = source_root(cfg)
    folder = output/'successes'; folder.mkdir(parents=True, exist_ok=True)
    with (folder/'video_worker.log').open('a') as stream:
        child = subprocess.Popen([sys.executable, '-m', 'cadre.framework.video_archive',
            '--work', '--output', str(output)], cwd=source, env=render_environment(),
            stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
    write(folder/'video_dispatch.json', {'pid': child.pid, 'dispatched_at': time.time(),
        'blocking': False, 'policy': POLICY})


def source_root(cfg):
    """Without a configured locator, use the executing frozen package."""
    return Path(cfg.get('agent_runtime', {}).get('source_root') or Path(__file__).resolve().parents[2])


def record_dispatch_failure(output, update, error):
    """Best-effort derived-output receipt; even receipt I/O cannot fail learning."""
    receipt = {'schema': 'cadre.optional_video_failure.v1', 'update': update,
        'error_type': type(error).__name__, 'error': str(error), 'traceback': traceback.format_exc(),
        'retry': 'next_evaluation_or_manual', 'training_interrupted': False,
        'raw_evidence_deleted': False, 'time': time.time()}
    print(f'Optional success video deferred at update {update}: {type(error).__name__}: {error}',
          file=sys.stderr, flush=True)
    try:
        folder = Path(output)/'successes'
        write(folder/'video_dispatch_errors'/f'{digest(receipt)}.json', receipt)
        write(folder/'video_dispatch_error.json', receipt)
    except Exception as receipt_error:
        print(f'Could not save optional video failure receipt: {receipt_error}', file=sys.stderr, flush=True)


def enqueue_representatives(cfg, output, update):
    from .success_archive import committed_records
    lower = max(0, update-cfg['eval_every'])
    records = [(p, row) for p, row in committed_records(Path(output)/'successes')
        if lower < row['success_update'] <= update]
    chosen = representatives(records, cfg['success_archive']['representatives_per_task'])
    job = make_job(cfg, f'update_{update:06d}', chosen, window={'after': lower, 'through': update})
    # Native success can be zero at an early course boundary. Empty windows
    # need no worker; earlier queued jobs still get a bounded retry opportunity.
    pending = [read(p) for p in (Path(output)/'successes/video_jobs').glob('*.json')]
    if any(p['status'] not in ('completed', 'stopped') and p['attempts'] < 2 for p in pending):
        start_worker(cfg)
    return job


def stopped(cfg):
    roots = {Path(cfg['output']), Path(cfg.get('_agent_branch', {}).get('root_run', cfg['output']))}
    return any((root/'STOP').exists() or ((root/'status.json').exists()
        and read(root/'status.json').get('status') == 'stopped_by_user') for root in roots)


def resources_available(cfg):
    result = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.free', '--format=csv,noheader,nounits'],
        capture_output=True, text=True, timeout=10, check=True)
    device = int(cfg['device'].split(':')[-1])
    for line in result.stdout.splitlines():
        index, free = (int(part.strip()) for part in line.split(','))
        if index == device: return free >= 8192
    return False


def run_job(filename, cfg):
    job = read(filename)
    if stopped(cfg): return False
    if not resources_available(cfg):
        job.update(status='waiting_resources', minimum_free_gpu_memory_mb=8192)
        write(filename, job); return False
    if not selected_records(cfg, job):
        job.update(status='completed', completed_at=time.time()); write(filename, job); return True
    job.update(status='running', attempts=job['attempts']+1, started_at=time.time())
    write(filename, job)
    process = None
    try:
        with filename.with_suffix('.log').open('a') as stream:
            process = subprocess.Popen([sys.executable, '-m', 'cadre.framework.success_archive',
                '--config', job['config'], '--selection', str(filename)],
                cwd=source_root(cfg), env=render_environment(),
                stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
            deadline = time.monotonic()+600
            while process.poll() is None:
                if stopped(cfg): raise InterruptedError('Success-video worker stopped by user')
                if time.monotonic() >= deadline: raise TimeoutError('Representative video job exceeded 600 seconds')
                time.sleep(.5)
        if process.returncode: raise RuntimeError(f'Success-video renderer exited {process.returncode}')
        if selected_records(cfg, job): raise RuntimeError('Renderer left selected success videos incomplete')
        job.update(status='completed', completed_at=time.time())
    except Exception as exc:
        job.update(status='stopped' if isinstance(exc, InterruptedError) else 'failed',
            error_type=type(exc).__name__, error=str(exc), training_interrupted=False)
    finally:
        if process is not None and process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try: process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL); process.wait(timeout=5)
        write(filename, job)
    return job['status'] == 'completed'


def work(output):
    folder = Path(output)/'successes'; folder.mkdir(parents=True, exist_ok=True)
    with (folder/'video_worker.lock').open('a') as lock:
        try: fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError: return
        for filename in sorted((folder/'video_jobs').glob('*.json')):
            job = read(filename)
            if job['status'] in ('completed', 'stopped') or job['attempts'] >= 2: continue
            cfg = read(local(job['config'], folder))
            if stopped(cfg): return
            try:
                if not run_job(filename, cfg) and read(filename)['status'] == 'waiting_resources': return
            except Exception as exc:
                job.update(status='failed', attempts=job['attempts']+1, error=str(exc), training_interrupted=False)
                write(filename, job)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--work', action='store_true')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--record', action='append', type=Path, default=[])
    args = parser.parse_args()
    if args.work:
        if not args.output: parser.error('--work requires --output')
        work(args.output); return
    if not args.config or not args.record: parser.error('On-demand rendering requires --config and --record')
    cfg = read(args.config); archive = Path(cfg['output'])/'successes'
    records = [(local(p, archive), read(local(p, archive))) for p in args.record]
    name = 'requested_'+digest([str(p) for p, _ in records])[:20]
    job = make_job(cfg, name, records, source='on_demand')
    start_worker(cfg)
    print(json.dumps({'job': str(job), 'blocking': False}))


if __name__ == '__main__': main()
