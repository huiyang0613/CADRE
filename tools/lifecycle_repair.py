"""Detect and recover experiment failures beyond the feedback boundary.

This module belongs to the frozen watchdog, not to an Agent-editable runtime.
Recovery preserves failed artifacts and retries comparisons in a new namespace.
"""
from __future__ import annotations

import copy
import fcntl
import json
import os
from pathlib import Path
import time

from launch_training import sha, write

TERMINAL = {'stopped_by_user', 'completed', 'completed_early_stop', 'branch_completed', 'mastered',
            'reward_retry_budget_exhausted', 'reward_regeneration_needs_action', 'needs_action',
            'curriculum_revision_needs_action', 'curriculum_trial_budget_exhausted', 'course_reward_budget_exhausted'}


def read(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except FileNotFoundError:
        return default


def stopped(run):
    return ((run/'STOP').exists() or (run/'repair_service/STOP').exists()
            or read(run/'status.json', {}).get('status') in TERMINAL)


def live_owner(run):
    """The inherited supervisor lock covers learners and simulator descendants."""
    with (run/'supervisor.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    launch = read(run/'launch.json', {})
    for key in ('supervisor_pid', 'training_pid', 'coordinator_pid'):
        pid = launch.get(key)
        if not isinstance(pid, int):
            continue
        try:
            args = (Path('/proc')/str(pid)/'cmdline').read_bytes()
            state = (Path('/proc')/str(pid)/'stat').read_text().split(') ', 1)[1][0]
        except (FileNotFoundError, ProcessLookupError):
            continue
        if state != 'Z' and str(run).encode() in args:
            return True
    return False


def ref(path):
    return {'path': str(path), 'sha256': sha(path)}


def checked_ref(value, run):
    from auto_repair import local
    if (not isinstance(value, dict) or not isinstance(value.get('path'), str)
            or not isinstance(value.get('sha256'), str)):
        raise ValueError('Maintenance input must be an explicit hashed local reference')
    path = local(value['path'], run)
    if sha(path) != value['sha256']:
        raise ValueError('Maintenance input changed: '+str(path))
    return path


def comparison_boundary(request_path, run):
    """Resolve a typed regeneration bootstrap without treating it as a trial.

    Every traversed request and its completed outcome are pinned in the incident.
    Maintenance retries generation; it never turns a bootstrap into branch training.
    """
    inputs, visited = [], set()
    current = request_path
    bootstraps = []
    for _ in range(16):
        if current in visited:
            raise ValueError('Maintenance comparison bootstrap contains a cycle')
        visited.add(current)
        inputs.append(ref(current))
        request = read(current)
        if not isinstance(request, dict):
            raise ValueError('Maintenance comparison request must be an object')
        for key in ('config', 'source_snapshot', 'report', 'curriculum_proposal',
                    'curriculum_admission', 'course_entry_anchor', 'retry_experience'):
            if request.get(key) is not None:
                inputs.append(ref(checked_ref(request[key], run)))
        kind = request.get('kind')
        if kind == 'retry_failed_comparison':
            if bootstraps:
                raise ValueError('Nested regeneration bootstraps are unsupported by the executor')
            if request.get('parent_checkpoint') is not None:
                raise ValueError('Regeneration bootstrap cannot override its previous parent checkpoint')
            round_number = request.get('diagnosis_round')
            if round_number is not None and (type(round_number) is not int or round_number < 1):
                raise ValueError('Regeneration diagnosis round must be a positive integer')
            bootstraps.append(ref(current))
            current = checked_ref(request.get('previous_request'), run)
            continue
        if kind not in (None, 'reward_comparison', 'curriculum_comparison', 'curriculum_trial',
                        'course_reward_loop', 'course_reward_trial', 'course_entry_recovery',
                        'reseed_comparison'):
            raise ValueError('Unsupported maintenance comparison kind: '+str(kind))
        checkpoint = checked_ref(request.get('parent_checkpoint'), run)
        inputs.append(ref(checkpoint))
        if bootstraps:
            outcome_path = current.parent/'result.json'
            result = read(outcome_path)
            if (not isinstance(result, dict) or result.get('qualified') is not True
                    or result.get('selected_level') is not None
                    or result.get('parent_checkpoint') != request['parent_checkpoint']
                    or result.get('update') != request.get('update')):
                raise ValueError('Regeneration bootstrap requires a verified completed unselected comparison')
            inputs.append(ref(outcome_path))
        return checkpoint, list({item['path']: item for item in inputs}.values()), bootstraps
    raise ValueError('Maintenance comparison bootstrap exceeds its bounded lineage depth')


def detect(run):
    """Capture any unattended failed stage, including worker crashes."""
    from auto_repair import active_config, identity, local
    run = Path(run).absolute()
    if stopped(run) or live_owner(run):
        return None
    status = read(run/'status.json', {})
    launch = read(run/'launch.json', {})
    failure = run/'supervisor_failure.json'
    failed = status.get('status') in {'failed', 'needs_attention', 'repair_pending'}
    # A prepared run is not a dead process. Allow a launcher a startup grace.
    if not failed and not failure.exists():
        if (not launch or status.get('status') in {None, 'prepared'}
                or time.time()-(run/'launch.json').stat().st_mtime < 30):
            return None
    config_file, cfg = active_config(run)
    pending = status.get('pending_comparison')
    comparison = local(pending, run) if pending else None
    if comparison and comparison.exists():
        committed = read(comparison.parent/'commit.json', {})
        if committed and status.get('last_logged_update', 0) > committed.get('update', 0):
            comparison = None  # Main training progressed beyond this historical handoff.
    logs = []
    active_wave = status.get('active_curriculum_comparison')
    if active_wave:
        wave = local(active_wave, run)
        logs.extend(wave.glob('L*/failed_*.json'))
        logs.extend(wave.glob('L*/worker.log'))
    boundary_error, comparison_inputs, bootstraps = None, [], []
    if comparison and comparison.exists():
        # A committed result is resumed, never trained/selected a second time.
        commit = read(comparison.parent/'commit.json', {})
        try:
            if commit:
                checkpoint = checked_ref(commit['checkpoint'], run)
            else:
                checkpoint, comparison_inputs, bootstraps = comparison_boundary(comparison, run)
                if not bootstraps:
                    comparison_inputs = []  # Existing trial refs already have direct incident owners.
        except (ValueError, KeyError, TypeError, OSError) as error:
            checkpoint = None
            boundary_error = str(error)
        mode = 'comparison'
        logs.extend(comparison.parent.glob('L*/failed_*.json'))
        logs.extend(comparison.parent.glob('L*/worker.log'))
        logs.extend(comparison.parent.glob('coordinator.log'))
    else:
        checkpoint = next((p for p in (run/'latest.pt', run/'initial.pt') if p.is_file()), None)
        mode = 'train' if checkpoint else 'fresh'
        logs.extend(run.glob('failed_*.json'))
    logs.extend(run.glob('launcher*.log'))
    logs.extend(run.glob('supervisor*.log'))
    # A coordinator can advance pending_comparison while retaining its original
    # stdout file. Follow the launched process, not only the latest request.
    primary = []
    if launch.get('log_path'):
        path = local(launch['log_path'], run)
        if path.is_file():
            primary.append(path)
    elif 'cadre.framework.branch_trials' in launch.get('command', []):
        logs = sorted((run/'comparisons').glob('*/coordinator.log'), key=lambda p: p.stat().st_mtime)
        if logs:
            primary.append(logs[-1])
    elif comparison and (comparison.parent/'coordinator.log').is_file():
        primary.append(comparison.parent/'coordinator.log')
    if status.get('active_failure'):
        path = local(status['active_failure'], run)
        if path.is_file():
            primary.insert(0, path)
    if failure.exists():
        logs.append(failure)
    # Capture worker errors first; the main launcher may merely report handoff.
    logs = list(dict.fromkeys([*primary, *sorted(set(logs),
        key=lambda p: (p.name.startswith('failed_'), p.stat().st_mtime), reverse=True)]))[:6]
    evidence = []
    for path in logs:
        local(path, run)
        with path.open('rb') as stream:
            stream.seek(max(0, path.stat().st_size-16000))
            excerpt = stream.read().decode('utf-8', errors='replace')
        evidence.append({**ref(path), 'tail': excerpt})
    incident = {'schema': 'cadre.lifecycle_incident.v1', 'kind': 'unhandled_experiment_failure',
        'category': 'runtime', 'recovery': 'repair', 'resume_mode': mode,
        'update': status.get('last_logged_update', 0), 'request_id': None, 'diagnosis_attempt': 0,
        'configuration': str(config_file), 'configuration_sha256': sha(config_file),
        'checkpoint': ref(checkpoint) if checkpoint else None,
        'latest_checkpoint': ref(run/'latest.pt') if (run/'latest.pt').exists() else None,
        'pending_comparison': ref(comparison) if comparison else None,
        'feedback_directory': str(local(status['active_feedback_dir'], run)
                                  if status.get('active_feedback_dir') else run/'feedback'),
        'error': (evidence[0]['tail'][-4000:] if primary and evidence else
                  str(status.get('error') or 'Worker/supervisor exited before the experiment completed')),
        'evidence': evidence, 'exit_code': status.get('exit_code')}
    if bootstraps:
        incident.update(comparison_inputs=comparison_inputs, comparison_bootstraps=bootstraps)
    if boundary_error is not None:
        incident.update(kind='comparison_boundary_integrity', category='integrity',
            recovery='needs_attention', error=boundary_error)
    incident['id'] = identity(incident)[:24]
    return incident


def verify_boundary(run, incident):
    from auto_repair import active_config
    if stopped(run):
        raise RuntimeError('Automatic repair stopped by user or terminal budget')
    path, cfg = active_config(run)
    if path != Path(incident['configuration']) or sha(path) != incident['configuration_sha256']:
        raise ValueError('Maintenance configuration changed')
    for key in ('checkpoint', 'latest_checkpoint', 'pending_comparison'):
        if incident.get(key):
            checked_ref(incident[key], run)
    for item in incident.get('comparison_inputs', []):
        checked_ref(item, run)
    for item in incident.get('evidence', []):
        checked_ref(item, run)
    if incident['resume_mode'] == 'fresh' and (run/'latest.pt').exists():
        raise ValueError('Fresh recovery cannot discard a newly written checkpoint')
    return cfg


def clone_comparison(run, incident, revision):
    """Retry the same candidates and budget; never overwrite failed trials."""
    request_path = checked_ref(incident['pending_comparison'], run)
    request = read(request_path)
    if read(request_path.parent/'commit.json'):
        return None  # The caller resumes the committed checkpoint directly.
    if request.get('kind') == 'retry_failed_comparison':
        checkpoint, _, _ = comparison_boundary(request_path, run)
        if incident.get('checkpoint') != ref(checkpoint):
            raise ValueError('Regeneration bootstrap parent changed during maintenance')
        for item in incident.get('comparison_inputs', []):
            checked_ref(item, run)
    folder = run/'comparisons'/(request_path.parent.name+'_maintenance_'+revision.name)
    folder.mkdir(parents=True, exist_ok=False)
    candidate = copy.deepcopy(request)
    candidate.update(config=ref(revision/'config.json'), source_snapshot=ref(revision/'source_snapshot.json'),
        maintenance_parent=ref(request_path), maintenance_incident=incident['id'])
    retry = read(request_path.parent/'retry_pending.json')
    if retry and retry.get('next_action') == 'regenerate_with_failed_trial_memory':
        result = read(checked_ref(retry['result'], run))
        if (not result.get('qualified') or result.get('selected_level') is not None
                or result.get('parent_checkpoint') != request['parent_checkpoint']
                or result.get('update') != request['update']):
            raise ValueError('Completed comparison recovery has inconsistent retry evidence')
        candidate.update(kind='retry_failed_comparison', previous_request=ref(request_path))
    # Bind all unchanged inputs again. The diagnosis and its admissions remain
    # immutable; validation/selection are rerun under the repaired runtime.
    for key in ('parent_checkpoint', 'report', 'previous_request', 'curriculum_proposal',
                'curriculum_admission', 'parent_review_request', 'initial_course_request', 'initial_course_result'):
        if candidate.get(key):
            checked_ref(candidate[key], run)
    write(folder/'request.json', candidate)
    write(folder/'maintenance_restart.json', {'incident': incident['id'],
        'previous_comparison': str(request_path.parent), 'previous_compute_preserved': True,
        'policy': ('regenerate with completed trial memory; no repeated branch training'
            if candidate.get('kind') == 'retry_failed_comparison' else
            'same course-entry state, candidates, clocks and trial cap; new physical episodes'),
        'learning_failure': False})
    return folder/'request.json'


def prepare_launch(run, revision):
    """Publish the new comparison pointer only after validation has finished."""
    recovery = read(revision/'recovery_receipt.json')
    incident = recovery['incident']
    if incident.get('schema') != 'cadre.lifecycle_incident.v1':
        return False
    verify_boundary(run, incident)
    if incident['resume_mode'] != 'comparison':
        return False
    request = clone_comparison(run, incident, revision)
    if request is None:
        return False
    state = read(run/'status.json', {})
    # Old failures remain in immutable incident and attempt files, but do not
    # masquerade as the error of a new owner.
    state.pop('error', None)
    state.pop('active_failure', None)
    state.pop('exit_code', None)
    write(run/'status.json', {**state, 'status': 'comparison_pending',
        'pending_comparison': str(request), 'maintenance_incident': incident['id']})
    return True


def recovered(run, result):
    """A prior completed diagnosis cannot certify later branch recovery."""
    incident = read(run/'repairs'/result['incident']/'incident.json', {})
    if incident.get('schema') != 'cadre.lifecycle_incident.v1':
        return None
    state = read(run/'status.json', {})
    if incident['resume_mode'] == 'comparison':
        completed = state.get('completed_comparison')
        if not completed:
            return False
        request = read(Path(completed)/'request.json', {})
        return (request.get('maintenance_incident') == incident['id']
                and (Path(completed)/'commit.json').exists())
    return state.get('last_logged_update', 0) > incident['update'] or state.get('status') == 'completed'
