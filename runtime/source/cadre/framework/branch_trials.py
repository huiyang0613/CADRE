"""Matched-checkpoint candidate trials with explicit parallel execution receipts.

The learner exits cleanly before this coordinator starts GPU workers. No branch
inherits another branch's optimizer, memory, simulator state or model responses.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from .config import digest, read
from .multilevel_feedback import options


def sha(file):
    return hashlib.sha256(Path(file).read_bytes()).hexdigest()


def write(file, value):
    from .agent_feedback import write as immutable_write
    immutable_write(Path(file), value, immutable=True)


def ref(file):
    return {'path': str(Path(file).absolute()), 'sha256': sha(file)}


def verify_ref(value, root):
    p = Path(value['path']).absolute()
    if not p.is_relative_to(root) or p.resolve() != p or sha(p) != value['sha256']:
        raise ValueError('Comparison artifact leaves its run or changed after freezing')
    return p


def copy_file(source, target):
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if sha(source) != sha(target):
            raise ValueError(f'Immutable comparison copy changed: {target}')
    else:
        shutil.copyfile(source, target)
    return ref(target)


def save(file, checkpoint):
    import torch
    file = Path(file)
    file.parent.mkdir(parents=True, exist_ok=True)
    temporary = file.with_suffix('.tmp')
    torch.save(checkpoint, temporary)
    temporary.replace(file)


def save_continuation(file, checkpoint):
    """An interrupted publication may reuse only the exact selected state."""
    import torch
    import numpy as np
    def equal(left, right):
        if type(left) is not type(right):
            return False
        if isinstance(left, torch.Tensor):
            return left.dtype == right.dtype and torch.equal(left, right)
        if isinstance(left, np.ndarray):
            return left.dtype == right.dtype and np.array_equal(left, right)
        if isinstance(left, dict):
            return left.keys() == right.keys() and all(equal(left[k], right[k]) for k in left)
        if isinstance(left, (tuple, list)):
            return len(left) == len(right) and all(equal(a, b) for a, b in zip(left, right))
        return left == right
    file = Path(file)
    if file.exists():
        existing = torch.load(file, map_location='cpu', weights_only=False)
        if not equal(existing, checkpoint):
            raise ValueError('Existing continuation differs from the selected complete checkpoint')
    else:
        save(file, checkpoint)


def learning_identity(checkpoint):
    """Hash tensors and nested optimizer/RNG state, excluding reward/config."""
    import torch
    out = hashlib.sha256()
    def visit(value):
        if isinstance(value, torch.Tensor):
            out.update(str((value.dtype, tuple(value.shape))).encode())
            out.update(value.detach().cpu().contiguous().numpy().tobytes())
        elif isinstance(value, dict):
            for k in sorted(value, key=str):
                out.update(str(k).encode()); visit(value[k])
        elif isinstance(value, (list, tuple)):
            for item in value: visit(item)
        elif hasattr(value, 'tobytes'):
            out.update(value.tobytes())
        else:
            out.update(repr(value).encode())
    for key in ('agent', 'optimizer', 'embeddings', 'torch_rng', 'cuda_rng', 'python_rng', 'numpy_rng'):
        out.update(key.encode()); visit(checkpoint.get(key))
    return out.hexdigest()


def matched_promotion(cfg, output, update, branch, *, promoted):
    """Record this branch's promotion, or the rival promotion that ends it at a matched update.

    Branches are single-rank processes under the same comparison folder. A branch
    that promotes at update U writes promotions/L<level>.json; a rival that has not
    promoted stops at its first boundary at or after U. Selection is unchanged: the
    earliest promotion at a matched PPO update still wins. Records are read by
    explicit path, since shared-filesystem directory listings can lag behind new files.
    """
    from .multilevel_feedback import EARLY_STOP
    if (cfg.get('agent_runtime', {}).get('multilevel') or {}).get('early_stop') != EARLY_STOP or not branch.get('level'):
        return None
    folder = Path(output).parent/'promotions'
    if promoted:
        folder.mkdir(exist_ok=True)
        write(folder/f"L{branch['level']}.json", {'level': branch['level'], 'update': update})
        return None
    rivals = [read(folder/f'L{level}.json') for level in range(1, 5)
              if level != branch['level'] and (folder/f'L{level}.json').is_file()]
    rivals = [r for r in rivals if r['update'] <= update]
    return min(rivals, key=lambda r: (r['update'], r['level'])) if rivals else None


def boundary_handoff(cfg, output, update, rank):
    """All ranks return the same stop decision after the committed boundary."""
    from .train import publish_status
    from . import course_origin
    branch = cfg.get('_agent_branch')
    if branch:
        decision = read(output/'curriculum'/f'update_{update:06d}.json')
        promoted = decision['action'] in ('promote', 'increase_distance', 'mastered')
        recovery_due = bool(course_origin.options(cfg) and decision['state'].get('recovery_required'))
        stop_promotion = promoted and (branch.get('kind') != 'curriculum' or decision['action'] != 'promote')
        rival = matched_promotion(cfg, output, update, branch, promoted=stop_promotion)
        if stop_promotion or recovery_due or rival or update >= cfg['updates']:
            if rank == 0:
                write(output/'branch_complete.json', {'update': update, 'promoted': promoted,
                    'stopped_after_matched_promotion': rival,
                    'action': decision['action'], 'start_update': branch['start_update'],
                    'recovery_required': recovery_due,
                    **({'recovery_reason': decision['state'].get('recovery_reason')} if recovery_due else {}),
                    'learning_origin_update': branch.get('learning_origin_update', branch['start_update']),
                    'ppo_updates': update-branch['start_update'], 'checkpoint': ref(output/'latest.pt'),
                    'evaluation': ref(output/'evaluations'/f'update_{update:06d}'/'report.json'),
                    'new_reward_proposals': 0, 'policy_selection_performed': False})
                publish_status(cfg, status='branch_completed', last_logged_update=update)
            return True
        return False
    if not options(cfg):
        return False
    report = output/'feedback'/f'update_{update:06d}'/'report.json'
    comparison_ready = report.exists() and read(report).get('status') == 'comparison_ready'
    recovery_due = reseed = False
    if course_origin.options(cfg):
        decision = read(output/'curriculum'/f'update_{update:06d}.json')
        from .curriculum import Coordinator
        recovery_due = Coordinator(cfg, decision['state']).state['recovery_required']
        reseed = bool(decision.get('reseed_branches_pending')) and not comparison_ready
    if comparison_ready or recovery_due:
        suffix = '_reseed_v1' if reseed else ('_course_entry_v1' if course_origin.options(cfg) else '')
        folder = output/'comparisons'/f'update_{update:06d}{suffix}'
        if (folder/'commit.json').exists():
            return False
        if rank == 0:
            parent = copy_file(output/'latest.pt', folder/'parent_checkpoint.pt')
            method = cfg['agent_runtime'].get('method_revision')
            config_file = output/'method_revisions'/method/'config.json' if method else output/'config.json'
            request = {'schema': 'cadre.multilevel_comparison.v1', 'update': update,
                'kind': 'reseed_comparison' if reseed else 'reward_comparison' if comparison_ready else 'course_entry_recovery',
                'report': ref(report) if report.exists() else None,
                'parent_checkpoint': parent, 'config': ref(config_file),
                'policy': options(cfg), 'source_snapshot': ref(cfg['agent_runtime'].get('method_snapshot', output/'source_snapshot.json'))}
            if course_origin.options(cfg):
                import torch
                saved = torch.load(output/'latest.pt', map_location='cpu', weights_only=False)
                request['course_entry_anchor'] = course_origin.pin_anchor(cfg, saved)
                request['recovery_policy'] = course_origin.options(cfg)
            if reseed:
                from .stall_reseed import branch_seeds, branch_policy
                request.update(seeds=branch_seeds(cfg, output, update), stall_response=branch_policy(cfg))
            write(folder/'request.json', request)
            publish_status(cfg, status='comparison_pending', pending_comparison=str(folder/'request.json'),
                           last_logged_update=update)
        return True
    return False


def prepare_branch(cfg, request, candidate, folder, cap_update):
    import torch
    from .curriculum import Coordinator
    root = Path(cfg['output'])
    source = verify_ref(request['parent_checkpoint'], root)
    parent = torch.load(source, map_location='cpu', weights_only=False)
    if parent['update'] != request['update'] or parent['descriptor_hash'] != candidate['parent_descriptor_hash']:
        raise ValueError('Candidate and comparison checkpoint have different parents')
    from .agent_feedback import verify_activation
    activation_cfg = copy.deepcopy(cfg)
    activation_cfg['_agent_diagnosis'] = read(candidate['agent_context'])['diagnosis_request']
    verify_activation(activation_cfg, root, parent['update'], candidate, parent['descriptors'])
    from . import course_origin
    learning_parent = (course_origin.restored(cfg, parent, request['course_entry_anchor'])
                       if request.get('course_entry_anchor') else parent)
    start_update = request.get('trial_start_update', parent['update'])
    if type(start_update) is not int or start_update < parent['update'] or cap_update <= start_update:
        raise ValueError('Invalid retry training clock or trial cap')
    if start_update != parent['update']:
        learning_parent = copy.deepcopy(learning_parent)
        learning_parent['update'] = start_update
        learning_parent['curriculum'].update(last_review_update=start_update, last_boundary_completed_update=start_update)
        learning_parent['curriculum']['course_origin']['global_start_update'] = start_update
        learning_parent['curriculum']['learner_entry_update'] = start_update
    folder.mkdir(parents=True, exist_ok=True)
    configuration = copy.deepcopy(cfg)
    configuration['output'] = str(folder)
    configuration['updates'] = cap_update
    comparison = options(cfg)
    from .parallel_trials import branch_topology
    device = comparison['parallel']['device_groups'][candidate['level']-1][0]
    configuration['device'] = 'cuda:' + device
    configuration['expected_world_size'], configuration['envs_per_task'] = branch_topology(cfg)
    # Keep the declared scheduler valid; train.py suppresses Agent calls while
    # _agent_branch is set and preserves pending diagnosis counters.
    configuration['agent_runtime'].update(run_root=str(folder),
        source_root=cfg['agent_runtime'].get('source_root', str(root/'runtime/source')))
    # Branch metadata belongs to its own namespace while using the admitted
    # parent's source. Main-run revision metadata cannot be written by a branch.
    for key in ('method_revision', 'method_manifest_path', 'resolved_config_path',
                'feedback_method_attempt', 'method_snapshot'):
        configuration['agent_runtime'].pop(key, None)
    configuration['_agent_branch'] = {'schema': 'cadre.matched_branch.v1',
        'level': candidate['level'], 'start_update': start_update,
        'parent_checkpoint': request['parent_checkpoint'], 'root_run': str(root),
        'candidate': ref(candidate['descriptors']), 'admission': ref(Path(candidate['artifact_dir'])/'admission_receipt.json'),
        'max_trial_updates': cfg['feedback']['trial_updates'],
        'learning_state_sha256': learning_identity(learning_parent),
        'feedback_during_trial': 'defer_requests_without_mutating_the_candidate',
        'physical_reset': 'fresh_episodes; simulator state is not checkpointed'}
    if request.get('course_entry_anchor'):
        configuration['_agent_branch'].update(
            course_entry_anchor=request['course_entry_anchor'],
            learning_origin_update=learning_parent['curriculum']['course_origin']['learning_origin_update'],
            diagnosis_evidence_update=parent['update'],
            nonpromotion_stop='five_valid_evaluations', clocks='global IDs continue; learning state restored')
    from .parallel_trials import topology_transition
    transition = topology_transition(cfg, configuration)
    configuration['_agent_branch']['execution'] = {
        'mode': comparison['execution'], 'device': configuration['device'],
        'expected_world_size': configuration['expected_world_size'],
        'envs_per_task': configuration['envs_per_task'],
        'global_samples_per_task_update': configuration['expected_world_size']
            * configuration['envs_per_task'] * configuration['rollout_steps'],
        'parent_topology_preserved': not transition['topology_changed'],
        'topology_transition': transition,
        'stop': 'own_fixed_promotion_or_frozen_budget',
        'winner': 'earliest_ppo_update_not_wall_clock_completion'}
    write(folder/'config.json', configuration)
    receipt = read(verify_ref(configuration['_agent_branch']['admission'], root))
    descriptor_file = verify_ref(configuration['_agent_branch']['candidate'], root)
    descriptors = read(descriptor_file)
    if (receipt['status'] != 'trial_permitted' or receipt['candidate_hash'] != digest(descriptors)
            or receipt['parent_hash'] != parent['descriptor_hash']):
        raise ValueError('Branch candidate lacks matching independent admission')
    start = copy.deepcopy(learning_parent)
    start.update(config=configuration, descriptors=descriptors, descriptor_hash=digest(descriptors))
    coordinator = Coordinator(configuration, start['curriculum'])
    coordinator.reward_activated(digest(descriptors), start['update'])
    # The main diagnosis completed before handoff; no candidate has a prior trial.
    coordinator.state['trial'] = None
    start['curriculum'] = coordinator.state_dict()
    if learning_identity(start) != configuration['_agent_branch']['learning_state_sha256']:
        raise ValueError('Branch initialization changed policy, optimizer or saved random streams')
    if not (folder/'start.pt').exists():
        save(folder/'start.pt', start)
    write(folder/'branch_initialization.json', {'configuration': ref(folder/'config.json'),
        'checkpoint': ref(folder/'start.pt'), **configuration['_agent_branch'],
        'candidate_hash': digest(descriptors), 'memory_inherited': False,
        'course_state_preserved_except_reward_activation': not bool(request.get('course_entry_anchor'))})
    return configuration


def verify_branch(cfg, resume, saved):
    root = Path(cfg['_agent_branch']['root_run'])
    folder = Path(cfg['output'])
    if folder.resolve() != folder or not folder.is_relative_to(root/'comparisons'):
        raise ValueError('Comparison branch must stay inside its explicitly selected run')
    receipt = read(folder/'branch_initialization.json')
    verify_ref(receipt['configuration'], root)
    verify_ref(receipt['parent_checkpoint'], root)
    if (folder/'branch_continuation.json').is_file():
        # An interrupted branch of the same admitted candidate, resumed from its own recorded state.
        continuation = read(folder/'branch_continuation.json')
        verify_ref(receipt['candidate'], root)
        verify_ref(receipt['admission'], root)
        if (Path(resume) != folder/'continuation.pt' or sha(resume) != continuation['checkpoint']['sha256']
                or saved['descriptor_hash'] != receipt['candidate_hash']
                or continuation['start_learning_state_sha256'] != receipt['learning_state_sha256']
                or learning_identity(saved) != continuation['learning_state_sha256']):
            raise ValueError('A continued branch must resume its recorded interrupted state')
        return
    if receipt.get('course_entry_anchor'):
        from .course_origin import load_anchor
        anchor, _ = load_anchor({**cfg, 'output': str(root)}, receipt['course_entry_anchor'], saved)
        if learning_identity(anchor) != learning_identity(saved):
            raise ValueError('Branch did not restore its certified course-entry learning state')
    if cfg['_agent_branch'].get('unchanged_reward_control'):
        import torch
        parent = torch.load(verify_ref(receipt['parent_checkpoint'], root), map_location='cpu', weights_only=False)
        if (receipt.get('unchanged_reward_control') is not True
                or Path(resume) != folder/'start.pt' or sha(resume) != receipt['checkpoint']['sha256']
                or saved['descriptors'] != parent['descriptors']
                or saved['descriptor_hash'] != parent['descriptor_hash']
                or learning_identity(saved) != receipt['learning_state_sha256']):
            raise ValueError('Unchanged-reward control differs from its frozen parent')
        return
    verify_ref(receipt['candidate'], root)
    verify_ref(receipt['admission'], root)
    if Path(resume) != folder/'start.pt' or sha(resume) != receipt['checkpoint']['sha256']:
        raise ValueError('A branch must start from its exact admitted matched checkpoint')
    if saved['descriptor_hash'] != receipt['candidate_hash'] or learning_identity(saved) != receipt['learning_state_sha256']:
        raise ValueError('Matched branch reward or learning state changed')


CONTINUED = ('evaluations', 'curriculum', 'checkpoints', 'successes', 'rank_00', 'tensorboard')


def continue_branch(cfg, folder, item):
    """Continue an interrupted branch of the same admitted candidate from its own latest checkpoint.

    The earlier branch stays unchanged: its evaluations, course decisions and checkpoints are
    copied, and training resumes after its last completed boundary with fresh physical episodes.
    """
    import torch
    root = Path(cfg['output'])
    record = folder/'branch_continuation.json'
    if record.is_file():
        continuation = read(record)
        if sha(folder/'continuation.pt') != continuation['checkpoint']['sha256']:
            raise ValueError('Continued branch checkpoint changed')
        return folder/'continuation.pt'
    previous = Path(item['branch'])
    if (previous.resolve() != previous or not previous.is_relative_to(root/'comparisons')
            or previous.parent == folder.parent or previous.name != folder.name):
        raise ValueError('Only the same level of an earlier comparison of this run can be continued')
    if (previous/'branch_complete.json').exists() or (previous/'branch_rejected.json').exists():
        raise ValueError('Only an interrupted branch can be continued')
    source = verify_ref(item['checkpoint'], root)
    if source.parent != previous:
        raise ValueError('A continued branch resumes its own checkpoint')
    receipt = read(folder/'branch_initialization.json')
    old_start = torch.load(previous/'start.pt', map_location='cpu', weights_only=False)
    if (learning_identity(old_start) != receipt['learning_state_sha256']
            or old_start['descriptor_hash'] != receipt['candidate_hash']):
        raise ValueError('The interrupted branch did not start from this admitted matched state')
    saved = torch.load(source, map_location='cpu', weights_only=False)
    configuration = read(folder/'config.json')
    boundary = saved['curriculum']['last_boundary_completed_update']
    if (saved['descriptor_hash'] != receipt['candidate_hash']
            or not receipt['start_update'] < boundary <= saved['update'] < configuration['updates']):
        raise ValueError('The interrupted branch state lies outside its matched trial')
    identity = learning_identity(saved)
    copied = []
    for name in CONTINUED:
        if (previous/name).is_dir():
            shutil.copytree(previous/name, folder/name)
            copied.append(name)
    for log in sorted(previous.glob('eval_*.log')):
        shutil.copyfile(log, folder/log.name)
        copied.append(log.name)
    for report in (folder/'evaluations').glob('update_*/report.json'):
        if read(report)['update'] > boundary:
            raise ValueError('An evaluation after the last completed boundary cannot be continued')
    saved['config'] = configuration
    save(folder/'continuation.pt', saved)
    if learning_identity(saved) != identity:
        raise ValueError('Continuation changed learning state')
    write(record, {'schema': 'cadre.branch_continuation.v1', 'previous_branch': str(previous),
        'previous_start': ref(previous/'start.pt'), 'source_checkpoint': ref(source),
        'checkpoint': ref(folder/'continuation.pt'), 'update': saved['update'],
        'last_completed_boundary': boundary, 'start_learning_state_sha256': receipt['learning_state_sha256'],
        'learning_state_sha256': identity, 'copied': copied,
        'physical_reset': 'fresh episodes after the interrupted update; no evaluation is repeated or dropped'})
    return folder/'continuation.pt'


def branch_samples_per_update(cfg):
    """Each branch keeps the main learner topology."""
    from .parallel_trials import branch_topology
    world, environments = branch_topology(cfg)
    return world*environments*cfg['rollout_steps']


def summarize_branch(root, candidate, baseline, min_episodes):
    from .retention_policy import selection_view, compatible
    baseline = selection_view(baseline)
    branch_cfg = read(root/'config.json')
    completion = root/'branch_complete.json'
    if not completion.is_file() and (root/'branch_rejected.json').is_file():
        completion = root/'branch_rejected.json'
    completed = read(completion)
    start, end = completed['start_update'], completed['update']
    reports = []
    for f in sorted((root/'evaluations').glob('update_*/report.json')):
        report = read(f)
        if start < report['update'] <= end:
            if report['descriptor_hash'] != candidate['descriptor_hash']:
                raise ValueError('A branch changed its candidate during the comparison')
            course = selection_view(report['curriculum'])
            compatible(course, baseline)
            report = {**report, 'curriculum': course}
            for key in ('course', 'course_index', 'course_started_update', 'reference_descriptor_hash',
                        'evaluation_protocol_hash', 'reset'):
                if course[key] != baseline[key]:
                    raise ValueError('Comparison crossed its frozen source course/reset context')
            for cohort in ('tasks', 'original_tasks'):
                if len(course[cohort]) != len(baseline[cohort]):
                    raise ValueError('Branch evaluation task coverage differs')
                for task, initial in zip(course[cohort], baseline[cohort]):
                    if task['task_id'] != initial['task_id'] or task['episode_count'] < min_episodes:
                        raise ValueError('Insufficient branch evaluation coverage')
                    for name, rate in task['success_rates'].items():
                        n, count = task['episode_count'], task['success_counts'][name]
                        if type(count) is not int or not 0 <= count <= n or abs(count/n-rate) > 1e-7:
                            raise ValueError('Invalid branch success counts')
            reports.append((report, ref(f)))
    if not reports or reports[-1][0]['update'] != end:
        raise ValueError('Comparison deadline has no complete fixed evaluation')
    if completed['promoted']:
        # Promotion is certified by fixed-reference evaluations, not a status label: the course
        # target or native task success at the promotion rate (curriculum.Coordinator._evaluation_row).
        need = branch_cfg['curriculum'].get('consecutive_evaluations', 2)
        rate = branch_cfg['curriculum']['promotion_rate']
        if len(reports) < need or not all(all(max(t['success_rates'][baseline['target']],
                                                  t['success_rates'].get('native_success', 0.)) >= rate
            for t in r['curriculum']['tasks']) for r, _ in reports[-need:]):
            raise ValueError('Promotion has no fixed-reference evidence')
    elif len(reports) < 3 and end-start >= branch_cfg['_agent_branch']['max_trial_updates']:
        raise ValueError('An unpromoted comparison needs at least three valid evaluation checkpoints')
    window = reports[-need:] if completed['promoted'] else reports[-3:]
    rates = {}
    for cohort in ('tasks', 'original_tasks'):
        rates[cohort] = {t['task_id']: {key: sum(r['curriculum'][cohort][i]['success_rates'][key]
            for r, _ in window)/len(window) for key in t['success_rates']}
            for i, t in enumerate(baseline[cohort])}
    target = baseline['target']
    delta = min(rates['tasks'][t['task_id']][target]-t['success_rates'][target] for t in baseline['tasks'])
    from .retention_policy import summarize_retention
    retention = summarize_retention(rates, baseline, promoted=completed['promoted'])
    return {'level': candidate['level'], 'selection_eligible': not completed.get('recovery_required', False),
        'recovery_required': completed.get('recovery_required', False),
        **({'recovery_reason': completed['recovery_reason']} if completed.get('recovery_reason') else {}),
        'learning_origin_update': completed.get('learning_origin_update', start),
        'actual_intervention_level': candidate['actual_intervention_level'],
        'descriptor_hash': candidate['descriptor_hash'], 'promoted': completed['promoted'],
        'end_update': end, 'ppo_updates': end-start, 'rates': rates,
        'primary_rate': min(t[target] for t in rates['tasks'].values()),
        'effect_delta': delta, **retention, 'selected_window': [r['update'] for r, _ in window],
        'evaluation_refs': [source for _, source in reports], 'completion_ref': ref(completion),
        'checkpoint': completed['checkpoint']}


def promotion_supersedes_retention(cfg):
    """A promotion of the current course target is not vetoed by earlier course targets."""
    return True


def select(rows, *, min_effect, regression_delta, tie_tolerance, promotion_supersedes_retention=False):
    # Intervention-level escalation never vetoes an empirical winner. Only the
    # explicit new recovery endpoint makes a policy ineligible for continuation.
    recoverable = [r for r in rows if not r.get('recovery_required', False)]
    eligible = [r for r in recoverable if r['retention_delta'] >= -regression_delta-1e-9]
    # Declared courses: a certified promotion of the current target is not
    # vetoed by earlier course targets, which may encode a superseded strategy
    # (where to grasp, an open approach). Retention still breaks ties below.
    promoted = [r for r in (recoverable if promotion_supersedes_retention else eligible) if r['promoted']]
    if promoted:
        earliest = min(r['end_update'] for r in promoted)
        group = [r for r in promoted if r['end_update'] == earliest]
        best = max(r['primary_rate'] for r in group)
        group = [r for r in group if best-r['primary_rate'] <= tie_tolerance+1e-9]
        retention = max(r['retention_delta'] for r in group)
        group = [r for r in group if retention-r['retention_delta'] <= tie_tolerance+1e-9]
        winner = min(group, key=lambda r: r['level'])
        superseded = winner['retention_delta'] < -regression_delta-1e-9
        return winner['level'], ('first_fixed_promotion_superseding_prior_targets' if superseded
                                 else 'first_fixed_promotion')
    eligible = [r for r in eligible if r['effect_delta'] >= min_effect-1e-9
                and r['retention_delta'] >= -regression_delta-1e-9]
    if not eligible:
        return None, 'no_candidate_met_frozen_progress_and_retention_criteria'
    best = max(r['primary_rate'] for r in eligible)
    group = [r for r in eligible if best-r['primary_rate'] <= tie_tolerance+1e-9]
    return min(group, key=lambda r: r['level'])['level'], 'fixed_progress_at_budget_limit'


def verify_stronger_tests(report, rows):
    """Require tested stronger alternatives, independently of the eventual winner."""
    required = bool((report.get('feedback_escalation') or {}).get('active'))
    admitted = {candidate['level']: candidate for candidate in report['admitted_candidates']}
    if len(rows) != len(admitted) or {row['level'] for row in rows} != set(admitted):
        raise ValueError('Every admitted alternative must finish its matched comparison')
    tested = []
    for row in rows:
        candidate = admitted[row['level']]
        if row['descriptor_hash'] != candidate['descriptor_hash'] or row['ppo_updates'] <= 0:
            raise ValueError('Comparison lacks actual training of its admitted candidate')
        actual = candidate.get('actual_intervention_level')
        if type(actual) is not int or actual not in (1, 2, 3) or row.get('actual_intervention_level') != actual:
            raise ValueError('Comparison requires the independently classified learner-effective intervention level')
        if actual >= 2:
            tested.append(row['level'])
    if required and not tested:
        raise ValueError('Escalation requires an actually tested learner-effective stronger alternative')
    return {'required': required, 'minimum_actual_intervention_level': 2,
            'tested_levels': tested, 'verified_executed': True,
            'selection_scope': 'all independently admitted and tested candidates'}


def publish_outcome(cfg, request, report, folder, rows, selected, reason):
    from .stage_skills import record
    record(cfg, folder, "trial-review")
    """Write outcome first, then a prepared continuation; all copies are idempotent."""
    import torch
    root = Path(cfg['output'])
    parent = torch.load(verify_ref(request['parent_checkpoint'], root), map_location='cpu', weights_only=False)
    row = next((r for r in rows if r['level'] == selected), None)
    from .failed_trial_retry import options as retry_options
    regenerate = row is None and bool(retry_options(cfg))
    snapshot = torch.load(verify_ref(row['checkpoint'], root), map_location='cpu', weights_only=False) if row else parent
    if row is None and request.get('course_entry_anchor') and not regenerate:
        from .course_origin import restored
        snapshot = restored(cfg, parent, request['course_entry_anchor'])
        reason += '; restored_certified_course_entry'
    selected_cfg = copy.deepcopy(snapshot['config'])
    snapshot['config'] = copy.deepcopy(cfg)
    if row:
        from .curriculum import Coordinator
        coordinator = Coordinator(cfg, snapshot['curriculum'])
        if coordinator.diagnosis_due():
            # An unpromoted branch can queue diagnosis at +500. It cannot call
            # another Agent during its frozen comparison. Rebind to fresh
            # evidence on the next main evaluation without clearing counters.
            coordinator.state['deferred_feedback'] = {
                'kind': 'comparison_queued_diagnosis',
                'request_id': coordinator.state['diagnosis_request_id'],
                'update': snapshot['update'], 'next_retry_update': snapshot['update']+cfg['eval_every']}
            snapshot['curriculum'] = coordinator.state_dict()
    stronger = verify_stronger_tests(report, rows)
    from .parallel_trials import check_stopped
    check_stopped(root)
    outcome = {'schema': 'cadre.multilevel_result.v1', 'update': request['update'],
        'selection_update': snapshot['update'], 'selected_level': selected, 'reason': reason,
        'stronger_test_receipt': stronger,
        'rows': rows, 'parent_checkpoint': request['parent_checkpoint'],
        'course_entry_anchor': request.get('course_entry_anchor'),
        'continuation_origin': 'regeneration_pending' if regenerate else ('selected_candidate' if row else ('certified_course_entry' if request.get('course_entry_anchor') else 'diagnosis_checkpoint')),
        'parent_descriptor_hash': parent['descriptor_hash'], 'descriptor_hash': snapshot['descriptor_hash'],
        'qualified': len(rows) >= 1, 'outcome': 'improved' if selected is not None else 'no_improvement',
        'total_branch_updates': sum(r['ppo_updates'] for r in rows),
        'retained_branch_updates': snapshot['update']-parent['update'],
        'total_branch_environment_steps': sum(r['ppo_updates'] for r in rows)*branch_samples_per_update(cfg),
        'attribution': 'Single-seed matched-checkpoint candidate comparison; no unchanged-reward branch or generalization claim.',
        'tie_tolerance': options(cfg)['tie_tolerance'],
        'previous_escalation_level': (report.get('feedback_escalation') or {}).get('level', 0)}
    from .parallel_trials import topology_transition
    outcome['execution'] = {'mode': options(cfg)['execution'],
        'receipt': ref(folder/'parallel_execution.json'),
        'continuation_topology_transition': topology_transition(selected_cfg, cfg),
        'budget_policy': 'same_initial_cap_each_stops_at_own_promotion',
        'selection_order': 'ppo_updates_not_wall_clock'}
    if outcome['execution']['continuation_topology_transition']['topology_changed']:
        outcome['attribution'] += (' Candidate and main PPO topologies differ; gains cannot be '
            'attributed to reward alone and transfer to the main topology remains observational.')
    write(folder/'result.json', outcome)
    write(Path(report['comparison_result']), outcome)
    if regenerate:
        record_outcome_memory(cfg, report, outcome, folder/'result.json')
        write(folder/'retry_pending.json', {'result': ref(folder/'result.json'),
            'next_action': 'regenerate_with_failed_trial_memory', 'unchanged_reward_training': False})
        return None
    if row:
        branch = folder/f'L{selected}'
        for category in ('evaluations', 'checkpoints', 'curriculum'):
            source = branch/category
            if not source.exists(): continue
            for file in source.rglob('*'):
                if file.is_symlink(): raise ValueError('Comparison artifacts cannot contain symlinks')
                if file.is_file() and file.name != 'state.json':
                    target = root/category/file.relative_to(source)
                    copy_file(file, target)
        # Immutable reports retain explicit branch source paths inside this run.
        # The selected policy/optimizer and scheduler state travel together.
    from . import course_origin
    if course_origin.options(cfg) and row and row['promoted'] and not snapshot['curriculum'].get('mastered'):
        course_origin.pin_anchor(cfg, snapshot)
    target = folder/'continuation.pt'
    save_continuation(target, snapshot)
    record_outcome_memory(cfg, report, outcome, folder/'result.json')
    # STOP may have arrived during artifact copying or memory finalization.
    check_stopped(root)
    replacement = root/'latest.comparison.tmp'
    shutil.copyfile(target, replacement)
    replacement.replace(root/'latest.pt')
    write(folder/'commit.json', {'result': ref(folder/'result.json'), 'checkpoint': ref(target),
        'update': snapshot['update'], 'descriptor_hash': snapshot['descriptor_hash'],
        'policy_and_optimizer_selected_together': True})
    return target


def record_outcome_memory(cfg, report, outcome, filename):
    from .stage_skills import record
    record(cfg, Path(filename).parent, "memory-maintain")
    from .feedback import completed_feedback_payload, indexed_memory
    root = Path(cfg['output'])
    from .agent_feedback import feedback_round_root
    canonical = feedback_round_root({'_agent_feedback_round': report.get('feedback_round')}, root, report['update'])/'report.json'
    payload = completed_feedback_payload(root, canonical)
    alternatives = []
    for candidate in report['admitted_candidates']:
        proposal = read(candidate['proposal'])
        alternatives.append({'level': candidate['level'], 'reason': proposal['reason'],
            **{k: proposal['trial'][k] for k in ('structural_strategy', 'predicted_transition', 'falsification')}})
        payload['artifact_refs'][f'proposal_L{candidate["level"]}'] = ref(candidate['proposal'])
    payload['summary'] = {'comparison': outcome['reason'], 'selected_level': outcome['selected_level'],
        'alternatives': alternatives,
        'observations': [{k: r[k] for k in ('level', 'promoted', 'end_update', 'primary_rate', 'effect_delta', 'retention_delta')}
                         for r in outcome['rows']], 'total_branch_updates': outcome['total_branch_updates'],
        'selection_update': outcome['selection_update'], 'attribution': outcome['attribution']}
    payload.update(status='comparison_reviewed', decision='selected_candidate' if outcome['selected_level'] else 'keep',
                   descriptor_hash=outcome['descriptor_hash'])
    payload['artifact_refs']['comparison_result'] = ref(filename)
    selected = next((c for c in report['admitted_candidates'] if c['level'] == outcome['selected_level']), None)
    if selected:
        payload['case_revisions'] = read(selected['proposal'])['submission']['case_revisions']
        payload['trial_spec'] = selected['trial_spec']
        payload['trial_status'] = 'reviewed'
    memory = indexed_memory(cfg, root, report['method_hash'])
    memory.record(f'{report["update"]}:completed_comparison:{digest(outcome)}', payload)


def execute_once(root, config_path=None):
    root = Path(root).absolute()
    cfg_file = Path(config_path) if config_path else root/'config.json'
    cfg = read(cfg_file)
    if not options(cfg): raise ValueError('This run has no multilevel comparison policy')
    status = read(root/'status.json')
    filename = Path(status['pending_comparison'])
    request = read(filename)
    if verify_ref(request['config'], root) != cfg_file.absolute():
        raise ValueError('Comparison configuration differs from its requested method')
    verify_ref(request['source_snapshot'], root)
    folder = filename.parent
    if request.get('kind') == 'retry_failed_comparison':
        from .failed_trial_retry import regenerate
        extra = {'round_number':request['diagnosis_round']} if 'diagnosis_round' in request else {}
        if 'maintenance_incident' in request:
            extra['maintenance_incident'] = request['maintenance_incident']
        regenerate(cfg, cfg_file, verify_ref(request['previous_request'], root), **extra)
        return None
    if (folder/'commit.json').exists():
        return verify_ref(read(folder/'commit.json')['checkpoint'], root)
    if request.get('kind') == 'reseed_comparison':
        from .reseed_branches import execute as execute_reseed
        return execute_reseed(cfg, request, folder)
    if request.get('kind') == 'course_entry_recovery':
        return publish_recovery(cfg, request, folder)
    report = read(verify_ref(request['report'], root))
    parent_course = read(Path(report['agent_context']))['fixed_evaluation']
    if request.get('course_entry_anchor'):
        import torch
        from .course_origin import baseline
        parent = torch.load(verify_ref(request['parent_checkpoint'], root), map_location='cpu', weights_only=False)
        parent_course = baseline(cfg, parent, request['course_entry_anchor'], parent_course)
        write(folder/'selection_baseline.json', parent_course)
    limit = request.get('trial_start_update', request['update'])+options(cfg)['max_trial_updates']
    candidates = sorted(report['admitted_candidates'], key=lambda c: c['level'])
    if not candidates:
        raise ValueError('Matched comparison requires an admitted candidate')
    if len({c['level'] for c in candidates}) != len(candidates):
        raise ValueError('Matched comparison has duplicate candidate levels')
    rows = []
    from .parallel_trials import run_parallel, check_stopped
    check_stopped(root)
    jobs = []
    continued = {item['level']: item for item in request.get('continued_branches', [])}
    for candidate in candidates:
        branch = folder/f'L{candidate["level"]}'
        if (branch/'branch_rejected.json').is_file():
            continue  # A rejected candidate is reported, never trained again.
        # Freeze every branch at the same cap before launching any process.
        # Independent promotion stops avoid completion-order races.
        branch_cfg = prepare_branch(cfg, request, candidate, branch, limit)
        job = {'level': candidate['level'], 'folder': branch, 'config': branch_cfg}
        if candidate['level'] in continued:
            job['resume'] = str(continue_branch(cfg, branch, continued[candidate['level']]))
        jobs.append(job)
    if jobs:
        run_parallel(cfg, jobs, folder)
    for candidate in candidates:
        branch = folder/f'L{candidate["level"]}'
        row = summarize_branch(branch, candidate, parent_course, cfg['curriculum']['min_evaluation_episodes'])
        rows.append(row)
        write(branch/'comparison_metrics.json', row)
    selected, reason = select(rows, min_effect=cfg['curriculum']['min_effect_delta'],
        regression_delta=cfg['curriculum']['min_effect_delta'], tie_tolerance=options(cfg)['tie_tolerance'],
        promotion_supersedes_retention=promotion_supersedes_retention(cfg))
    return publish_outcome(cfg, request, report, folder, rows, selected, reason)


def execute(root, config_path=None):
    """Failed comparisons transition directly to generation, never to unchanged PPO."""
    from .failed_trial_retry import regenerate, status
    root = Path(root).absolute()
    cfg_file = Path(config_path) if config_path else root/'config.json'
    cfg = read(cfg_file)
    while True:
        before = Path(read(root/'status.json')['pending_comparison'])
        result = execute_once(root, cfg_file)
        if result is not None:
            status(cfg, 'comparison_completed', completed_comparison=str(Path(result).parent), training_started=False)
            return result
        if read(root/'status.json').get('status') == 'completed_early_stop':
            return None
        current = Path(read(root/'status.json')['pending_comparison'])
        if current == before:
            regenerate(cfg, cfg_file, current)
            # An exhausted reward-retry budget ends the run there (completed_early_stop, no pending comparison).
            if read(root/'status.json').get('status') == 'completed_early_stop':
                return None


def request_unchanged_reward(cfg, request, update, parent, report_file, name):
    """No candidate was admitted: training resumes from the course-entry anchor with its unchanged reward."""
    from .failed_trial_retry import status
    root = Path(cfg['output'])
    folder = root/'comparisons'/name
    folder.mkdir(parents=True, exist_ok=True)
    save(folder/'parent_checkpoint.pt', parent)
    new = {'schema': 'cadre.multilevel_comparison.v1', 'update': update, 'kind': 'course_entry_recovery',
        'report': ref(report_file), 'parent_checkpoint': ref(folder/'parent_checkpoint.pt'),
        'config': request['config'], 'policy': options(cfg), 'source_snapshot': request['source_snapshot'],
        'course_entry_anchor': request['course_entry_anchor'], 'recovery_policy': request['recovery_policy']}
    write(folder/'request.json', new)
    status(cfg, 'comparison_pending', pending_comparison=str(folder/'request.json'),
           source_update=update, training_started=False)
    return folder/'request.json'


def publish_recovery(cfg, request, folder):
    """Keep/rejection/unavailability never permits another degraded-policy update."""
    import torch
    from .course_origin import restored
    from .parallel_trials import check_stopped
    root = Path(cfg['output'])
    check_stopped(root)
    parent = torch.load(verify_ref(request['parent_checkpoint'], root), map_location='cpu', weights_only=False)
    snapshot = restored(cfg, parent, request['course_entry_anchor'])
    target = folder/'continuation.pt'
    save_continuation(target, snapshot)
    write(folder/'result.json', {'schema': 'cadre.course_entry_recovery.v1',
        'update': parent['update'], 'origin': snapshot['curriculum']['course_origin'],
        'feedback': request.get('report'), 'reward': snapshot['descriptor_hash'],
        'reason': 'Five valid non-advancing evaluations; restore even without a reward proposal.',
        'stall_reseed': snapshot.get('reseed'),
        'learning_state_sha256': learning_identity(snapshot)})
    check_stopped(root)
    copy_file(target, folder/'committed_checkpoint.pt')
    replacement = root/'latest.recovery.tmp'
    shutil.copyfile(target, replacement)
    replacement.replace(root/'latest.pt')
    write(folder/'commit.json', {'result': ref(folder/'result.json'), 'checkpoint': ref(target),
        'update': snapshot['update'], 'descriptor_hash': snapshot['descriptor_hash'],
        'policy_and_optimizer_selected_together': True})
    return target


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--config', type=Path)
    args = parser.parse_args()
    result = execute(args.run, args.config)
    print(json.dumps({'continuation': str(result)}))


if __name__ == '__main__':
    main()
