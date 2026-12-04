"""Regenerate rewards after a completed unsuccessful comparison, before PPO resumes."""
from __future__ import annotations

import copy
from pathlib import Path

from .config import read, digest, ensure_frozen_method
from . import branch_trials as branches
from . import agent_feedback as hf


POLICY = 'failed_trials_regenerate_v1'


def options(cfg):
    value = cfg.get('agent_runtime', {}).get('failed_trial_retry')
    if value is None:
        return None
    # max_rounds None: no round cap; regeneration continues while a complete trial fits in the update budget.
    rounds = value.get('max_rounds', KeyError)
    if value.get('policy_id') != POLICY or (rounds is not None and (type(rounds) is not int or not 2 <= rounds <= 10)):
        raise ValueError('Failed-trial regeneration needs no round cap or a finite 2..10 round budget')
    if type(value.get('first_round', 1)) is not int or value.get('first_round', 1) < 1:
        raise ValueError('Invalid first round for the versioned reward scope')
    return value


def status(cfg, name, **fields):
    root = Path(cfg['output'])
    old = read(root/'status.json') if (root/'status.json').exists() else {}
    hf.write(root/'status.json', {**old, 'status': name, **fields})


def finish_early(cfg, parent, coordinator, update):
    """End the run from a comparison: the best evaluated checkpoint is the result."""
    root = Path(cfg['output'])
    stop = coordinator.state['early_stop']
    parent = {**parent, 'curriculum': coordinator.state_dict(), 'config': cfg}
    branches.save(root/'latest.pt', parent)
    best = root/stop['best_checkpoint']
    record = {**stop, 'stopped_at_update': update, 'best_checkpoint_path': str(best),
              'best_checkpoint_exists': best.is_file(),
              'note': 'Run final_test on best_checkpoint; environment steps after best_update are counted as used.'}
    hf.write(root/'early_stop.json', record)
    status(cfg, 'completed_early_stop', early_stop=record, pending_comparison=None, training_started=False)
    return None


def bind_recovery_scope(state, policy, round_number):
    """Bind the recovery scope to a round without erasing earlier recovery counts."""
    first = policy.get('first_round', 1)
    previous = state.get('reward_scope_first_round', 1)
    if (first < previous or round_number < first
            or (policy['max_rounds'] is not None and round_number >= first + policy['max_rounds'])):
        raise ValueError('Reward recovery round is outside its frozen scope')
    if first != previous:
        state.setdefault('reward_scope_recovery_history', []).append({
            'first_round': previous,
            'last_absolute_round': state.get('reward_scope_absolute_round', first-1),
            'course_recovery_count': state.get('course_recovery_count', 0),
            'reason': 'explicit_versioned_reward_scope_change'})
        state['course_recovery_count'] = 0
    state['reward_scope_first_round'] = first
    state['reward_scope_absolute_round'] = round_number
    # Restoration below consumes the current trial. Historical absolute round
    # numbers identify artifacts; only attempts in this scope spend its budget.
    state['course_recovery_count'] = max(state.get('course_recovery_count', 0), round_number-first)


def collect(cfg, request_file):
    """Verify every admitted trial and retain both unfavorable and partial-positive results."""
    root = Path(cfg['output'])
    request_file = Path(request_file)
    request = read(branches.verify_ref(branches.ref(request_file), root))
    result_file = request_file.parent/'result.json'
    result = read(result_file)
    if (not result.get('qualified') or result.get('selected_level') is not None
            or result.get('parent_checkpoint') != request['parent_checkpoint']
            or result.get('update') != request['update'] or not request.get('course_entry_anchor')):
        raise ValueError('Regeneration requires completed unselected trials with a certified course entry')
    report_file = branches.verify_ref(request['report'], root)
    report = read(report_file)
    candidates = {c['level']: c for c in report['admitted_candidates']}
    rows = result['rows']
    if not rows or {r['level'] for r in rows} != set(candidates) or len(rows) != len(candidates):
        raise ValueError('Failed comparison must account for every admitted candidate exactly once')
    refs = [branches.ref(request_file), branches.ref(result_file), request['report'], request['parent_checkpoint'],
            request['course_entry_anchor']]
    trials = []
    for row in rows:
        candidate = candidates[row['level']]
        completion = read(branches.verify_ref(row['completion_ref'], root))
        branches.verify_ref(row['checkpoint'], root)
        if (row['descriptor_hash'] != candidate['descriptor_hash'] or row['ppo_updates'] <= 0
                or completion.get('update') != row['end_update']):
            raise ValueError('Failed-trial record differs from the executed admitted candidate')
        for selected in row['evaluation_refs']:
            branches.verify_ref(selected, root)
        proposal_ref = branches.ref(candidate['proposal'])
        proposal = read(branches.verify_ref(proposal_ref, root))
        trial = proposal['trial']
        from .multilevel_feedback import effective_graph
        descriptors_ref = branches.ref(candidate['descriptors'])
        descriptors = read(branches.verify_ref(descriptors_ref, root))
        if digest(descriptors) != candidate['descriptor_hash']:
            raise ValueError('Executed reward implementation differs from the admitted candidate')
        graph_hash = digest(effective_graph(descriptors, read(candidate['agent_context'])['current_course']))
        refs.append(descriptors_ref)
        refs.extend([proposal_ref, row['completion_ref'], row['checkpoint'], *row['evaluation_refs']])
        actual_budget = row['ppo_updates']
        # A scheduler stop before the proposed cap is not proof of falsification at that cap.
        full_budget = actual_budget >= trial['max_updates']
        failures = []
        if row.get('recovery_reason') == 'post_promotion_regression':
            failures.append('The previous course target collapsed right after promotion; recovery endpoint reached.')
        elif row.get('recovery_reason') == 'nonfinite_simulator_state':
            failures.append('Training reached a non-finite simulator state; the candidate was rejected at its last fixed evaluation.')
        elif row.get('recovery_required'):
            failures.append('Five valid evaluations without course advancement; recovery endpoint reached.')
        if row['effect_delta'] < cfg['curriculum']['min_effect_delta']:
            failures.append('Fixed target improvement is below the selection threshold.')
        if row['retention_delta'] < -cfg['curriculum']['min_effect_delta']:
            failures.append('Required prior-skill retention is below the frozen selection limit.')
        trials.append({'level': row['level'], 'descriptor_hash': row['descriptor_hash'],
            'effective_graph_hash': graph_hash,
            'parent_descriptor_hash': result['parent_descriptor_hash'],
            'source_escalation_level': result.get('previous_escalation_level', 0),
            'outcome': 'no_improvement' if full_budget else 'stopped_without_selection',
            'prediction': trial['predicted_transition'], 'mechanism': trial['structural_strategy'],
            'changed_paths': trial['changed_paths'], 'competing_explanation': trial['competing_explanation'],
            'falsification': trial['falsification'], 'failure_reasons': failures,
            'target': trial['primary_metric'], 'candidate_updates': actual_budget,
            'candidate_end_update': row['end_update'], 'matched_updates': actual_budget,
            'declared_max_updates': trial['max_updates'], 'full_declared_budget_completed': full_budget,
            'primary_rate': row['primary_rate'], 'effect_delta': row['effect_delta'],
            'retention_delta': row['retention_delta'], 'rates': row['rates'], 'promoted': row['promoted'],
            'selected_updates': row['selected_window'], 'evidence_design': 'matched_course_entry_candidates_no_new_control',
            'proposal_ref': proposal_ref, 'evaluation_refs': row['evaluation_refs']})
    previous = request.get('retry_experience')
    if previous:
        earlier = read(branches.verify_ref(previous, root))
        if earlier['parent_descriptor_hash'] != result['parent_descriptor_hash']:
            raise ValueError('Reward retry experience belongs to another reward parent')
        trials = earlier['trials'] + trials
        refs = earlier['source_refs'] + refs
    refs = list({r['path']: r for r in refs}.values())
    for selected in refs:
        branches.verify_ref(selected, root)
    return {'schema': 'cadre.failed_trial_experience.v1', 'parent_descriptor_hash': result['parent_descriptor_hash'],
        'trials': trials, 'source_refs': refs, 'source_report': request['report'],
        'course_entry_anchor': request['course_entry_anchor'],
        'conclusion_limit': 'These implementations were not selected under the recorded budget and reset/evaluation context. '
            'Partial gains and uncovered conditions remain visible; this does not disprove an entire strategy.'}


def memory_summary(trials):
    """Keep physical predictions/outcomes in context; complete implementations stay in source artifacts."""
    keys = ('level', 'outcome', 'prediction', 'competing_explanation', 'falsification', 'failure_reasons',
            'target', 'candidate_updates', 'declared_max_updates', 'full_declared_budget_completed',
            'primary_rate', 'effect_delta', 'retention_delta', 'rates', 'promoted', 'evidence_design')
    return [{key: t[key] for key in keys} for t in trials]


# Earlier rounds' trials in the memory record, newest first kept; outcome fields only.
MEMORY_EARLIER_TRIALS = 24
OUTCOME_KEYS = ('level', 'outcome', 'target', 'candidate_updates', 'primary_rate', 'effect_delta',
                'retention_delta', 'promoted')


def memory_trials(experience, latest=None):
    """Bounded memory record of the reviewed trials. Rounds are uncapped and each adds trials, so a complete
    list would outgrow the independent memory budget: the latest comparison's `latest` trials (collect appends
    them last) stay complete, earlier rounds keep their measured outcome. Every complete record stays in the
    failed-trial experience artifact, and the regeneration call receives all of them (`_retry_experience`)."""
    trials = experience['trials']
    cut = len(trials) - (len(trials) if latest is None else min(latest, len(trials)))
    earlier = trials[:cut][-MEMORY_EARLIER_TRIALS:]
    return {'reviewed_trials': [{key: t[key] for key in OUTCOME_KEYS} for t in earlier] + memory_summary(trials[cut:]),
            'earlier_trials_omitted': cut - len(earlier),
            'trial_detail': 'latest round complete; earlier rounds by measured outcome; '
                            'complete records in failed_trial_experience'}


def retry_trials(trials):
    """Reviewed trials for the regeneration context: the memory summary plus the identities that
    feedback_escalation.build_context reads. Hashes identify candidates; they carry no implementation."""
    identities = ('descriptor_hash', 'parent_descriptor_hash', 'effective_graph_hash',
                  'source_escalation_level', 'matched_updates')
    return [{**summary, **{key: trial[key] for key in identities}}
            for summary, trial in zip(memory_summary(trials), trials)]


def seed_memory(cfg, experience, filename, parent, latest=None):
    from .feedback import indexed_memory, completed_feedback_payload, retrieve_memory_context
    root = Path(cfg['output'])
    method = ensure_frozen_method(cfg, root)
    payload = completed_feedback_payload(root, branches.verify_ref(experience['source_report'], root))
    payload.update(registry_hash=method, status='reward_trials_reviewed', decision='regenerate_rewards',
        descriptor_hash=experience['parent_descriptor_hash'])
    payload['artifact_refs']['failed_trial_experience'] = branches.ref(filename)
    payload['summary'] = {'comparison': 'No candidate selected; regenerate before any further PPO updates.',
        'selected_level': None, **memory_trials(experience, latest),
        'attribution': experience['conclusion_limit']}
    memory = indexed_memory(cfg, root, method)
    memory.record('failed_trial_retry:'+digest({'experience': experience, 'method': method}), payload)
    budget_options = cfg['agent_runtime']['memory']
    budget = budget_options.get('token_budget', budget_options.get('text_token_budget', 8000))
    retrieved = retrieve_memory_context(memory, parent, budget,
        preferred_token_budget=budget_options.get('preferred_token_budget', budget))
    entries = [e for context in retrieved.values() for e in context['entries']]
    if not any(e.get('decision') == 'regenerate_rewards' for e in entries):
        raise ValueError('Required failed-trial experience was not retrieved before regeneration')
    destination = filename.parent
    attempt = cfg.get('agent_runtime', {}).get('feedback_method_attempt')
    if attempt:
        # A repaired method retrieves the same evidence under a new registry;
        # keep the earlier method's receipt immutable.
        destination = hf.feedback_destination(cfg, root, payload['update'])
    receipt = destination/'required_memory_delivery.json'
    hf.write(receipt, retrieved, immutable=True)
    return receipt


# Branch carry-overs (a continued or rejected branch) belong to the one comparison that recorded them.
COMPARISON_ONLY = ('continued_branches', 'rejected_candidates')


def next_request(request, **fields):
    """The next round's comparison request: the previous request's context without its branch carry-overs."""
    new = {key: value for key, value in request.items() if key not in COMPARISON_ONLY}
    new.update(fields)
    return new


def regenerate(cfg, config_file, previous_request, *, round_number=None, maintenance_incident=None):
    """No simulator work between the comparison review and this new Agent call."""
    import torch
    from .curriculum import Coordinator
    from .feedback import run_feedback
    from .parallel_trials import check_stopped
    root = Path(cfg['output'])
    check_stopped(root)
    previous_request = Path(previous_request)
    request = read(previous_request)
    if maintenance_incident is not None and (not isinstance(maintenance_incident, str) or not maintenance_incident):
        raise ValueError('Invalid maintenance incident identity')
    minimum_round = request.get('reward_round', 1) + 1
    if round_number is None:
        round_number = minimum_round
    elif type(round_number) is not int or round_number < minimum_round:
        raise ValueError('Explicit diagnosis replay must use a fresh later round')
    policy = options(cfg)
    def end_run(scope, reason):
        parent = torch.load(branches.verify_ref(request['parent_checkpoint'], root), map_location='cpu', weights_only=False)
        coordinator = Coordinator(cfg, parent['curriculum'])
        from .reward_budget import end
        end(coordinator, request['update'], scope, reason=reason)
        return finish_early(cfg, parent, coordinator, request['update'])
    if not policy or (policy['max_rounds'] is not None
                      and round_number > policy.get('first_round', 1) + policy['max_rounds'] - 1):
        return end_run('stall', 'reward_retry_rounds_exhausted')
    experience = collect(cfg, previous_request)
    update = request['update']
    # Failed rounds spend the run's update budget: the next trial starts after every reviewed trial.
    clock = max([update, *[t['candidate_end_update'] for t in experience['trials']],
        *[int(p.name.removeprefix('update_')) for p in (root/'evaluations').glob('update_*')]])
    if cfg['updates'] - clock < branches.options(cfg)['max_trial_updates']:
        # No complete reward trial fits in the remaining budget: the run ends with its best checkpoint.
        return end_run('run', 'update_budget_exhausted')
    local = copy.deepcopy(cfg)
    local['_agent_feedback_round'] = {'number': round_number,
        'previous_comparison': branches.ref(previous_request.parent/'result.json')}
    round_root = hf.feedback_round_root(local, root, update)
    experience_file = round_root/'failed_trial_experience.json'
    hf.write(experience_file, experience, immutable=True)
    parent = torch.load(branches.verify_ref(request['parent_checkpoint'], root), map_location='cpu', weights_only=False)
    if digest(parent['descriptors']) != experience['parent_descriptor_hash']:
        raise ValueError('Regeneration reward parent differs from reviewed experience')
    latest = len(read(previous_request.parent/'result.json')['rows'])
    memory_receipt = seed_memory(local, experience, experience_file, parent['descriptors'], latest)
    # Explicit new request: do not count the same physical checkpoint as another evaluation.
    coordinator = Coordinator(local, parent['curriculum'])
    bind_recovery_scope(coordinator.state, policy, round_number)
    row = next(r for r in reversed(coordinator.state['evaluation_ledger']) if r['update'] == update)
    coordinator.state['diagnosis_window_id'] += 1
    coordinator.state.pop('deferred_feedback', None)
    coordinator._request(update, row, kind='reward_retry', final=False)
    if coordinator.state.get('early_stop'):
        return finish_early(cfg, parent, coordinator, update)
    fresh = coordinator.state['diagnosis_request']
    fresh.update(reward_round=round_number, failed_comparison=branches.ref(previous_request.parent/'result.json'))
    fresh['request_id'] = digest({k: v for k, v in fresh.items() if k != 'request_id'})
    coordinator.state['diagnosis_request_id'] = fresh['request_id']
    local['_agent_diagnosis'] = coordinator.begin_diagnosis(update)
    local['_retry_experience'] = {'parent_descriptor_hash': experience['parent_descriptor_hash'],
        'trials': retry_trials(experience['trials']),
        'source_ref': branches.ref(experience_file),
        'tested_descriptor_hashes': [t['descriptor_hash'] for t in experience['trials']],
        'instruction': 'Use all reviewed failures and partial gains to propose different reward mechanisms. '
            'Do not repeat an unchanged failed candidate. Preserve fixed physical obligations. '
            'No further unchanged-reward training precedes this retry. L4 receives physical experience only.'}
    parent['curriculum'] = coordinator.state_dict()
    parent['config'] = cfg
    # Archive the latest administrative checkpoint before restoring the diagnosis evidence parent.
    if not (round_root/'pre_retry_latest.pt').exists():
        branches.copy_file(root/'latest.pt', round_root/'pre_retry_latest.pt')
    branches.save(root/'latest.pt', parent)
    status(cfg, 'diagnosing_with_failed_trial_memory', active_feedback_dir=str(hf.feedback_destination(local, root, update)),
           feedback_round=round_number, source_update=update, training_started=False,
           failed_trial_count=len(experience['trials']), memory_receipt=str(memory_receipt))
    report = run_feedback(local, root, update)
    check_stopped(root)
    if report.get('status') != 'comparison_ready' or not report.get('admitted_candidates'):
        coordinator.complete_diagnosis(report, update)
        coordinator.state['last_boundary_completed_update'] = update
        parent['curriculum'] = coordinator.state_dict()
        branches.save(root/'latest.pt', parent)
        return branches.request_unchanged_reward(cfg, request, update, parent, round_root/'report.json',
                                                 f'update_{update:06d}_retry_{round_number:03d}_unchanged_reward_v1')
    tested = {t['descriptor_hash'] for t in experience['trials']}
    if any(c['descriptor_hash'] in tested for c in report['admitted_candidates']):
        raise ValueError('Regenerated candidate repeats an already tested failed reward')
    coordinator.complete_diagnosis(report, update)
    coordinator.state['last_boundary_completed_update'] = update
    parent['curriculum'] = coordinator.state_dict()
    folder = root/'comparisons'/f'update_{update:06d}_retry_{round_number:03d}_course_entry_v1'
    folder.mkdir(parents=True, exist_ok=True)
    branches.save(folder/'parent_checkpoint.pt', parent)
    new = next_request(request, kind='reward_comparison', reward_round=round_number,
        trial_start_update=clock, retry_experience=branches.ref(experience_file),
        report=branches.ref(round_root/'report.json'), parent_checkpoint=branches.ref(folder/'parent_checkpoint.pt'),
        config=branches.ref(config_file), source_snapshot=branches.ref(cfg['agent_runtime']['method_snapshot']))
    if maintenance_incident is not None:
        new['maintenance_incident'] = maintenance_incident
    hf.write(folder/'request.json', new, immutable=True)
    status(cfg, 'comparison_pending', pending_comparison=str(folder/'request.json'),
           source_update=update, trial_start_update=clock, training_started=False)
    return folder/'request.json'
