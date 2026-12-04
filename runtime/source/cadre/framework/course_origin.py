"""Certified course-entry learning states, separate from diagnosis evidence clocks."""
from __future__ import annotations

import copy
from pathlib import Path

from .config import digest, read

POLICY = 'course_entry_retry_v1'
REGRESSION = 'post_promotion_regression_v1'
EXTENSION = 'progress_extended_stall_v1'
NO_RECOVERY = 'no_recovery'
LEARNING_KEYS = ('agent', 'optimizer', 'embeddings', 'torch_rng', 'cuda_rng',
                 'python_rng', 'numpy_rng', 'rng_state_provenance')


def options(cfg):
    value = cfg.get('agent_runtime', {}).get('course_entry_recovery')
    if not value:
        return None
    # max_retries_per_context None: no restore cap; the update budget ends the run.
    retries = value.get('max_retries_per_context', KeyError)
    if (value.get('policy_id') != POLICY or value.get('stall_evaluations') != 5
            or (retries is not None and (type(retries) is not int or not 1 <= retries <= 20))):
        raise ValueError('Invalid certified course-entry recovery policy')
    rule = value.get('promotion_regression')
    if rule is not None:
        fraction = rule.get('retained_fraction') if isinstance(rule, dict) else None
        if (not isinstance(rule, dict) or set(rule) != {'policy_id', 'window_evaluations', 'retained_fraction'}
                or rule['policy_id'] != REGRESSION
                or type(rule['window_evaluations']) is not int or not 1 <= rule['window_evaluations'] <= 4
                or isinstance(fraction, bool) or not isinstance(fraction, (int, float)) or not 0 < fraction < 1):
            raise ValueError('Invalid post-promotion regression policy')
    extension = value.get('stall_extension')
    if extension is not None:
        gain = extension.get('min_improvement') if isinstance(extension, dict) else None
        if (not isinstance(extension, dict) or set(extension) != {'policy_id', 'max_evaluations', 'min_improvement'}
                or extension['policy_id'] != EXTENSION
                or type(extension['max_evaluations']) is not int or not value['stall_evaluations'] < extension['max_evaluations'] <= 20
                or isinstance(gain, bool) or not isinstance(gain, (int, float)) or not 0 < gain < 1):
            raise ValueError('Invalid progress-extended stall policy')
    return value


def attempt_rows(coordinator):
    """This attempt's consumed evaluations at the current course, oldest first."""
    state = coordinator.state
    if 'attempt_evaluation_ids' in state:
        ids = set(state['attempt_evaluation_ids'])
        return [r for r in state['evaluation_ledger'] if r['evaluation_id'] in ids]
    return state['evaluation_ledger'][-state['no_promotion_count']:] if state['no_promotion_count'] else []


def progressing(coordinator, rows=None):
    """The last five evaluations raised this attempt's best current target by min_improvement.

    A stall then waits, up to max_evaluations evaluations of the attempt: learning that has
    started is not cut off at five evaluations, while a flat attempt still stops there.
    """
    rule = (options(coordinator.cfg) or {}).get('stall_extension')
    rows = attempt_rows(coordinator) if rows is None else rows
    window = options(coordinator.cfg)['stall_evaluations'] if rule else 0
    if not rule or len(rows) < window or len(rows) >= rule['max_evaluations']:
        return False
    target = coordinator.targets[coordinator.state['course_index']]
    rates = [r['success_rates'][target] for r in rows]
    before = max(rates[:-window]) if len(rates) > window else rates[0]
    return max(rates[-window:]) >= before + rule['min_improvement'] - 1e-9


def regression(coordinator, row):
    """The previous course's target collapsed right after its certified promotion.

    Rates are the fixed current-distance evaluation cohort. The reference is the
    promoting evaluation that entered this course.
    A collapse counts only when the current course pays for it: if the current
    target improved by min_effect_delta since that evaluation, the policy has
    changed strategy (for example dropping the object in instead of lowering it).
    """
    rule = options(coordinator.cfg).get('promotion_regression')
    state = coordinator.state
    i, entry = state['course_index'], state['course_started_update']
    if (not rule or not i or state.get('reset_started_update', 0) > entry
            or len(state['attempt_evaluation_ids']) > rule['window_evaluations']):
        return None
    promotion = next((r for r in state['evaluation_ledger'] if r['update'] == entry and r['passed']), None)
    if promotion is None:
        return None
    target = coordinator.targets[i-1]
    before, after = promotion['success_rates'][target], row['success_rates'][target]
    if after >= rule['retained_fraction'] * before:
        return None
    current = coordinator.targets[i]
    if row['success_rates'][current] - promotion['success_rates'][current] >= coordinator.options['min_effect_delta']:
        return None
    return {'policy_id': REGRESSION, 'previous_target': target, 'promotion_update': entry,
            'promotion_rate': before, 'update': row['update'], 'rate': after,
            'retained_fraction': rule['retained_fraction'],
            'evaluations_since_entry': len(state['attempt_evaluation_ids'])}


def initialize_counter(coordinator):
    if not options(coordinator.cfg) or 'attempt_no_advancement_count' in coordinator.state:
        return
    state = coordinator.state
    # Reconstruct valid observations, never the diagnosis counter
    # (which may already have reset at response completion).
    entry = max(state['course_started_update'], state.get('reset_started_update', 0))
    rows = [r for r in state['evaluation_ledger'] if r['update'] > entry
            and r['context_id'] == coordinator.context_id()]
    state.update(attempt_id=0, attempt_no_advancement_count=len(rows),
                 attempt_evaluation_ids=[r['evaluation_id'] for r in rows],
                 recovery_required=len(rows) >= 5 and not rows[-1]['passed'] and not progressing(coordinator, rows),
                 course_recovery_count=0)


def stalls(coordinator, row):
    """This not yet consumed evaluation is the one at which the current attempt stalls."""
    state = coordinator.state
    if (not options(coordinator.cfg) or state['recovery_required'] or row['passed']
            or row['evaluation_id'] in state['attempt_evaluation_ids']):
        return False
    return (state['attempt_no_advancement_count'] + 1 >= options(coordinator.cfg)['stall_evaluations']
            and not progressing(coordinator, attempt_rows(coordinator) + [row]))


def ablated(cfg):
    """The no-recovery ablation: stalls are observed and logged but never answered."""
    return cfg.get('ablation') == NO_RECOVERY


def consume(coordinator, row):
    if not options(coordinator.cfg):
        return
    state = coordinator.state
    if row['evaluation_id'] in state['attempt_evaluation_ids']:
        return
    state['attempt_evaluation_ids'].append(row['evaluation_id'])
    state['attempt_no_advancement_count'] += 1
    if state['recovery_required']:
        return
    # A passing evaluation is not a stall yet: promotion needs its confirmation.
    if state['attempt_no_advancement_count'] >= 5 and not row['passed'] and not progressing(coordinator):
        if ablated(coordinator.cfg):
            coordinator._event('stall_observed', row['update'], evaluation_id=row['evaluation_id'],
                               evaluations=state['attempt_no_advancement_count'])
            return
        state.update(recovery_required=True, recovery_trigger=copy.deepcopy(row), recovery_reason='stall')
        return
    drop = regression(coordinator, row)
    if drop and ablated(coordinator.cfg):
        coordinator._event('regression_observed', row['update'], evaluation_id=row['evaluation_id'])
    elif drop:
        # Roll back to the promotion now; later evaluations only measure the
        # policy that already lost the earlier skill.
        state.update(recovery_required=True, recovery_trigger=copy.deepcopy(row),
                     recovery_reason='post_promotion_regression', promotion_regression=drop)


def advanced(coordinator):
    if options(coordinator.cfg):
        coordinator.state.update(attempt_id=0, attempt_no_advancement_count=0,
            attempt_evaluation_ids=[], recovery_required=False, course_recovery_count=0)
        for key in ('recovery_trigger', 'recovery_reason', 'promotion_regression'):
            coordinator.state.pop(key, None)


def context(cfg, checkpoint):
    state = checkpoint['curriculum']
    return {'tasks': cfg['tasks'], 'observation_spec': checkpoint['observation_spec'],
        'course_index': state['course_index'], 'reset_level': state.get('reset_level'),
        'entry_update': max(state['course_started_update'], state.get('reset_started_update', 0)),
        'evaluation_protocol_hash': state['evaluation_protocol_hash']}


def load_anchor(cfg, reference, current):
    import torch
    from .branch_trials import verify_ref, learning_identity
    root = Path(cfg['output'])
    receipt = read(verify_ref(reference, root))
    if receipt['context'] != context(cfg, current):
        raise ValueError('Course-entry anchor belongs to another task/observation/course/reset/protocol')
    anchor = torch.load(verify_ref(receipt['checkpoint'], root), map_location='cpu', weights_only=False)
    for source in receipt['certification']:
        verify_ref(source, root)
    if (learning_identity(anchor) != receipt['learning_state_sha256']
            or anchor['descriptor_hash'] != receipt['descriptor_hash']
            or anchor['update'] != receipt['context']['entry_update']
            or context(cfg, anchor) != receipt['context']):
        raise ValueError('Certified course-entry learning state changed')
    return anchor, receipt


def pin_startup(cfg, *, resumed):
    """Fresh runs have initial.pt before the first durable latest checkpoint."""
    import torch
    root = Path(cfg['output'])
    filename = root/('latest.pt' if resumed else 'initial.pt')
    current = torch.load(filename, map_location='cpu', weights_only=False)
    if not resumed and current['update'] != 0:
        raise ValueError('Fresh startup requires the update-zero initialization')
    return pin_anchor(cfg, current)


def level_plateau(cfg, decision):
    """A final-course reset level raised after reset_plateau_evaluations without progress."""
    from .curriculum_spec import course_ids, final_course_policy
    policy, state = final_course_policy(cfg), decision['state']
    return bool(decision.get('action') == 'increase_distance' and policy
                and state['course_index'] == len(course_ids(cfg)) - 1
                and (state.get('final_course') or {}).get('level_evaluations_since_progress', 0)
                >= policy['reset_plateau_evaluations'])


def pin_anchor(cfg, current):
    """Capture a committed promotion or reconstruct a verified pre-evaluation save."""
    import torch
    from .branch_trials import ref, write, save_continuation, learning_identity
    root = Path(cfg['output'])
    bound = context(cfg, current)
    folder = root/'course_anchors'/digest(bound)
    receipt_file = folder/'anchor.json'
    if receipt_file.exists():
        load_anchor(cfg, ref(receipt_file), current)
        return ref(receipt_file)
    entry = bound['entry_update']
    certification = []
    if entry == 0:
        source = root/'initial.pt'
        anchor = torch.load(source, map_location='cpu', weights_only=False)
        if anchor['update'] != 0 or anchor['curriculum']['course_index'] != 0:
            raise ValueError('Initial course requires the explicit initial checkpoint')
    else:
        decision_file = root/'curriculum'/f'update_{entry:06d}.json'
        decision = read(decision_file)
        if (decision.get('action') not in ('promote', 'increase_distance')
                or not decision.get('boundary_completed')):
            raise ValueError('Course entry has no committed promotion')
        ledger = decision['state']['evaluation_ledger']
        need = cfg['curriculum'].get('consecutive_evaluations', 2)
        pair = [r for r in ledger if r['update'] <= entry][-need:]
        if level_plateau(cfg, decision) and pair and pair[-1]['update'] == entry and not pair[-1]['passed']:
            # The final course raises its reset level after a level plateau without passes;
            # the evaluation that closed the plateau certifies the new entry.
            pair = pair[-1:]
        elif (len(pair) != need or pair[-1]['update'] != entry or not all(r['passed'] for r in pair)
                or len({r['context_id'] for r in pair}) != 1):
            raise ValueError(f'Course entry lacks {need} consecutive certified passes')
        for row in pair:
            evaluation_file = root/'evaluations'/f'update_{row["update"]:06d}'/'report.json'
            evaluation = read(evaluation_file)
            if digest(evaluation) != row['report_hash']:
                raise ValueError('Course-entry certification report changed')
            manifest_file = evaluation_file.with_name('evidence_manifest.json')
            manifest = read(manifest_file)
            checkpoint_file = root/'checkpoints'/f'update_{row["update"]:06d}.pt'
            if (manifest['checkpoint_sha256'] != ref(checkpoint_file)['sha256']
                    or manifest['report_hash'] != digest(evaluation)):
                raise ValueError('Certification checkpoint/report differs from its evidence manifest')
            certification.append(ref(evaluation_file))
            certification.append(ref(manifest_file))
        if decision['evaluation_hash'] != pair[-1]['report_hash']:
            raise ValueError('Promotion and certification disagree')
        certification.append(ref(decision_file))
        # Promotion may be captured directly from a selected branch, whose
        # archived checkpoint precedes its boundary transition.
        source = root/'checkpoints'/f'update_{entry:06d}.pt'
        anchor = torch.load(source, map_location='cpu', weights_only=False)
        if anchor['update'] != entry or anchor['descriptor_hash'] != pair[-1]['descriptor_hash']:
            raise ValueError('Entry checkpoint and certification have different rewards/updates')
        anchor['curriculum'] = copy.deepcopy(decision['state'])
    if context(cfg, anchor) != bound:
        raise ValueError('Verified promotion does not enter the requested context')
    for key in ('tasks', 'policy', 'ppo', 'rsl_rl', 'popart', 'controller', 'physics',
                'training_backend', 'curriculum', 'horizon', 'rollout_steps', 'eval_every', 'eval_episodes', 'seed'):
        if anchor['config'].get(key) != cfg.get(key):
            raise ValueError('Course-entry anchor changes a frozen control: '+key)
    folder.mkdir(parents=True, exist_ok=True)
    save_continuation(folder/'checkpoint.pt', anchor)
    write(receipt_file, {'schema': 'cadre.course_entry_anchor.v1', 'context': bound,
        'checkpoint': ref(folder/'checkpoint.pt'), 'source_checkpoint': ref(source),
        'learning_state_sha256': learning_identity(anchor), 'descriptor_hash': anchor['descriptor_hash'],
        'certification': certification, 'boundary_transition_applied': entry != 0,
        'rng_limits': 'Only saved writer RNG streams; fresh simulator/reset episodes.'})
    return ref(receipt_file)


def restored(cfg, current, reference, *, candidate=None):
    """Keep evidence IDs monotonic; replace the complete recoverable learner state."""
    from .curriculum import Coordinator
    from .branch_trials import learning_identity
    anchor, receipt = load_anchor(cfg, reference, current)
    coordinator = Coordinator(cfg, current['curriculum'])
    count = coordinator.state['course_recovery_count'] + 1
    limit = options(cfg)['max_retries_per_context']
    if limit is not None and count > limit:
        # The course has used its restorations: training ends with the best evaluated checkpoint.
        from .reward_budget import end
        end(coordinator, current['update'], 'course', reason='course_entry_retries_exhausted')
        result = copy.deepcopy(current)
        result['curriculum'] = coordinator.state_dict()
        return result
    result = copy.deepcopy(current)
    for key in LEARNING_KEYS:
        if key in anchor:
            result[key] = copy.deepcopy(anchor[key])
        else:
            result.pop(key, None)
    reward = candidate if candidate is not None else anchor['descriptors']
    result.update(config=copy.deepcopy(cfg), descriptors=copy.deepcopy(reward), descriptor_hash=digest(reward))
    # Histories and global counters stay in their run; partial episode telemetry
    # belongs to the discarded policy/physics and must not be mixed into retries.
    for key in ('episode_statistics', 'curriculum_statistics'):
        result.pop(key, None)
    coordinator._reset_window(current['update'], 'course_entry_restored')
    # The restored learner is the course-entry learner, whose critic has not adapted yet.
    coordinator.state.update(attempt_id=coordinator.state['attempt_id']+1,
        attempt_no_advancement_count=0, attempt_evaluation_ids=[], recovery_required=False,
        course_recovery_count=count, trial=None, last_reward_hash=result['descriptor_hash'],
        learner_entry_update=current['update'])
    for key in ('recovery_trigger', 'recovery_reason', 'promotion_regression', 'deferred_feedback'):
        coordinator.state.pop(key, None)
    coordinator.state['course_origin'] = {'anchor': reference, 'learning_origin_update': anchor['update'],
        'global_start_update': current['update'], 'diagnosis_evidence_update': current['update'],
        'learning_state_sha256': receipt['learning_state_sha256'], 'retry_number': count}
    result['curriculum'] = coordinator.state_dict()
    if learning_identity(result) != learning_identity(anchor):
        raise ValueError('Course-entry restoration changed the anchored learning state')
    return result


def baseline(cfg, current, reference, diagnosis_baseline):
    """Reuse full-horizon physical metrics from the certified entry evaluation."""
    _, receipt = load_anchor(cfg, reference, current)
    if receipt['context']['entry_update'] == 0:
        # No untrained fixed evaluation exists; promotion remains the independent
        # selection criterion, with no claim of improvement over an entry baseline.
        return diagnosis_baseline
    reports = [r for r in receipt['certification'] if Path(r['path']).name == 'report.json']
    source = read(reports[-1]['path'])['curriculum']
    if source['evaluation_protocol_hash'] != diagnosis_baseline['evaluation_protocol_hash']:
        raise ValueError('Entry evaluation uses another fixed protocol')
    # Reset-level advancement changes the cohort; do not compare across difficulty.
    if source.get('reset') != diagnosis_baseline.get('reset'):
        return diagnosis_baseline
    result = copy.deepcopy(diagnosis_baseline)
    for cohort in ('tasks', 'original_tasks'):
        if cohort in source:
            result[cohort] = copy.deepcopy(source[cohort])
    result['baseline_source'] = reports[-1]
    result['baseline_projection'] = 'Fixed full-horizon physical outcomes, current-course target selected.'
    return result
