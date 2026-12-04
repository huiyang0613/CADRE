"""Reward-generation budget: how many diagnosis rounds may propose new rewards.

A round is one diagnosis request that may generate reward candidates (every kind except a
review-only trial review), whatever its outcome. Rounds are counted per course and per run
and are never refunded, including when a round's candidate is adopted. A limit of None means
no limit (the CADRE method): rounds are only recorded, and the update budget ends the run.
Once a set limit is reached, no further round starts: the request that would exceed it ends
training instead, and the best evaluated checkpoint is the result.
"""
from __future__ import annotations

POLICY = 'reward_generation_budget_v1'
FIELDS = {'policy_id', 'max_rounds_per_course', 'max_rounds_per_run'}
UNCOUNTED_KINDS = {'trial_review'}


def options(cfg):
    value = cfg.get('agent_runtime', {}).get('reward_budget')
    if value is None:
        return None
    if not isinstance(value, dict) or set(value) != FIELDS or value['policy_id'] != POLICY:
        raise ValueError('Invalid reward-generation budget')
    course, run = value['max_rounds_per_course'], value['max_rounds_per_run']
    if any(limit is not None and (type(limit) is not int or not 1 <= limit <= 50) for limit in (course, run)):
        raise ValueError('Invalid reward-generation budget')
    if course is not None and run is not None and course > run:
        raise ValueError('Invalid reward-generation budget')
    return value


def spent(state):
    rounds = state.get('reward_rounds', [])
    per_course = {}
    for row in rounds:
        per_course[row['course_index']] = per_course.get(row['course_index'], 0) + 1
    return {'run': len(rounds), 'per_course': per_course}


def exhausted(cfg, state, course_index):
    """The scope whose limit a new round would exceed, or None."""
    rule = options(cfg)
    if not rule:
        return None
    used = spent(state)
    if rule['max_rounds_per_run'] is not None and used['run'] >= rule['max_rounds_per_run']:
        return 'run'
    if (rule['max_rounds_per_course'] is not None
            and used['per_course'].get(course_index, 0) >= rule['max_rounds_per_course']):
        return 'course'
    return None


def charge(state, request, course_index):
    state.setdefault('reward_rounds', []).append({'request_id': request['request_id'], 'kind': request['kind'],
        'update': request['trigger_update'], 'course_index': course_index})


def best_evaluation(state):
    """The evaluated checkpoint with the highest original-start native success (earliest on ties)."""
    best = None
    for row in state['evaluation_ledger']:
        rate = row.get('original_native_success')
        if rate is None:
            rate = row['success_rates']['native_success']
        if best is None or rate > best[0]:
            best = (rate, row['update'])
    return best


def end_record(cfg, state, update, scope, reason='reward_budget_exhausted'):
    """The early-stop record of a run that ends because a recovery or reward budget is spent."""
    rule = options(cfg)
    best = best_evaluation(state)
    record = {'policy_id': POLICY, 'update': update, 'reason': reason, 'scope': scope, 'spent': spent(state),
              'metric': 'validation native success, original-start cohort'}
    if rule:
        record['limits'] = {k: rule[k] for k in ('max_rounds_per_course', 'max_rounds_per_run')}
    if best is None:
        return {**record, 'best': None, 'best_update': None, 'best_checkpoint': 'latest.pt'}
    return {**record, 'best': best[0], 'best_update': best[1],
            'best_checkpoint': f'checkpoints/update_{best[1]:06d}.pt'}


def end(coordinator, update, scope, reason='reward_budget_exhausted'):
    """Training ends at this point; no recovery or diagnosis follows."""
    state = coordinator.state
    state['early_stop'] = end_record(coordinator.cfg, state, update, scope, reason)
    if 'recovery_required' in state:
        state['recovery_required'] = False
    coordinator._event('early_stop', update, early_stop=dict(state['early_stop']))
