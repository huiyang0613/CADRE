"""Evidence-linked escalation after repeated keeps or a qualified failed trial.

Escalation changes the required experiment design, never the protected semantics
or admission gates. Fixed-metric comparisons are observational, not causal proof.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path

from .config import digest
from .feedback_errors import FeedbackPendingActionError

POLICY_ID = 'structural_reward_escalation_v1'
SCHEMA = 'cadre.feedback_escalation.v1'
ACTIONS = ('propose_bounded_trial',)


class EscalationPendingAction(FeedbackPendingActionError):
    """A requested action has not run; the learner must not advance past it."""


PROMPT = """The supplied feedback_escalation is an executable experiment-design policy.
After two completed keeps in the same stalled context, a mere scalar/threshold
adjustment is insufficient. Propose a coherent structural change to the current
course's continuous reward guidance, credit expression or soft-helper topology.
Several related soft paths may change under one causal objective. Proven reward
bugs and retrospective proof of learning improvement are NOT prerequisites.
Link the proposed mechanism to observed behavior, competing explanations, a fixed
primary metric, finite trial budget and falsification. Larger means a different
reward strategy, not relaxed success predicates or stronger reward coefficients.
If a sufficiently covered comparable trial misses its declared criterion, advance
beyond that strategy. An inconclusive trial requires specific measurements, not a
claim that the reward failed. Generic uncertainty cannot justify another keep.
Use supplied observations and bounded reads of existing artifacts to formulate
new reward trials. Missing discriminating evidence belongs in trial limitations,
competing predictions and falsification; it does not require proof before testing.
Do not replace reward proposals with future-training evidence collection or a
profile-revision action. Report unsupported changes as limitations; do not invent
measurements, fields or proposals that cannot execute under the active profile.
Hard event definitions, temporal registers, native success, task dependencies,
reset/evaluation conditions and PPO remain protected by the existing executor.
"""


def _options(cfg):
    options = cfg.get('agent_runtime', {}).get('escalation', {})
    if not options.get('enabled', False):
        return None
    if (options.get('policy_id') != POLICY_ID or options.get('keep_threshold') != 2
            or type(options.get('min_post_evaluations')) is not int
            or options['min_post_evaluations'] < 3):
        raise ValueError('Unsupported escalation policy identity or evidence thresholds')
    return options


def context_identity(course):
    required = ('course', 'course_index', 'target', 'reference_descriptor_hash', 'evaluation_protocol_hash')
    if not isinstance(course, dict) or any(course.get(key) is None for key in required):
        raise ValueError('Escalation requires a complete fixed course/evaluation identity')
    reset = course.get('reset')
    if not isinstance(reset, dict) or not reset.get('id') or not reset.get('bank_hash'):
        raise ValueError('Escalation requires a fixed reset identity')
    return {**{key: course[key] for key in required},
        'course_started_update': course.get('course_started_update'),
        'reset': {key: reset.get(key) for key in ('id', 'bank_hash', 'level_index', 'started_update',
                                                 'distance_m', 'training_original_fraction')},
        'reset_distribution_hash': reset.get('distribution', {}).get('profile_hash')
            or digest(reset.get('distribution', {}))}


def _path(run, filename):
    result = Path(filename).absolute()
    if result.resolve() != result or not result.is_relative_to(run):
        raise ValueError('Escalation history must stay in the same run without symlinks')
    return result


def _read_ref(run, filename):
    filename = _path(run, filename)
    data = filename.read_bytes()
    return json.loads(data), {'path': str(filename), 'sha256': hashlib.sha256(data).hexdigest()}


def _records(run, update):
    result = []
    for filename in sorted((run/'feedback').glob('update_*/report.json')):
        report, ref = _read_ref(run, filename)
        if (type(report.get('update')) is not int or filename.parent.name != f"update_{report['update']:06d}"):
            raise ValueError('Canonical feedback update identity differs')
        if report['update'] >= update or report.get('diagnosis_completed') is not True:
            continue
        artifacts = _path(run, report.get('artifact_dir', filename.parent))
        if artifacts != filename.parent and not (artifacts.parent.name == 'method_attempts'
                                                and artifacts.parent.parent == filename.parent):
            raise ValueError('Canonical feedback artifact directory leaves its round')
        if artifacts != filename.parent:
            nested, _ = _read_ref(run, artifacts/'report.json')
            if nested != report:
                raise ValueError('Canonical completed feedback differs from nested report')
        context, context_ref = _read_ref(run, artifacts/'agent_context.json')
        request = context.get('diagnosis_request', {})
        if report.get('diagnosis_request_id') != request.get('request_id') or not request.get('request_id'):
            raise ValueError('Completed feedback request/context mismatch')
        result.append({'report': report, 'ref': ref, 'context': context,
                       'context_ref': context_ref, 'context_key': digest(context_identity(context['current_course']))})
    return result


def _histories(run, first, last):
    result = []
    for filename in sorted((run/'evaluations').glob('update_*/report.json')):
        # Names bound the read set; contents must still match exact identities.
        try:
            update = int(filename.parent.name.removeprefix('update_'))
        except ValueError:
            continue
        if not first < update <= last:
            continue
        report, ref = _read_ref(run, filename)
        if report.get('update') != update:
            raise ValueError('Evaluation report update identity differs')
        result.append({'report': report, 'source_ref': ref})
    return result


def classify_trial_review(cfg, review, histories, *, candidate_descriptor_hash=None):
    """Qualify only a frozen fixed-target criterion after its full trial budget."""
    options = _options(cfg)
    minimum = options['min_post_evaluations'] if options else 3
    spec = review.get('trial_spec') or {}
    result = {'schema': SCHEMA + '.trial_assessment', 'qualified': False,
        'outcome': 'insufficient_evidence', 'reasons': [], 'comparable': False,
        'full_budget_elapsed': False, 'post_evaluation_updates': [], 'sources': [],
        'required_post_evaluations': minimum,
        'attribution': 'Observed fixed-criterion result under continued learning; no unchanged-reward causal control.'}
    def fail(reason):
        result['reasons'].append(reason)
        return result
    start, end, budget = spec.get('activation_update'), spec.get('review_after_update'), spec.get('max_updates')
    if (any(type(x) is not int for x in (start, end, budget)) or budget <= 0 or end != start+budget
            or type(review.get('update')) is not int):
        return fail('Missing or inconsistent frozen finite trial budget')
    result['full_budget_elapsed'] = review['update'] >= end and not review.get('early_stop', False)
    if not result['full_budget_elapsed']:
        return fail('Declared trial budget is incomplete or the context ended early')
    baseline = spec.get('baseline_fixed_metrics')
    target, threshold = spec.get('fixed_target'), spec.get('minimum_effect_delta')
    if (not isinstance(target, str) or not isinstance(threshold, (int, float))
            or isinstance(threshold, bool) or not math.isfinite(threshold) or not 0 < threshold <= 1):
        return fail('A frozen positive fixed-target effect criterion is required')
    declared = spec.get('declared_primary_criterion')
    if declared is not None:
        if (not isinstance(declared, dict) or declared.get('primary_metric') != target
                or declared.get('primary_aggregation') != 'each_task'
                or declared.get('minimum_effect_delta') != threshold
                or declared.get('max_updates') != budget
                or type(declared.get('minimum_post_evaluations')) is not int
                or declared['minimum_post_evaluations'] < 3):
            return fail('Declared primary criterion conflicts with the frozen trial or aggregation')
        minimum = max(minimum, declared['minimum_post_evaluations'])
        result['required_post_evaluations'] = minimum
    try:
        baseline_key = digest(context_identity(baseline))
    except (ValueError, TypeError):
        return fail('Baseline fixed evaluation context is incomplete')
    points = []
    for history in histories:
        report = history.get('report', history)
        update = report.get('update')
        if type(update) is not int or not start < update <= min(review['update'], end):
            continue
        try:
            same = digest(context_identity(report.get('curriculum'))) == baseline_key
        except (ValueError, TypeError):
            same = False
        if not same or candidate_descriptor_hash is None or report.get('descriptor_hash') != candidate_descriptor_hash:
            return fail('Post-trial course/reset/evaluation context or candidate version is not comparable')
        points.append(report)
        if history.get('source_ref'):
            result['sources'].append(history['source_ref'])
    points.sort(key=lambda point: point['update'])
    updates = [point['update'] for point in points]
    result['post_evaluation_updates'] = updates
    if len(updates) != len(set(updates)):
        return fail('Duplicate evaluation updates cannot count as independent review checkpoints')
    if len(points) < minimum or not points or points[-1]['update'] != end:
        return fail('Insufficient fixed post-evaluations or missing deadline evaluation')
    min_episodes = spec.get('minimum_evaluation_episodes')
    if type(min_episodes) is not int or min_episodes < 1:
        return fail('Frozen minimum evaluation episode count is missing')
    base_tasks = {task['task_id']: task for task in baseline.get('tasks', [])}
    if not base_tasks:
        return fail('Fixed baseline tasks are missing')
    if len(base_tasks) > 1 and declared is None:
        return fail('Multi-task primary aggregation was not declared before the trial')
    for metrics in [baseline, *(point['curriculum'] for point in points)]:
        tasks = {task['task_id']: task for task in metrics.get('tasks', [])}
        def measured(task):
            rate = task.get('success_rates', {}).get(target)
            episodes = task.get('episode_count')
            return (type(episodes) is int and episodes >= min_episodes and type(rate) in (int, float)
                    and math.isfinite(rate) and 0 <= rate <= 1)
        if set(tasks) != set(base_tasks) or not all(measured(task) for task in tasks.values()):
            return fail('Fixed task coverage or episode sample count is insufficient')
    if (review['update'] == end and review.get('current_fixed_metrics') is not None
            and review['current_fixed_metrics'] != points[-1]['curriculum']):
        return fail('Published review metrics differ from the deadline evaluation')
    current = {task['task_id']: task for task in points[-1]['curriculum']['tasks']}
    deltas = {task: current[task]['success_rates'][target]-base['success_rates'][target]
              for task, base in base_tasks.items()}
    result.update(qualified=True, comparable=True, metric_cutoff_update=end,
        review_delayed=review['update'] > end, primary_criterion={'fixed_target': target,
        'minimum_effect_delta': threshold, 'aggregation': 'every task must meet its declared effect delta'},
        task_deltas=deltas, context_key=baseline_key,
        outcome='improved' if all(delta >= threshold for delta in deltas.values()) else 'no_improvement')
    return result


def _assess_record(cfg, run, record, records, update=None):
    report = record['report']
    if report.get('comparison_result'):
        filename = _path(run, report['comparison_result'])
        if not filename.exists():
            # A report may name this path when every level was excluded; such a
            # placeholder is not a pending learning trial.
            empty_keep = (report.get('status') == 'no_change' and report.get('decision') == 'keep'
                and bool(report.get('descriptor_hash'))
                and report['descriptor_hash'] == report.get('parent_descriptor_hash')
                and not report.get('trial_id') and not report.get('trial_spec')
                and not report.get('admitted_candidates') and not report.get('reward_code_changed')
                and report.get('activation_status') in (None, 'not_activated', 'unchanged'))
            if not empty_keep:
                return {'qualified': False, 'outcome': 'insufficient_evidence',
                        'reasons': ['Matched candidate trials are not complete']}
            # Continue below: an unchanged round may still review a real prior
            # trial, whose incomplete coverage must retain its original meaning.
        else:
            result, source = _read_ref(run, filename)
            if result.get('update') != report['update'] or result.get('parent_descriptor_hash') != report['parent_descriptor_hash']:
                raise ValueError('Comparison result differs from its frozen diagnosis parent')
            return {'qualified': result['qualified'], 'outcome': result['outcome'],
                    'previous_level': result['previous_escalation_level'], 'source_trial': source,
                    'comparison_result': True}
    review = report.get('prior_trial_review')
    if not isinstance(review, dict) or not review.get('trial_id'):
        return None
    matches = [item for item in records if item['report'].get('trial_id') == review['trial_id']
               and item['report'].get('trial_spec')]
    if len(matches) != 1:
        return {'qualified': False, 'outcome': 'insufficient_evidence', 'reasons': ['No unique frozen source trial']}
    origin = matches[0]['report']
    review = {**review, 'trial_spec': origin['trial_spec']}
    assessment = classify_trial_review(cfg, review,
        _histories(run, origin['trial_spec']['activation_update'], review['update']),
        candidate_descriptor_hash=origin['descriptor_hash'])
    assessment['previous_level'] = origin.get('escalation_level', 0)
    assessment['source_trial'] = matches[0]['ref']
    return assessment


def build_context(cfg, run_root, update, current_course):
    options = _options(cfg)
    if options is None:
        return {'schema': SCHEMA, 'policy_id': POLICY_ID, 'active': False, 'level': 0,
                'reason': 'Policy disabled', 'history': []}
    run = Path(run_root).absolute()
    if run.resolve() != run:
        raise ValueError('Escalation run root cannot use symlinks')
    key = digest(context_identity(current_course))
    request = cfg.get('_agent_diagnosis', {})
    records = _records(run, update)
    count, history, assessments, pending_actions, level = 0, [], [], [], 0
    for item in reversed(records):
        report = item['report']
        if item['context_key'] != key:
            break
        history.append({'report': item['ref'], 'context': item['context_ref'],
            'update': report['update'], 'method_hash': report.get('method_hash'),
            'status': report.get('status'), 'decision': report.get('decision')})
        assessment = _assess_record(cfg, run, item, records)
        if assessment:
            assessments.append(assessment)
            if assessment.get('qualified') and assessment.get('outcome') in ('no_improvement', 'falsified'):
                level = max(level, assessment.get('previous_level', 0)+1)
            elif not assessment.get('qualified'):
                break  # Uncertainty is not another ineffective-reward result.
            elif assessment.get('outcome') == 'improved':
                break
        if report.get('escalation_status') in ('pending_evidence', 'blocked_profile_validation',
                                               'structural_trial_proposed') and report.get('status') != 'accepted_for_trial':
            level = max(level, report.get('escalation_level', 0))
            pending_actions.append({'source_report': item['ref'], 'status': report['escalation_status'],
                'level': report.get('escalation_level', 0), 'plan': report.get('escalation_plan')})
        unchanged = (report.get('status') == 'no_change' and report.get('decision') == 'keep'
            and report.get('descriptor_hash') == report.get('parent_descriptor_hash')
            and not report.get('trial_id')
            and item['context'].get('diagnosis_request', {}).get('reason') == 'curriculum_stall'
            and not item['context'].get('diagnosis_request', {}).get('review_only'))
        if not unchanged:
            break
        count += 1
    pending = request.get('pending_trial')
    if pending and pending.get('trial_id') and update >= pending.get('review_after_update', update+1):
        origin = [item for item in records if item['report'].get('trial_id') == pending['trial_id']]
        if len(origin) == 1 and origin[0]['report'].get('trial_spec'):
            source = origin[0]['report']; spec = source['trial_spec']
            assessment = classify_trial_review(cfg, {'trial_spec': spec, 'update': update,
                'early_stop': bool(pending.get('context_changed'))},
                _histories(run, spec['activation_update'], update), candidate_descriptor_hash=source['descriptor_hash'])
            assessment.update(previous_level=source.get('escalation_level', 0), source_trial=origin[0]['ref'])
            assessments.insert(0, assessment)
            if assessment['qualified'] and assessment['outcome'] in ('no_improvement', 'falsified'):
                level = max(level, source.get('escalation_level', 0)+1)
    if count >= options['keep_threshold']:
        level = max(level, 1)
    retry = cfg.get('_retry_experience') or {}
    for trial in retry.get('trials', []):
        if (trial.get('outcome') in ('no_improvement', 'regressed')
                and trial.get('parent_descriptor_hash') == retry.get('parent_descriptor_hash')):
            previous_level = trial.get('source_escalation_level', 0)
            level = max(level, previous_level+1)
            assessments.append({'qualified': True, 'outcome': 'no_improvement',
                'controlled_outcome': trial['outcome'], 'previous_level': previous_level,
                'source': 'explicit_verified_trial_retry', 'evidence_design': trial.get('evidence_design','matched_control'),
                'level': trial['level'],
                'descriptor_hash': trial['descriptor_hash'], 'matched_updates': trial['matched_updates']})
    evidence_action = request.get('pending_evidence_action')
    if evidence_action:
        level = max(level, evidence_action.get('escalation_level', 0))
    allowed = bool(request.get('allow_activation')) and not request.get('review_only') and not request.get('final_budget')
    stalled = request.get('reason') == 'curriculum_stall'
    result = {'schema': SCHEMA, 'policy_id': POLICY_ID, 'active': bool(level and allowed and stalled),
        'level': level, 'consecutive_keep_count': count, 'threshold': options['keep_threshold'],
        'context_key': key, 'context': context_identity(current_course), 'history': history,
        'trial_assessments': assessments, 'activation_allowed': allowed,
        'pending_actions': pending_actions,
        'evidence_collection_used': any(item['context_key'] == key and
            item['report'].get('pending_evidence_action') for item in records),
        'current_update': update,
        'evaluation_every': cfg.get('eval_every'),
        'trigger': 'qualified_trial_missed_criterion' if any(a.get('qualified') and a.get('outcome') in
            ('no_improvement', 'falsified') for a in assessments) else 'consecutive_keeps' if count >= 2
            else 'continued_escalation' if level else None,
        'action_policy': 'reward_trials_only_v1',
        'allowed_actions': list(ACTIONS), 'structural_change_required': bool(level),
        'trial_updates': cfg['feedback']['trial_updates'], 'fixed_target': current_course['target'],
        'minimum_effect_delta': cfg['curriculum'].get('min_effect_delta', .1),
        'min_post_evaluations': options['min_post_evaluations'],
        'available_evidence_tools': ['bounded_evidence_reader', 'fixed_evaluation'] +
            (['physical_probe'] if cfg.get('feedback', {}).get('physical_probes', {}).get('enabled') else []),
        'learner_objective': {'course_index': current_course['course_index'],
            'allowed_stage_ids': current_course.get('allowed_stage_ids'),
            'weights': (current_course.get('training_objective') or {}).get('weights'),
            **declared_objective(current_course)},
        'profile_activation_under_current_executor': False, 'native_task_goal_editable': False,
        'interpretation': 'Escalate the experiment strategy; no proof of a reward bug or causal improvement is required.'}
    result['identity'] = digest(result)
    return result


def _object(properties):
    return {'type': 'object', 'properties': properties, 'required': list(properties), 'additionalProperties': False}


def escalation_schema(context, case_ids, evidence_refs):
    # A context may narrow the allowed actions; build_context exposes reward trials.
    actions = context.get('allowed_actions', ACTIONS)
    text = {'type': 'string', 'minLength': 12}
    names = lambda values: {'type': 'array', 'items': {'type': 'string', 'enum': sorted(values)}, 'minItems': 1}
    string_list = {'type': 'array', 'items': {'type': 'string', 'minLength': 1}, 'minItems': 1}
    trial = _object({'structural_strategy': text, 'causal_objective': text,
        'changed_paths': string_list, 'predicted_transition': text, 'competing_explanation': text,
        'primary_metric': {'type': 'string', 'enum': [context['fixed_target']]},
        'primary_aggregation': {'type': 'string', 'enum': ['each_task']},
        'minimum_effect_delta': {'type': 'number', 'enum': [context['minimum_effect_delta']]},
        'max_updates': {'type': 'integer', 'enum': [context['trial_updates']]},
        'minimum_post_evaluations': {'type': 'integer', 'enum': [context['min_post_evaluations']]},
        'falsification': text, 'stop_criteria': string_list})
    evidence = _object({'blocking_condition': {'type': 'string', 'enum':
        ['unobserved_required_input', 'insufficient_trial_coverage', 'execution_admission_failure']},
        'missing_measurement': text, 'why_required_for_structural_trial': text,
        'tool': {'type': 'string', 'enum': ['bounded_evidence_reader', 'fixed_evaluation', 'physical_probe']},
        'task_id': {'type': 'string', 'minLength': 1}, 'measurement_path': {'type': 'string', 'minLength': 2},
        'checkpoint_update': {'type': 'integer', 'minimum': 0},
        'start_step': {'type': 'integer', 'minimum': 0}, 'end_step': {'type': 'integer', 'minimum': 0},
        'max_calls': {'type': 'integer', 'minimum': 1, 'maximum': 5},
        'max_control_steps': {'type': 'integer', 'minimum': 1, 'maximum': 3000},
        'hypothesis_a_prediction': text, 'hypothesis_b_prediction': text,
        'decision_after_measurement': text})
    # Preserve the existing request form. Each strict-schema alternative has
    # all properties required; future collection adds a frozen training budget.
    future_evidence = copy.deepcopy(evidence)
    future_evidence['properties'].update({
        'execution': {'type': 'string', 'enum': ['new_training']},
        'max_training_updates': {'type': 'integer', 'minimum': 1},
        'review_after_update': {'type': 'integer', 'minimum': 1}})
    future_evidence['required'] = list(future_evidence['properties'])
    evidence = {'anyOf': [evidence, future_evidence]}
    profile = _object({'blocking_condition': {'type': 'string', 'enum': ['required_change_outside_shaping_scope']},
        'requested_paths': string_list, 'proposed_change': text, 'why_shaping_cannot_address_it': text,
        'required_validation': string_list, 'permission_owner': {'type': 'string', 'enum': ['framework_profile_validator']},
        'activate_under_current_profile': {'type': 'boolean', 'enum': [False]},
        'preserve_native_task_goal': {'type': 'boolean', 'enum': [True]}})
    nullable = lambda value: {'anyOf': [value, {'type': 'null'}]}
    return _object({'action': {'type': 'string', 'enum': list(actions)},
        'case_ids': names(case_ids), 'evidence_refs': names(evidence_refs), 'observation': text,
        'rationale': text, 'trial': nullable(trial),
        'evidence_request': nullable(evidence) if 'request_specific_evidence' in actions else {'type': 'null'},
        'profile_revision': nullable(profile) if 'request_profile_revision' in actions else {'type': 'null'}})


def _shape(value):
    # Numeric magnitudes do not change mechanism. Input/ref/operator names and
    # expression topology do. Booleans are meaningful gates, not coefficients.
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return '<number>'
    if isinstance(value, list):
        return [_shape(item) for item in value]
    if isinstance(value, dict):
        op, args = value.get('op'), value.get('args', [])
        numeric = lambda item: isinstance(item, dict) and set(item) == {'const'} and type(item['const']) in (int, float)
        if op in ('add', 'mul'):
            shaped = [_shape(item) for item in args]
            dynamic = [item for item in shaped if not (isinstance(item, dict) and set(item) == {'const'})]
            if op == 'mul' and any(numeric(item) and item['const'] == 0 for item in args):
                return {'const': '<number>'}
            if len(dynamic) == 1:
                return dynamic[0]  # A scalar gain/offset is not a new strategy.
            if dynamic:
                return {'op': op, 'args': sorted(dynamic, key=digest)}
        if op == 'div' and len(args) == 2 and numeric(args[1]):
            return _shape(args[0])
        if op == 'where' and len(args) == 3 and isinstance(args[0], dict) and isinstance(args[0].get('const'), bool):
            return _shape(args[1] if args[0]['const'] else args[2])
        return {key: _shape(item) for key, item in value.items()}
    return value


def _effective_graph(program, names):
    definitions = program.get('definitions', {})
    def expand(value, seen=()):
        if isinstance(value, dict):
            if set(value) == {'ref'} and value['ref'] in definitions:
                name = value['ref']
                if name in seen:
                    raise ValueError('Cyclic reward helper graph')
                return expand(definitions[name], (*seen, name))
            return {key: expand(item, seen) for key, item in value.items()}
        if isinstance(value, list):
            return [expand(item, seen) for item in value]
        return value
    return {name: _shape(expand(program.get(section, {}).get(name))) for section, name in names}


def declared_objective(course):
    """Extra learner-objective fields of a data-defined course; none for pick/place."""
    from .course_reward import course_alias, declared, declared_diagnostics
    if not declared(course):
        return {}
    names = [] if course['full_task'] else declared_diagnostics(course)
    return {'course_adapter': course['course_adapter'], 'course': course['course'], 'full_task': course['full_task'],
            'credit_diagnostics': [n for name in names for n in (name, course_alias(course, name))]}


def structural_changes(parent, candidate, context):
    from cadre.feedback.program import programs
    old, new = programs(parent), programs(candidate)
    objective = context['learner_objective']
    index = objective['course_index']
    credits = ('approach_credit', 'closing_credit', 'stability_credit', 'lifting_credit')
    if 'course_adapter' in objective:
        names = [('outputs', 'score')] if objective['full_task'] else [
            ('diagnostics', name) for name in objective['credit_diagnostics']]
    else:
        names = [('outputs', 'score')] if index >= 3 else [('diagnostics', name) for name in
            (credits[:1] if index == 0 else credits[:3] if index == 1 else credits)]
    allowed = objective.get('allowed_stage_ids')
    return [template for template in old if (allowed is None or any(location['stage_id'] in allowed
        for location in old[template]['locations'])) and digest(_effective_graph(old[template]['program'], names))
        != digest(_effective_graph(new[template]['program'], names))]


def validate_escalation(value, context, cases, evidence, parent, candidate, deltas):
    """Validate machine-actionable design; hard-scope/execution admission follows."""
    if not context.get('active'):
        return None
    import jsonschema
    plan = value.get('escalation_plan')
    jsonschema.validate(plan, escalation_schema(context, cases, evidence))
    action = plan['action']
    selected_field = {'propose_bounded_trial': 'trial', 'request_specific_evidence': 'evidence_request',
                      'request_profile_revision': 'profile_revision'}[action]
    for field in ('trial', 'evidence_request', 'profile_revision'):
        if (plan[field] is not None) != (field == selected_field):
            raise ValueError('Escalation action must have exactly its matching structured plan')
    case_tasks = {cases[case_id]['task_id'] for case_id in plan['case_ids']}
    if any(evidence[ref].get('task_id') not in case_tasks for ref in plan['evidence_refs']):
        raise ValueError('Escalation evidence must belong to the linked diagnosed task')
    if action == 'propose_bounded_trial':
        if not deltas or value['response']['decision'] != 'revise':
            raise ValueError('Structural escalation trial requires an actual reward revision')
        changed = structural_changes(parent, candidate, context)
        targeted = {cases[case_id]['template_id'] for case_id in plan['case_ids']}
        if not changed or not set(changed) <= targeted:
            raise ValueError('Escalation requires linked structural expression changes, not coefficients only')
        paths = {operation['path'] for edit in value['response']['edits'] for operation in edit['operations']}
        if not set(plan['trial']['changed_paths']) <= paths:
            raise ValueError('Escalation structural paths must name actual submitted operations')
    else:
        if deltas or value['response']['decision'] != 'keep' or any(case['decision'] != 'keep' for case in value['case_revisions']):
            raise ValueError('Evidence/profile requests cannot silently activate a reward change')
        if action == 'request_specific_evidence':
            request = plan['evidence_request']
            if request['tool'] not in context['available_evidence_tools']:
                raise ValueError('Requested evidence tool is disabled; request a separately validated profile change')
            if request['task_id'] not in case_tasks or request['start_step'] > request['end_step']:
                raise ValueError('Evidence request task/window is invalid')
            if not request['measurement_path'].startswith('/'):
                raise ValueError('Evidence request needs an exact measurement pointer')
            if request['end_step']-request['start_step']+1 > request['max_control_steps']:
                raise ValueError('Requested evidence window exceeds its finite execution budget')
            if request['hypothesis_a_prediction'].strip() == request['hypothesis_b_prediction'].strip():
                raise ValueError('Evidence request must distinguish competing predictions')
            if request.get('execution') == 'new_training':
                validate_collection_budget(request, context)
        else:
            paths = plan['profile_revision']['requested_paths']
            if any(not path.startswith('/') or path == '/' for path in paths):
                raise ValueError('Profile revision requires exact out-of-scope paths')
            forbidden = {'native_success', 'native_goal', 'final_goal', 'native_success_contracts', 'task_goal'}
            if any(forbidden.intersection(path.strip('/').split('/')) for path in paths):
                raise ValueError('Escalation cannot request a different native success condition or task goal')
    return {'schema': SCHEMA + '.plan_validation', 'status': 'validated_design',
        'action': action, 'level': context['level'], 'context_identity': context['identity'],
        'plan_sha256': digest(plan), 'structural_templates': structural_changes(parent, candidate, context) if deltas else [],
        'executed': False, 'admission_checks_bypassed': False, 'online_learning_validated': False}


def validate_collection_budget(request, context):
    """Bound future fixed measurements without executing a profile change."""
    if request.get('tool') != 'fixed_evaluation':
        raise ValueError('New-training evidence requires the existing fixed evaluation interface')
    if context.get('evidence_collection_used'):
        raise EscalationPendingAction('The unresolved escalation already used its evidence collection window')
    start, budget, end = context.get('current_update'), request.get('max_training_updates'), request.get('review_after_update')
    if (any(type(value) is not int for value in (start, budget, end)) or budget <= 0
            or budget > context['trial_updates'] or end != start + budget
            or request.get('checkpoint_update') != end):
        raise ValueError('New-training evidence needs a consistent finite budget and absolute review deadline')
    interval = context.get('evaluation_every')
    if type(interval) is not int or interval <= 0 or end % interval or budget < interval:
        raise ValueError('Evidence deadline must coincide with a future fixed evaluation')
