"""Typed observation -> diagnosis -> edit -> regression records.

The finite vocabulary describes kinds of edits, not precomputed fixes or an
authorization policy. The agent supplies parameters and a testable hypothesis.
Current interpreter capabilities are reported separately from the vocabulary.
"""
from __future__ import annotations

from collections import defaultdict
import copy
from dataclasses import asdict, dataclass

from ..tasks import content_hash
from .revisions import validate_contract_patch, CONTRACT_OPTIONAL_DEFAULTS

PROTOCOL = 'cadre.feedback.typed.v1'
NO_EDITS = ('keep', 'collect_evidence', 'request_measurement_fix', 'request_interpreter_extension')
PHASES = ('approach_open', 'aligned_contact', 'close', 'stable_hold', 'lift', 'carry',
          'target_alignment', 'support', 'release', 'settled', 'contact', 'joint_motion',
          'stage_entry', 'stage_exit', 'execution_gate', 'final_goal')


def phase_evidence(constraint, detail, state):
    """Named subphases without adding policy inputs or redefining task goals."""
    c = constraint['phase_contract']; op = constraint['operator']
    finger = state['finger_contacts'][constraint['subject']]
    contact = bool(finger['left'] or finger['right'])
    aperture = state['gripper']['aperture_fraction']
    held = bool(detail.get('hold_valid', False))
    if op in ('grasp_lift', 'joint_target'):
        if op == 'joint_target' and not c.get('requires_grasp', False):
            return [('contact', True, contact), ('joint_motion', contact, bool(detail.get('joint_target_satisfied', False)))]
        aligned = bool(detail.get('open_aligned_seen', False))
        if op == 'joint_target':
            aligned = detail.get('alignment_error_m', float('inf')) <= c['align_tolerance_m'] and aperture >= c['open_min_fraction']
        ready = bool(detail.get('closure_gate', aligned and contact))
        closed = ready and aperture < c['open_min_fraction']
        phases = [('approach_open', True, aligned), ('aligned_contact', aligned or ready, ready),
                  ('close', ready, closed), ('stable_hold', closed, held)]
        phases.append(('lift', held, detail.get('lift_m', 0.) >= detail.get('required_lift_m', float('inf')))
                      if op == 'grasp_lift' else ('joint_motion', held, bool(detail.get('joint_target_satisfied', False))))
        return phases
    geometry = (detail.get('footprint_error_m', float('inf')) <= c['footprint_tolerance_m'] and
                detail.get('height_error_m', float('inf')) <= c['height_tolerance_m'])
    supported = geometry and bool(detail.get('support_contact', False))
    released = supported and bool(detail.get('released', False))
    transport = bool(detail.get('transport_valid', False))
    return [('carry', True, transport), ('target_alignment', transport, geometry),
            ('support', geometry, supported), ('release', supported, released),
            ('settled', released, released and bool(detail.get('settled', False)))]


@dataclass(frozen=True)
class Operation:
    fields: tuple[str, ...]
    description: str
    validation: str = 'physical_replay'


OPERATIONS = {
    'calibrate_threshold': Operation(('align_tolerance_m', 'lift_min_m', 'lift_fraction',
                                     'footprint_tolerance_m', 'height_tolerance_m'),
                                    'Calibrate a physical threshold from observed measurements.'),
    'edit_spatial_relation': Operation(('full_footprint', 'region_margin_fraction'),
                                      'Change spatial relation parameters; arbitrary relation expressions need interpreter support.'),
    'edit_gripper_condition': Operation(('open_min_fraction', 'close_max_fraction', 'release_min_fraction',
                                        'require_open_before_close'), 'Change aperture or open-before-close conditions.'),
    'edit_contact_condition': Operation(('requires_grasp',), 'Change the grasp/contact requirement.'),
    'edit_temporal_condition': Operation(('stable_grasp_steps', 'relative_motion_tolerance_m', 'settled_speed_m_s'),
                                        'Change persistence or physical stability conditions.'),
    'edit_dependency': Operation(('requires_completed_dependencies',),
                                'Change enforcement of declared stage prerequisites; new expression edges need interpreter support.'),
    'edit_hold_condition': Operation(('carry_requires_hold', 'preserve_completed_if_terminal_relation_valid'),
                                    'Change ongoing holding and valid set-down retention conditions.'),
    'edit_reward_mapping': Operation(('approach_scale_m',),
                                    'Change the available constraint-to-score distance scale.', 'shaping_invariants_then_trial'),
}

DIAGNOSES = ('threshold_miscalibration', 'spatial_relation_mismatch', 'gripper_condition_mismatch',
             'contact_condition_mismatch', 'temporal_condition_mismatch', 'missing_or_wrong_dependency',
             'hold_condition_mismatch', 'reward_mapping_mismatch', 'interpreter_error',
             'measurement_or_binding_error', 'insufficient_exploration', 'insufficient_evidence')


@dataclass(frozen=True)
class Rule:
    phase: str
    diagnosis: str
    suggested_operations: tuple[str, ...]
    validation: str
    regression: str


RULES = {
    'dependency_bypass': Rule('stage_entry', 'missing_dependency', ('edit_dependency',),
                              'physical_replay', 'prerequisite_order_and_stage_completion'),
    'footprint_bypass': Rule('target_alignment', 'incomplete_footprint', ('edit_spatial_relation',),
                             'physical_replay', 'footprint_contradiction_and_stage_completion'),
    'valid_grasp_rejected_alignment': Rule('aligned_contact', 'alignment_false_negative', ('calibrate_threshold',),
                                         'physical_replay', 'alignment_rejection_and_stage_completion'),
    'valid_grasp_rejected_lift': Rule('lift', 'lift_false_negative', ('calibrate_threshold',),
                                    'physical_replay', 'lift_rejection_and_stage_completion'),
    'valid_placement_rejected_footprint': Rule('target_alignment', 'footprint_false_negative', ('calibrate_threshold',),
                                             'physical_replay', 'footprint_rejection_and_stage_completion'),
    'distant_approach_stall': Rule('approach_open', 'weak_distance_signal_hypothesis', ('edit_reward_mapping',),
                                  'shaping_invariants_then_trial', 'approach_stall_and_stage_completion'),
    'premature_closure': Rule('aligned_contact', 'premature_closure_observed', (), 'observe_only', 'premature_closure_and_stage_completion'),
    'hold_loss': Rule('stable_hold', 'holding_failure_unresolved', (), 'observe_only', 'hold_loss_and_stage_completion'),
    'gate_leak': Rule('execution_gate', 'interpreter_contract_violation', (), 'engineering_required', 'gate_leak'),
    'goal_disagreement': Rule('final_goal', 'measurement_or_binding_unresolved', (), 'observe_only', 'goal_disagreement'),
    'stage_stall': Rule('stage_exit', 'exploration_or_constraint_unresolved', (), 'observe_only', 'conditional_stage_completion'),
}


def registry():
    return {'protocol': PROTOCOL, 'phases': PHASES, 'rules': {k: asdict(v) for k, v in RULES.items()},
            'operations': {k: asdict(v) for k, v in OPERATIONS.items()},
            'non_edit_operations': list(NO_EDITS), 'diagnosis_types': list(DIAGNOSES),
            'parameter_policy': 'Agent selects values from evidence; no fixed percentage step or single-case limit.',
            'capability_scope': 'Existing executable phase-contract fields. Arbitrary predicate expressions and new graph edges are not yet implemented.',
            'invariants': ['fixed_task_goals', 'fixed_ppo_and_policy', 'fixed_reward_aggregation',
                           'typed_parameters_and_explicit_evidence_links',
                           'shared_template_scope', 'offline_acceptance_is_not_behavioral_resolution']}


def operation_parameters(template_id, descriptors):
    contracts = [s['constraint']['phase_contract'] for d in descriptors.values() for s in d['stages']
                 if s['constraint'].get('phase_contract', {}).get('template_id') == template_id]
    parameters = {}
    for name, operation in OPERATIONS.items():
        fields = {}
        for field in operation.fields:
            values = [c.get(field, CONTRACT_OPTIONAL_DEFAULTS.get(field)) for c in contracts]
            if values and values[0] is not None and all(v == values[0] for v in values):
                fields[field] = values[0]
        if fields:
            parameters[name] = fields
    return parameters


def candidate_patch(case, operation_id, parameters, descriptors):
    operation = OPERATIONS[operation_id]
    field = parameters['field']
    fields = operation_parameters(case['template_id'], descriptors).get(operation_id, {})
    if field not in operation.fields or field not in fields:
        raise ValueError('Operation parameter is not implemented for this shared template')
    if fields[field] != parameters['old'] or type(fields[field]) is not type(parameters['old']):
        raise ValueError('Stale operation parameters')
    patch = {'template_id': case['template_id'], **parameters, 'evidence_refs': case['evidence_refs'],
             'reason': f"{case['case_id']}:{case['rule_id']}:{operation_id}"}
    validate_contract_patch(patch, profile=PROTOCOL)
    return patch


def build_cases(descriptors, reward, trajectories, replayed, *, min_evidence=3):
    """Executable, conservative observations; failures alone permit no edit."""
    from .diagnose import phase_order_witnesses
    from .workflow import _physical_labels

    grouped = defaultdict(list)
    coverage = defaultdict(dict)
    phase_summary = []
    outcomes = defaultdict(lambda: {'episodes': 0, 'native_final_successes': 0, 'unknown': 0})
    for identity, rows in trajectories.items():
        if identity not in replayed or not rows:
            continue
        task = rows[0]['task_id']
        descriptor = descriptors[task]
        stages = {s['id']: s for s in descriptor['stages']}
        labels = _physical_labels(descriptor, rows)
        order = phase_order_witnesses(descriptor, reward, rows)
        initial = str(rows[0].get('init_index', content_hash(rows[0]['state'])))
        unit = task + '|' + initial
        outcomes[unit]['episodes'] += 1
        if 'native_success' not in rows[-1]:
            outcomes[unit]['unknown'] += 1
        else:
            outcomes[unit]['native_final_successes'] += int(bool(rows[-1]['native_success']))
        raw = {row['evidence_ref']: row for row in rows}
        entered, succeeded, distances = set(), set(), defaultdict(list)
        phase_counts = defaultdict(dict)

        def observe(rule_id, sid, measurement, phase=None):
            c = stages[sid]['constraint']
            grouped[(c['phase_contract']['template_id'], rule_id, phase or RULES[rule_id].phase)].append({
                'task_id': task, 'stage_id': sid, 'independent_initial': unit,
                'evidence_ref': measurement['evidence_ref'], 'trajectory': identity,
                'control_step': measurement['control_step']})

        for measurement in replayed[identity]:
            row = raw[measurement['evidence_ref']]
            for sid, result in measurement['constraints'].items():
                c = stages[sid]['constraint']; contract = c.get('phase_contract')
                if not contract:
                    continue
                d = result['details']; op = c['operator']
                eligible = all(dep in measurement['completed_stages'] for dep in stages[sid]['depends_on'])
                if eligible:
                    entered.add(sid)
                    for phase, entry, exit_condition in phase_evidence(c, d, row['state']):
                        count = phase_counts[sid].setdefault(phase, {'entered_steps': 0, 'satisfied_steps': 0})
                        count['entered_steps'] += int(entry)
                        count['satisfied_steps'] += int(entry and exit_condition)
                if labels.get((measurement['evidence_ref'], sid)) is True:
                    succeeded.add(sid)
                if op == 'joint_target' and d.get('joint_target_satisfied'):
                    succeeded.add(sid)
                witness = order.get((measurement['evidence_ref'], sid), {})
                if witness.get('dependencies_satisfied') is False and result['score'] > 1e-6:
                    observe('dependency_bypass', sid, measurement)
                if not eligible:
                    continue  # An unreachable successor is not an independent stall.
                pairs = [('closure_gate', 'closure_reward'), ('lift_gate', 'lift_reward'),
                         ('motion_gate', 'joint_motion_reward'), ('release_gate', 'release_reward'),
                         ('settling_gate', 'settling_reward')]
                if any(g in d and not d[g] and d.get(term, 0.) > 1e-8 for g, term in pairs):
                    observe('gate_leak', sid, measurement)
                if d.get('premature_closure') and not d.get('completion_retained'):
                    observe('premature_closure', sid, measurement)
                if d.get('lost_hold') and not d.get('completion_retained'):
                    observe('hold_loss', sid, measurement)
                label = labels.get((measurement['evidence_ref'], sid))
                raw_complete = d.get('raw_complete', result['complete'])
                if op == 'grasp_lift' and label is True and not raw_complete:
                    if d.get('alignment_error_m', 0.) > contract['align_tolerance_m']:
                        observe('valid_grasp_rejected_alignment', sid, measurement)
                    elif d.get('hold_valid') and d.get('lift_m', 0.) < d.get('required_lift_m', 0.):
                        observe('valid_grasp_rejected_lift', sid, measurement)
                if op in ('on_support', 'in_region', 'directional_region'):
                    if label is False and raw_complete and not contract.get('full_footprint', True):
                        observe('footprint_bypass', sid, measurement)
                    if label is True and not raw_complete and d.get('footprint_error_m', 0.) > contract['footprint_tolerance_m']:
                        observe('valid_placement_rejected_footprint', sid, measurement)
                if op in ('grasp_lift', 'joint_target'):
                    distances[sid].append(d.get('alignment_error_m', 0.))
                if 'native_success' in row and bool(row['native_success']) != bool(measurement['instant_goal_satisfied']):
                    observe('goal_disagreement', sid, measurement)
        for sid, stage in stages.items():
            c = stage['constraint']; contract = c.get('phase_contract')
            if not contract:
                continue
            slot = coverage[contract['template_id']].setdefault(unit, {'entered': False, 'physical_success': False})
            slot['entered'] |= sid in entered
            slot['physical_success'] |= sid in succeeded
            stalled = sid in entered and sid not in succeeded and sid not in replayed[identity][-1]['completed_stages']
            if stalled:
                frontier = next((phase for phase, count in phase_counts[sid].items()
                                 if count['entered_steps'] and not count['satisfied_steps']), 'stage_exit')
                observe('stage_stall', sid, replayed[identity][-1], frontier)
                values = distances[sid]
                if len(values) >= 30 and min(values) > 4 * contract['approach_scale_m'] and values[-1] >= .95 * values[0]:
                    observe('distant_approach_stall', sid, replayed[identity][-1])
            phase_summary.append({'trajectory': identity, 'task_id': task, 'stage_id': sid,
                                  'template_id': contract['template_id'], 'entered': sid in entered,
                                  'independent_physical_success': sid in succeeded, 'stalled': stalled,
                                  'phases': phase_counts[sid]})
    cases = []
    for (template, rule_id, phase), evidence in sorted(grouped.items()):
        rule = RULES[rule_id]
        by_initial = {}
        for row in evidence:
            by_initial.setdefault(row['independent_initial'], row)
        case = {'case_id': 'case_' + content_hash([PROTOCOL, template, rule_id, phase])[:16],
                'rule_id': rule_id, 'template_id': template, 'phase_id': phase,
                'observation_hypothesis': rule.diagnosis,
                'regression_id': rule.regression, 'observations': len(evidence),
                'independent_initials': sorted(by_initial),
                'evidence_refs': [row['evidence_ref'] for row in list(by_initial.values())[:12]],
                'locations': sorted({(e['task_id'], e['stage_id']) for e in evidence}),
                'opportunity_units': copy.deepcopy(coverage[template]),
                'suggested_operations': list(rule.suggested_operations),
                'operation_parameters': operation_parameters(template, descriptors)}
        case['minimum_edit_evidence'] = min_evidence
        cases.append(case)
    return {'protocol': PROTOCOL, 'registry_hash': content_hash(registry()),
            'cases': cases, 'stage_diagnostics': phase_summary,
            'coverage': [{'template_id': template, 'units': units} for template, units in sorted(coverage.items())],
            'native_outcomes': dict(outcomes)}


def response_schema(contract):
    """Compact transport schema; compile_response checks case/argument joins.

    Do not expand case x operation x field combinations: real six-task batches
    otherwise exceed structured-output provider schema limits.
    """
    cases = contract['cases']
    parameters = {'type': 'object', 'additionalProperties': False, 'required': ['field', 'old', 'new'],
                  'properties': {'field': {'type': 'string', 'enum': sorted({f for op in OPERATIONS.values() for f in op.fields})},
                                 'old': {'type': ['number', 'boolean']}, 'new': {'type': ['number', 'boolean']}}}
    item = {'type': 'object', 'additionalProperties': False,
            'required': ['case_id', 'phase_id', 'diagnosis_id', 'operation_id', 'parameters', 'evidence_refs', 'reason', 'expected_effect'],
            'properties': {'case_id': {'type': 'string', 'enum': [c['case_id'] for c in cases]},
                           'phase_id': {'type': 'string', 'enum': list(PHASES)},
                           'diagnosis_id': {'type': 'string', 'enum': list(DIAGNOSES)},
                           'operation_id': {'type': 'string', 'enum': [*OPERATIONS, *NO_EDITS]},
                           'parameters': {'anyOf': [parameters, {'type': 'null'}]},
                           'evidence_refs': {'type': 'array', 'minItems': 1,
                                             'items': {'type': 'string', 'enum': sorted({r for c in cases for r in c['evidence_refs']})}},
                           'reason': {'type': 'string'}, 'expected_effect': {'type': 'string'}}}
    decisions = {'type': 'array', 'items': item} if cases else {
        'type': 'array', 'maxItems': 0,
        'items': {'type': 'object', 'properties': {}, 'required': [], 'additionalProperties': False}}
    return {'type': 'object', 'additionalProperties': False, 'required': ['summary', 'decisions'],
            'properties': {'summary': {'type': 'string'}, 'decisions': decisions}}


def compile_response(response, contract, descriptors):
    """Compile typed, agent-parameterized edits with complete case lineage."""
    import jsonschema
    jsonschema.Draft202012Validator(response_schema(contract)).validate(response)
    if contract['registry_hash'] != content_hash(registry()):
        raise ValueError('Feedback registry changed; re-observe before proposing')
    cases = {c['case_id']: c for c in contract['cases']}
    patches = []
    links = []
    for decision in response['decisions']:
        case = cases[decision['case_id']]; operation = decision['operation_id']
        if (len(set(decision['evidence_refs'])) != len(decision['evidence_refs']) or
                not set(decision['evidence_refs']) <= set(case['evidence_refs'])):
            raise ValueError('Evidence must belong to the linked case and be unique')
        if not decision['reason'].strip() or not decision['expected_effect'].strip():
            raise ValueError('Every operation requires reasoning and a testable expected effect')
        if (operation in NO_EDITS) != (decision['parameters'] is None):
            raise ValueError('Edit operations require parameters; non-edit decisions use null')
        link = {k: case[k] for k in ('case_id', 'rule_id', 'template_id', 'regression_id')}
        link.update({k: decision[k] for k in ('operation_id', 'phase_id', 'diagnosis_id', 'evidence_refs',
                                             'reason', 'expected_effect')})
        link['observed_phase_id'] = case['phase_id']
        link['validation'] = OPERATIONS[operation].validation if operation in OPERATIONS else 'observe_only'
        if operation not in NO_EDITS:
            if (contract.get('revision_policy', {}).get('mode') == 'trial_on_stagnation' and
                    len(case['independent_initials']) < case['minimum_edit_evidence']):
                raise ValueError('Trial needs the configured number of independent initial states for its linked case')
            patch = candidate_patch(case, operation, decision['parameters'], descriptors)
            patch.update(evidence_refs=decision['evidence_refs'], reason=decision['reason'])
            link.update(field=patch['field'], old=patch['old'], new=patch['new'])
            patches.append(patch)
        links.append(link)
    policy = contract.get('revision_policy', {})
    if policy.get('mode') == 'trial_on_stagnation':
        improving = set(policy.get('improving_templates', []))
        for link in links:
            if link['operation_id'] == 'keep' and link['template_id'] not in improving:
                raise ValueError('keep requires matched sustained improvement for this template; propose a testable trial or report a concrete measurement/interpreter gap')
        eligible = set(policy.get('trial_templates', []))
        addressed = {link['template_id'] for link in links if
                     link['operation_id'] in OPERATIONS or link['operation_id'] in
                     ('request_measurement_fix', 'request_interpreter_extension')}
        if eligible and not patches and not eligible <= addressed:
            raise ValueError('Stagnation cannot be dismissed as unlearned behavior: propose a bounded constraint trial or identify a concrete implementation/measurement gap')
    return {'decision': 'propose' if patches else 'no_change', 'diagnosis': response['summary'],
            'uncertainty': 'Typed candidate; evidence sufficiency and behavioral improvement require validation.',
            'patches': patches, 'chain_links': links, 'edit_profile': PROTOCOL}


def review_cases(parent, current):
    """Compare a fixed rule on matched initial states; missing evidence is unknown."""
    if parent['registry_hash'] != current['registry_hash']:
        raise ValueError('Regression must use the same frozen rule registry')
    now = {case['case_id']: case for case in current['cases']}
    coverage = defaultdict(dict)
    for case in current['cases']:
        coverage[case['template_id']].update(case['opportunity_units'])
    # A fully successful trial may have no cases. Keep coverage independently.
    for row in current.get('coverage', []):
        coverage[row['template_id']].update(row['units'])
    results = []
    regressions = []
    for unit, old in parent.get('native_outcomes', {}).items():
        new = current.get('native_outcomes', {}).get(unit)
        if new and not old['unknown'] and not new['unknown']:
            if new['native_final_successes'] / new['episodes'] < old['native_final_successes'] / old['episodes']:
                regressions.append(unit)
    for case in parent['cases']:
        observed = now.get(case['case_id'])
        available = coverage[case['template_id']]
        required = set(case['independent_initials'])
        tested = required & {u for u, v in available.items() if v['entered']}
        recurring = set(observed['independent_initials']) & required if observed else set()
        positive = {u for u in tested if available[u]['physical_success']}
        status = ('insufficient_evidence' if tested != required or not required else
                  'not_resolved' if recurring else
                  'resolved_on_tested_cases' if required <= positive else 'behavior_unverified')
        if regressions:
            status = 'regressed'
        results.append({'case_id': case['case_id'], 'regression_id': case['regression_id'],
                        'status': status, 'required_initials': sorted(required),
                        'tested_initials': sorted(tested), 'recurring_initials': sorted(recurring),
                        'positive_initials': sorted(positive), 'native_regressions': regressions})
    return results


def validate_typed_revision(before, after, reward, trajectories, *, min_evidence=3, allow_unproven_trial=False):
    """Validate composed edit types with explicit intermediate counterfactuals.

    Dependency, physical-predicate and score-scale edits can coexist. Separate
    replay checks attribute their effects; composition is not an edit ban.
    """
    from .workflow import validate_replay_revision
    stages = [('dependency', {'requires_completed_dependencies'}),
              ('physical', {f for op in OPERATIONS.values() for f in op.fields}
                           - {'requires_completed_dependencies', 'approach_scale_m'}),
              ('reward_mapping', {'approach_scale_m'})]
    current = copy.deepcopy(before)
    checks = []
    for kind, fields in stages:
        intermediate = copy.deepcopy(current)
        changed = False
        for task, descriptor in intermediate.items():
            for index, stage in enumerate(descriptor['stages']):
                contract = stage['constraint'].get('phase_contract', {})
                target = after[task]['stages'][index]['constraint'].get('phase_contract', {})
                for field in fields:
                    if field in target and contract.get(field) != target[field]:
                        contract[field] = target[field]
                        changed = True
        if not changed:
            continue
        result = (validate_shaping_revision(current, intermediate, reward, trajectories) if kind == 'reward_mapping'
                  else validate_replay_revision(current, intermediate, reward, trajectories,
                       min_evidence=min_evidence, allow_unproven_trial=allow_unproven_trial))
        checks.append({'component': kind, 'result': result})
        current = intermediate
    matches = current == after
    return {'passed': bool(checks) and matches and all(c['result']['passed'] for c in checks),
            'scope': 'composed_offline_counterfactuals', 'component_checks': checks,
            'all_changes_accounted_for': matches, 'online_learning_validated': False,
            'reason': 'Each edit component is tested against recorded physical evidence; behavior requires a trial.'}


def learning_trend(evaluations, descriptors, update, *, window=3, min_gain=0.01):
    """Fixed native metrics on matched task/init sets; shaped return is excluded.

    This is a scheduling heuristic, not statistical proof of improvement. A
    missing comparison never establishes an improving trend. Repeated worlds
    of the same initial configuration are averaged before comparing tasks.
    """
    selected = sorted((e for e in evaluations if e['update'] <= update), key=lambda e: e['update'])[-window:]
    tasks = {}
    for task in descriptors:
        points, identity = [], None
        for evaluation in selected:
            if selected and evaluation.get('independent_evaluator_hash') != selected[0].get('independent_evaluator_hash'):
                break
            row = next((r for r in evaluation['tasks'] if r['task_id'] == task), None)
            if row is None or any(e.get('physical_failure') for e in row.get('episodes', [])):
                break
            units = defaultdict(list)
            for episode in row.get('episodes', []):
                if 'init_index' not in episode or episode.get('physical_failure'):
                    continue
                units[str(episode['init_index'])].append(float(episode['native_success']))
            if not units:
                break
            ids = sorted(units)
            if identity is not None and ids != identity:
                break
            identity = ids
            points.append({'update': evaluation['update'], 'native_success':
                           sum(sum(v) / len(v) for v in units.values()) / len(units)})
        improving = (len(points) == window and all(b['native_success'] - a['native_success'] >= min_gain
                     for a, b in zip(points, points[1:])))
        tasks[task] = {'sustained_improvement': improving, 'points': points, 'initials': identity,
                       'reason': 'matched_native_success_increased_at_every_comparison' if improving else
                                 'insufficient_history_or_stagnation_or_regression'}
    templates = defaultdict(list)
    for task, descriptor in descriptors.items():
        for stage in descriptor['stages']:
            template = stage['constraint'].get('phase_contract', {}).get('template_id')
            if template and task not in templates[template]:
                templates[template].append(task)
    return {'mode': 'trial_on_stagnation', 'window': window, 'minimum_gain': min_gain,
            'metric': 'native_success_equal_weight_per_initial', 'tasks': tasks,
            'improving_templates': [template for template, ids in templates.items()
                                    if all(tasks[t]['sustained_improvement'] for t in ids)],
            'interpretation': 'Scheduling evidence only; offline acceptance does not establish learning improvement.'}


def validate_shaping_revision(before, after, reward, trajectories):
    """Scale edits cannot claim predicate repair; admit only a bounded trial."""
    from .diagnose import replay_constraint_trajectory
    from .revisions import _changed_paths
    errors, checked = [], 0
    changes = [path for task in before for path in _changed_paths(before[task], after[task])]
    if not changes or any(len(p) != 5 or p[0] != 'stages' or p[2:] != ('constraint', 'phase_contract', 'approach_scale_m')
                          for p in changes):
        return {'passed': False, 'scope': 'shaping_invariants_only', 'online_learning_validated': False,
                'errors': ['This validator applies only to approach distance scale changes.']}
    for identity, rows in trajectories.items():
        task = rows[0]['task_id']
        old = replay_constraint_trajectory(before[task], reward, rows)
        new = replay_constraint_trajectory(after[task], reward, rows)
        for a, b in zip(old, new):
            if a['instant_goal_satisfied'] != b['instant_goal_satisfied'] or a['completed_stages'] != b['completed_stages']:
                errors.append({'trajectory': identity, 'step': a['control_step'], 'kind': 'changed_goal_or_phase_completion'})
            for sid, m in b['constraints'].items():
                checked += 1
                d = m['details']; prior = a['constraints'][sid]
                if m['complete'] != prior['complete'] or not 0 <= m['score'] <= 1:
                    errors.append({'trajectory': identity, 'stage_id': sid, 'kind': 'completion_or_bounds'})
                for gate, component in [('closure_gate', 'closure_reward'), ('lift_gate', 'lift_reward'),
                                        ('motion_gate', 'joint_motion_reward'), ('release_gate', 'release_reward')]:
                    if gate in d and not d[gate] and d.get(component, 0.) > 1e-8:
                        errors.append({'trajectory': identity, 'stage_id': sid, 'kind': 'gate_violation'})
    return {'passed': bool(checked) and not errors, 'scope': 'shaping_invariants_only',
            'checked_stage_steps': checked, 'errors': errors, 'online_learning_validated': False,
            'reason': 'No predicate repair claimed; improvement must be measured after the bounded trial'}
