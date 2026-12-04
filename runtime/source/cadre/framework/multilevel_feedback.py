"""Opt-in, evidence-linked reward candidates for matched checkpoint trials."""
from __future__ import annotations

import copy
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .config import digest

POLICY_ID = 'multilevel_checkpoint_trials_v2'
# Once a branch promotes at update U, rivals stop at their first boundary >= U.
EARLY_STOP = 'matched_first_promotion_v1'
LEVELS = {1: 'parameters', 2: 'shaping_curve', 3: 'reward_structure', 4: 'current_course_redesign'}
# Structural L3 and isolated course-redesign L4.
LEVEL_SETS = ([3, 4],)


def options(cfg):
    from .parallel_trials import EXECUTIONS
    value = cfg.get('agent_runtime', {}).get('multilevel')
    if not value or not value.get('enabled'):
        return None
    if (value.get('policy_id') != POLICY_ID or value.get('levels') not in LEVEL_SETS
            or value.get('selection') != 'first_promotion_then_fixed_progress_v1'
            or value.get('execution') not in EXECUTIONS
            or value.get('max_trial_updates') != cfg['feedback']['trial_updates']):
        raise ValueError('Unsupported multilevel trial policy')
    from .parallel_trials import validate_policy
    validate_policy(cfg)
    if value.get('early_stop') not in (None, EARLY_STOP):
        raise ValueError('Unknown multilevel early stop')
    if value.get('early_stop'):
        from .parallel_trials import branch_topology
        if branch_topology(cfg)[0] != 1:
            raise ValueError('Matched early stop needs concurrent single-rank branches')
    return value


# The joint L3 request. (The L4 course redesign has its own isolated call.)
PROMPT = """Design one structural reward intervention for ONE evidence-linked
causal objective, using the same parent program and completed diagnosis.
This round has no L1 or L2: a change of existing soft coefficients/scales, or of continuous transforms, normalization or saturation alone, is classified as L1 or L2 and rejected.
L3 reward_structure: change soft gates, connected inputs or how soft
credits combine. Never change hard events, registers, task dependencies, success,
geometry, PPO, curriculum weights, reset rules or the interpreter.
Give one executable L3 candidate. With no defensible candidate
it must be not_applicable with an evidence-linked explanation, never a duplicate,
no-op or a mislabeled patch. Explain every diagnosed case in each submission;
unrelated or upstream-blocked cases may remain unchanged. Compare candidates on
the supplied fixed course target and budget; mechanism descriptions may differ.
All edits must affect the current
learner signal. Checks are []: independent tools admit each candidate afterwards.
Declare physical predictions, competing explanations and falsification, using
the supplied fixed target, effect threshold and finite budget. No candidate is
selected by the Agent. Admitted candidates train separately from identical policy
and optimizer state. First fixed promotion wins at matched PPO update;
otherwise compare fixed metrics at the budget limit. Ties prefer a simpler edit.
When escalation is active, at least one admitted learner-effective curve or
structural alternative must actually be tested. The admitted candidate and the separate L4
course redesign remain eligible to win under the same fixed empirical criteria.
Use the completed diagnosis and available physical interface to propose new
testable mechanisms. State missing evidence as limitations and competing
predictions. Do not replace candidates with evidence/profile actions or require
future unchanged-reward training before proposing a reward trial.
Follow submission_contract exactly. Copy parent_program_hash from the named
program's program_hash, never from the descriptor hash. Merge all operations for
one template into ONE edit. trial.changed_paths is the union of raw operation
JSON pointers, e.g. ["/outputs/score"], without template prefixes. Each revised
case's edit_paths must be pointers actually edited in that case's template.
Return English JSON matching the schema. Do not claim any trial has executed.
"""
# Appended when this round's earlier L3 candidates were rejected.
REJECTED_NOTE = """
rejected_candidates lists why this round's earlier L3 candidates were not admitted.
Submit a new candidate that avoids every listed cause; do not resubmit a rejected design.
"""
# Generations of a level after its first candidate in one round, until two levels are admitted.
REGENERATIONS_PER_LEVEL = 2


def proposal_levels(cfg):
    """Levels of the joint call; L4 has its own isolated call."""
    return [level for level in options(cfg)['levels'] if level < 4]


def prompt(levels):
    if levels != [3]:
        raise ValueError('CADRE proposes one L3 candidate per joint call')
    return PROMPT


def _expand(value, definitions, seen=()):
    if isinstance(value, dict):
        if set(value) == {'ref'} and value['ref'] in definitions:
            key = value['ref']
            if key in seen:
                raise ValueError('Cyclic reward helper graph')
            return _expand(definitions[key], definitions, (*seen, key))
        return {k: _expand(v, definitions, seen) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand(v, definitions, seen) for v in value]
    return value


def _constant(value):
    return isinstance(value, dict) and set(value) == {'const'} and type(value['const']) in (float, int)


def _signature(value, *, curve=False):
    if isinstance(value, list):
        return [_signature(v, curve=curve) for v in value]
    if not isinstance(value, dict):
        return value
    if _constant(value):
        return {'const': '<number>'}
    args, op = value.get('args', []), value.get('op')
    if op == 'where' and len(args) == 3:
        # Even a numeric soft gate adjustment changes conditional credit flow.
        return {'op': op, 'args': [args[0], *[_signature(v, curve=curve) for v in args[1:]]]}
    dynamic = [v for v in args if not _constant(v)]
    if op in ('add', 'mul') and len(dynamic) == 1:
        return _signature(dynamic[0], curve=curve)
    if op == 'div' and len(args) == 2 and _constant(args[1]):
        return _signature(args[0], curve=curve)
    if curve and op in ('sqrt', 'exp', 'log', 'abs', 'neg', 'tanh', 'sigmoid',
                        'pow', 'clamp', 'min', 'max') and len(dynamic) == 1:
        return _signature(dynamic[0], curve=True)
    return {k: _signature(v, curve=curve) for k, v in value.items()}


def effective_graph(descriptors, course):
    from cadre.feedback.program import programs
    from .course_reward import active_roots
    allowed = course.get('allowed_stage_ids')
    result = {}
    for template, row in programs(descriptors).items():
        if allowed is not None and not any(loc['stage_id'] in allowed for loc in row['locations']):
            continue
        program = row['program']
        result[template] = _expand(active_roots(program, course), program.get('definitions', {}))
    return result


NUMERIC_CURVE_OPS = {'add', 'sub', 'mul', 'div', 'neg', 'abs', 'sqrt', 'exp',
    'log', 'tanh', 'sigmoid', 'pow', 'clamp', 'min', 'max'}


def _parameter(value):
    """Frozen constraint reads are parameters, not additional physical inputs."""
    if _constant(value):
        return True
    if not isinstance(value, dict):
        return False
    if 'read' in value:
        return bool(value['read']) and value['read'][0] == 'constraint'
    return (value.get('op') in NUMERIC_CURVE_OPS and bool(value.get('args'))
            and all(_parameter(v) for v in value['args']))


def _anchor(value):
    if not isinstance(value, dict) or value.get('op') not in NUMERIC_CURVE_OPS:
        return value
    dynamic = [v for v in value.get('args', []) if not _parameter(v)]
    return _anchor(dynamic[0]) if len(dynamic) == 1 else value


def _univariate(value, anchor):
    if value == anchor:
        return True
    if _parameter(value):
        return True
    return (isinstance(value, dict) and value.get('op') in NUMERIC_CURVE_OPS
            and bool(value.get('args')) and all(_univariate(v, anchor) for v in value['args']))


def _curve_equivalent(old, new):
    """Recognize numeric remappings without changing inputs or conditional gates."""
    if old == new or (_constant(old) and _constant(new)):
        return True
    if isinstance(old, list) and isinstance(new, list):
        return len(old) == len(new) and all(_curve_equivalent(a, b) for a, b in zip(old, new))
    if not isinstance(old, dict) or not isinstance(new, dict):
        return False
    if old.get('op') == 'where' or new.get('op') == 'where':
        return (old.get('op') == new.get('op') == 'where'
            and old['args'][0] == new['args'][0]
            and _curve_equivalent(old['args'][1:], new['args'][1:]))
    if old.get('op') in NUMERIC_CURVE_OPS or new.get('op') in NUMERIC_CURVE_OPS:
        anchor = _anchor(old)
        if not _parameter(anchor) and _univariate(old, anchor) and _univariate(new, anchor):
            # Preserve the exact dynamic input. Numeric parameters are already
            # protected by the independent semantic scope check.
            return True
    return old.keys() == new.keys() and all(_curve_equivalent(old[k], new[k]) for k in old)


def classify(parent, candidate, course):
    old, new = effective_graph(parent, course), effective_graph(candidate, course)
    if old == new:
        return 0
    if _signature(old) == _signature(new):
        return 1
    return 2 if (_signature(old, curve=True) == _signature(new, curve=True)
                 or _curve_equivalent(old, new)) else 3


def proposal_schema(cases, context, *, escalation=None, evidence_refs=(), catalog=None, levels=(1, 2, 3)):
    from .constraint_search import _object, direct_submission_schema
    from .feedback_escalation import escalation_schema
    trial = escalation_schema(context, cases, ['unused'])['properties']['trial']
    nullable = lambda s: {'anyOf': [s, {'type': 'null'}]}
    item = _object({'level': {'type': 'integer', 'enum': list(levels)},
        'status': {'type': 'string', 'enum': ['proposed', 'not_applicable']},
        'reason': {'type': 'string', 'minLength': 12},
        'submission': nullable(direct_submission_schema(cases)), 'trial': trial})
    result = _object({'summary': {'type': 'string', 'minLength': 12},
        'causal_objective': {'type': 'string', 'minLength': 12},
        'case_ids': {'type': 'array', 'items': {'type': 'string', 'enum': sorted(cases)}, 'minItems': 1},
        'candidates': {'type': 'array', 'items': item, 'minItems': len(levels), 'maxItems': len(levels)}})
    # Surface existing admission constraints in the generation interface.
    props = item['properties']
    sub = props['submission']['anyOf'][0]['properties']
    pointer = {'type': 'string', 'pattern': '^/'}
    trial_props = props['trial']['anyOf'][0]['properties']
    trial_props['changed_paths'] = {**trial_props['changed_paths'], 'items': pointer}
    case_props = sub['case_revisions']['items']['properties']
    case_props['edit_paths'] = {**case_props['edit_paths'], 'items': pointer}
    edit = sub['response']['properties']['edits']['items']['properties']
    edit['operations']['items']['properties']['path'] = pointer
    if catalog:
        edit['template_id'] = {**edit['template_id'], 'enum': sorted(catalog)}
        edit['parent_program_hash'] = {**edit['parent_program_hash'],
            'enum': sorted({v['program_hash'] for v in catalog.values()})}
    return result


def submission_contract(catalog):
    return {'parent_hash_by_template': {t: row['program_hash'] for t, row in catalog.items()},
        'one_edit_per_template': True,
        'trial_changed_paths': 'Exact union of operations[].path; raw JSON pointers without template prefixes.',
        'case_edit_paths': 'Subset of operation paths for the case template; link edited templates to revise cases.',
        'example_changed_paths': ['/outputs/score'],
        'checks': 'Independent validation remains required; format correctness is not admission.'}


def submission_metadata_errors(value, catalog, cases):
    """Report all clerical inconsistencies before costly semantic validation."""
    errors = []
    for row in value.get('candidates', []):
        if row.get('status') != 'proposed' or not isinstance(row.get('submission'), dict):
            continue
        label = f'L{row.get("level")}'
        edits = row['submission'].get('response', {}).get('edits', [])
        seen, paths_by_template = set(), {}
        for edit in edits:
            template = edit['template_id']
            if template in seen:
                errors.append(f'{label}: duplicate template {template}; merge its operations into one edit.')
            seen.add(template)
            expected = catalog.get(template, {}).get('program_hash')
            if expected != edit['parent_program_hash']:
                errors.append(f'{label} {template}: parent_program_hash expected {expected!r}, got {edit["parent_program_hash"]!r}.')
            paths_by_template.setdefault(template, set()).update(op['path'] for op in edit['operations'])
        paths = set().union(*paths_by_template.values()) if paths_by_template else set()
        trial = row.get('trial')
        if isinstance(trial, dict) and set(trial['changed_paths']) != paths:
            errors.append(f'{label}: trial.changed_paths expected {sorted(paths)!r}, got {trial["changed_paths"]!r}; no template prefixes.')
        for case in row['submission'].get('case_revisions', []):
            if case['decision'] == 'revise' and case['case_id'] in cases:
                allowed = paths_by_template.get(cases[case['case_id']]['template_id'], set())
                if not case['edit_paths'] or not set(case['edit_paths']) <= allowed:
                    errors.append(f'{label} {case["case_id"]}: edit_paths must use actual template paths {sorted(allowed)!r}.')
    return errors


def validate_proposal(value, schema, parent, cases, evidence, context, levels=(1, 2, 3)):
    import jsonschema
    from cadre.feedback import program as protocol
    from .agent_feedback import check_scope
    jsonschema.validate(value, schema)
    if sorted(row['level'] for row in value['candidates']) != list(levels):
        raise ValueError('Exactly one candidate or explicit exclusion per level is required')
    outcomes, hashes = {}, set()
    for row in value['candidates']:
        if row['status'] == 'not_applicable':
            if row['submission'] is not None or row['trial'] is not None:
                raise ValueError('An excluded level cannot contain a patch or trial')
            continue
        sub, trial = row['submission'], row['trial']
        if sub is None or trial is None or sub['response']['decision'] != 'revise':
            raise ValueError('A proposed level requires an actual revision and bounded trial')
        revised, deltas = protocol.apply_response(sub['response'], parent, evidence, require_checks=False)
        check_scope(parent, revised, context)
        from .reward_trial_review import reject_repeated_trial
        reject_repeated_trial(revised, context)
        level = classify(parent, revised, context['current_course'])
        if level != row['level'] or not deltas or digest(revised) in hashes:
            raise ValueError(f'Candidate is duplicate, unused or mislabeled: declared {row["level"]}, actual {level}')
        hashes.add(digest(revised))
        revisions = sub['case_revisions']
        if len(revisions) != len(cases) or {r['case_id'] for r in revisions} != set(cases):
            raise ValueError('Each alternative must cover every diagnosed case once')
        edits = {e['template_id']: e for e in sub['response']['edits']}
        changed = {d['template_id'] for d in deltas}
        declared = {cases[r['case_id']]['template_id'] for r in revisions if r['decision'] == 'revise'}
        if declared != changed:
            raise ValueError('Edited templates need linked revised-case decisions')
        paths = {op['path'] for edit in edits.values() for op in edit['operations']}
        if set(trial['changed_paths']) != paths:
            raise ValueError('Trial must declare all submitted edit paths')
        for r in revisions:
            if any(not r[k].strip() for k in ('observation', 'hypothesis', 'reason', 'phase_expectation',
                                              'native_expectation', 'falsification')):
                raise ValueError('Every case requires facts, mechanism and testable predictions')
            if r['decision'] == 'revise':
                ops = edits[cases[r['case_id']]['template_id']]['operations']
                if not r['edit_paths'] or not set(r['edit_paths']) <= {op['path'] for op in ops}:
                    raise ValueError('Case edit paths must refer to its actual patch')
        outcomes[row['level']] = (revised, deltas)
    return outcomes


def run_proposal(cfg, destination, descriptors, reward, packet, evidence, *, proposal=None, generate=(3, 4),
                 rejections=None):
    """Generate this round's candidates of the `generate` levels; `rejections` lists why a level's earlier candidates failed."""
    from .constraint_search import call_agent
    from .agent_feedback import write
    options(cfg)
    destination = Path(destination)
    cases = {c['case_id']: {**copy.deepcopy(c), 'task_id': r['task_id']}
             for r in packet['temporal_reviews'] for c in r['diagnosis']['cases']}
    write(destination/'cases.json', cases, immutable=True)
    write(destination/'parent_descriptors.json', descriptors, immutable=True)
    update = max(p['update'] for p in packet['learning_history'])
    context = cfg['_agent_context']
    escalation = cfg.get('_feedback_escalation', {})
    limits = {'fixed_target': context['current_course']['target'],
        'minimum_effect_delta': cfg['curriculum']['min_effect_delta'],
        'trial_updates': cfg['feedback']['trial_updates'], 'min_post_evaluations': 3}
    from cadre.feedback.program import programs
    catalog = programs(descriptors)
    levels = proposal_levels(cfg)
    schema = proposal_schema(cases, limits, escalation=escalation, evidence_refs=evidence, catalog=catalog, levels=levels)
    compact = {k: copy.deepcopy(packet[k]) for k in ('protocol', 'language', 'independent_success', 'temporal_reviews', 'learning_history',
        'curriculum_context', 'prior_trial_review', 'state_schema_example', 'state_notes') if k in packet}
    from .course_reward import active_roots
    compact.update(programs=catalog, trial_limits=limits, submission_contract=submission_contract(catalog),
        active_course_outputs={t: active_roots(v['program'], context['current_course'])
            for t, v in programs(descriptors).items()},
        physical_evidence=[{k: r[k] for k in ('evidence_ref', 'task_id', 'update', 'control_step') if k in r}
                           for r in evidence.values()],
        evidence_scope='Reference catalog; full physical observations are in the supplied completed diagnoses.')
    def validate(value):
        assembled = validate_proposal(value, schema, descriptors, cases, evidence, context, levels)
        tested = set(cfg.get('_retry_experience', {}).get('tested_descriptor_hashes', []))
        if any(digest(revised) in tested for revised, _ in assembled.values()):
            raise ValueError('Candidate repeats a previously tested failed reward; use the reviewed outcomes to generate a new intervention')
        return assembled
    def assemble_submission(value):
        metadata_errors = submission_metadata_errors(value, catalog, cases)
        if metadata_errors:
            raise ValueError('Submission metadata errors: ' + '; '.join(metadata_errors))
        return validate(value)
    from .course_redesign import run as redesign
    from .feedback_errors import FeedbackUnavailableError
    rejections = rejections or {}
    if rejections.get(3):
        compact['rejected_candidates'] = rejections[3]
    objective = 'Improve fixed ' + limits['fixed_target'] + ' success while retaining prerequisite abilities.'
    def declined(level, exc):
        return {'level': level, 'status': 'not_applicable', 'reason': 'Generation rejected: ' + str(exc)}
    def obtain():
        if proposal is None:
            text = prompt(proposal_levels(cfg)) + (REJECTED_NOTE if rejections.get(3) else '')
            return call_agent({**cfg, "_agent_stage": "reward-revise"}, destination/'direct_submission', text, compact, schema, [], assemble_submission)
        value = copy.deepcopy(proposal)
        assemble_submission(value)
        write(destination/'direct_submission/imported_response.json', value, immutable=True)
        return value
    def generate_l4():
        try:
            return redesign(cfg, destination, descriptors, packet, evidence, cases, limits, objective,
                            rejected=rejections.get(4))
        except FeedbackUnavailableError as exc:
            if exc.kind != 'response_validation_exhausted':
                raise
            return declined(4, exc), None
    # L4 starts independently in both ordinary and escalated rounds; an L3 response
    # never suppresses its isolated generation call.
    value = {'candidates': [], 'summary': '', 'causal_objective': objective}
    assembled = {}
    fourth = generated = None
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(generate_l4) if 4 in generate else None
        try:
            if 3 in generate:
                try:
                    value = obtain()
                    assembled = validate(value)
                except FeedbackUnavailableError as exc:
                    if exc.kind != 'response_validation_exhausted':
                        raise
                    value['candidates'].append(declined(3, exc))
        finally:
            if future is not None:
                fourth, generated = future.result()
    if fourth is not None:
        value['candidates'].append(fourth)
    if generated is not None:
        if effective_graph(generated[0], context['current_course']) in [
                effective_graph(c[0], context['current_course']) for c in assembled.values()]:
            fourth.update(status='not_applicable', reason='Course redesign duplicates another candidate')
        else:
            assembled[4] = generated
    candidates = []
    for row in sorted(value['candidates'], key=lambda r: r['level']):
        folder = destination/'candidates'/f'L{row["level"]}'
        write(folder/'proposal.json', row, immutable=True)
        if row['level'] not in assembled:
            candidates.append({'level': row['level'], 'status': 'not_applicable', 'reason': row['reason']})
            continue
        revised, deltas = assembled[row['level']]
        write(folder/'candidate_descriptors.json', revised, immutable=True)
        write(folder/'delta.json', deltas, immutable=True)
        sub = row['submission']
        report = {'update': update, 'status': 'accepted_for_trial', 'level': row['level'],
            'trial_id': f'update_{update:06d}_L{row["level"]}_{digest(revised)[:16]}',
            'descriptors': str(folder/'candidate_descriptors.json'), 'descriptor_hash': digest(revised),
            'parent_descriptor_hash': digest(descriptors), 'case_ids': sorted(cases),
            'expected_outcomes': [{k: r[k] for k in ('case_id', 'phase_expectation', 'native_expectation', 'falsification')}
                                  for r in sub['case_revisions']],
            'escalation_plan': {'action': 'propose_bounded_trial', 'trial': row['trial']},
            'escalation_level': escalation.get('level', 0),
            'selection_eligible': True,
            'design_source': row.get('design_source', 'parent_program_revision'),
            'actual_intervention_level': row.get('actual_intervention_level', row['level']),
            'proposal': str(folder/'proposal.json'), 'artifact_dir': str(folder)}
        candidates.append(report)
    return {'update': update, 'status': 'multilevel_proposed', 'candidates': candidates,
        'summary': value['summary'], 'causal_objective': value['causal_objective'],
        'case_ids': sorted(cases), 'method_hash': packet['method_hash'], 'descriptor_hash': digest(descriptors),
        'parent_descriptor_hash': digest(descriptors), 'validation_mode': 'direct_submit_v1',
        'trial_id': None, 'comparison_policy': POLICY_ID}


def admit(cfg, destination, report, parent, reward, trajectories, histories, packet):
    """Admit this round's candidates; a level without an admitted candidate is generated again.

    Each level gets up to REGENERATIONS_PER_LEVEL further generations, each told why the
    level's earlier candidates were rejected. The comparison then runs with every admitted
    candidate (one or two); with none, the round keeps the current reward.
    """
    from .agent_feedback import finish_round, read, review_previous, write
    destination = Path(destination)
    escalation = bool(cfg.get('_feedback_escalation', {}).get('active'))
    admitted, rejected = [], {}

    def check(candidates):
        for candidate in candidates:
            if candidate['status'] == 'not_applicable':
                rejected.setdefault(candidate['level'], []).append(candidate.get('reason', 'not applicable'))
                continue
            folder = Path(candidate['artifact_dir'])
            checked = finish_round(cfg, folder, candidate, parent, reward, trajectories, histories, packet)
            checked['agent_context'] = str(destination/'agent_context.json')
            if checked.get('admission_status') == 'trial_permitted':
                course = cfg['_agent_context']['current_course']
                revised = read(checked['descriptors'])
                actual = classify(parent, revised, course)
                if checked.get('actual_intervention_level', actual) != actual:
                    checked.update(admission_status='rejected',
                                   reason='Declared intervention level differs from its effective learner graph')
                elif effective_graph(revised, course) in [effective_graph(read(r['descriptors']), course) for r in admitted]:
                    checked.update(admission_status='rejected', reason='Candidate duplicates an admitted candidate')
                else:
                    checked.update(actual_intervention_level=actual, selection_eligible=True)
                    admitted.append(checked)
            if checked.get('admission_status') != 'trial_permitted':
                rejected.setdefault(candidate['level'], []).append(
                    f"{checked.get('admission_status') or checked.get('status')}: {checked.get('reason', '')}".rstrip(': '))
            write(folder/'report.json', checked, immutable=True)

    def strong(row):
        return row.get('actual_intervention_level', row['level']) >= 2

    def missing():
        levels = sorted(options(cfg)['levels'])
        if escalation and not any(strong(r) for r in admitted):
            return [level for level in levels if not any(strong(r) and r['level'] == level for r in admitted)]
        return [level for level in levels if level not in {r['level'] for r in admitted}]

    check(report['candidates'])
    evidence = {row['evidence_ref']: row for row in packet.get('physical_evidence', [])}
    regenerations = []
    for attempt in range(1, REGENERATIONS_PER_LEVEL+1):
        levels = missing()
        if not levels:
            break
        reasons = {level: list(rejected.get(level, [])) for level in levels}
        extra = run_proposal(cfg, destination/'regenerations'/f'attempt_{attempt:02d}', parent, reward, packet,
                             evidence, generate=levels, rejections=reasons)
        regenerations.append({'attempt': attempt, 'levels': levels, 'rejections': reasons,
                              'candidates': [c.get('trial_id') or c['level'] for c in extra['candidates']]})
        report['candidates'] = [*report['candidates'], *extra['candidates']]
        check(extra['candidates'])
    if escalation and not any(strong(r) for r in admitted):
        # Escalation needs a tested structural alternative; weaker candidates alone are not compared.
        admitted = []
    stronger = [r for r in admitted if strong(r)]
    report['candidate_regenerations'] = regenerations
    report['rejections'] = rejected
    request = cfg['_agent_diagnosis']
    report.update(diagnosis_completed=True, diagnosis_request_id=request['request_id'],
        evidence_cutoff_update=max(h['report']['update'] for h in histories),
        agent_context=str(destination/'agent_context.json'),
        agent_context_hash=cfg['_agent_context']['context_hash'],
        feedback_escalation=cfg.get('_feedback_escalation'),
        decision='compare_reward_candidates' if admitted else 'keep',
        status='comparison_ready' if admitted else 'no_change',
        admission_status='comparison_permitted' if admitted else 'not_requested',
        activation_status='not_activated', online_learning_validated=False,
        admitted_candidates=admitted, expected_outcomes=[],
        stronger_test_requirement={'required': bool(cfg.get('_feedback_escalation', {}).get('active')),
            'minimum_actual_intervention_level': 2, 'admitted_levels': [r['level'] for r in stronger],
            'verified_executed': False})
    if admitted:
        report['comparison_result'] = str(destination/'comparison_result.json')
    else:
        report.pop('comparison_result', None)
    report.update(review_previous(cfg, destination, report['update'], histories, packet))
    evidence_review = cfg['_agent_context'].get('pending_evidence_review')
    if evidence_review:
        report['prior_evidence_review'] = copy.deepcopy(evidence_review)
    write(destination/'multilevel_candidates.json', report, immutable=True)
    return report
