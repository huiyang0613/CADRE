"""Evidence-first design of one course's reward, without prior reward programs."""
from __future__ import annotations

import copy
import json
import re
from pathlib import Path

from .config import digest
from .course_reward import active_roots, check_locality, course_alias, declared

PROFILE = 'isolated_course_redesign_v1'
PROMPT = """Design a new reward for ONLY the supplied current curriculum course.
Use the fixed task obligations, physical measurement interface, failure traces,
and prior predictions/outcomes. Prior hypotheses are fallible, not ground truth.
You have not received the old reward implementation or other candidates. Do not
reconstruct or request them. Do not redesign the task, curriculum or other courses.
Create fresh pure expressions using state/initial measurements and your own named
helpers. Never read base reward values, old definitions/registers or stage scores.
Keep hard events, native success, task dependencies, reset, PPO and termination
fixed. The compiler installs the outputs only for this course; other course signals
must remain exactly unchanged. Outputs are finite scalar [N] values in [0,1].
Prefix credit weights, potential difference and completion bonus remain fixed.
Explain physical predictions, alternatives, failure conditions and unavailable
measurements. A hypothesis can justify a bounded trial without a proven reward bug.
Use only supplied evidence IDs. No tools, files, prior sessions or invented trials.
Return English JSON. If no defensible design is possible, return not_applicable
with the exact missing evidence/interface and null trial, empty rewards/case revisions.
"""
# Appended when this round's earlier redesigns were rejected.
REJECTED_NOTE = """
rejected_designs lists why this round's earlier course redesigns were not admitted.
Write a new design that avoids every listed cause; do not resubmit a rejected design.
"""


def _pick(value, keys):
    return {k: copy.deepcopy(value[k]) for k in keys if k in value}


def _history(prior):
    """Keep experience and frozen tests, never patches or expression trees."""
    result = []
    for task, context in (prior or {}).items():
        for entry in context.get('entries', []):
            summary = entry.get('summary')
            trials = (summary.get('reviewed_trials',summary.get('controlled_trials',[]))
                if isinstance(summary,dict) else [])
            controlled = bool(trials)
            result.append({'task_id': task, **_pick(entry, ('event_id', 'update', 'decision', 'status', 'trial_id', 'trial_status')),
                'attempt_summary': summary if isinstance(summary, str) else _pick(summary or {},
                    ('comparison', 'selected_level', 'observations', 'attribution')),
                'prior_issue_reviews': [_pick(review, ('case_id', 'task_id', 'resolution', 'criterion_comparison'))
                    for review in entry.get('prior_issue_reviews', []) if isinstance(review, dict)],
                'trial_review': _pick(entry.get('trial_review') or {},
                    ('status', 'outcome', 'observable_trial_assessment', 'physical_prediction_outcome')),
                'tested_predictions': [_pick(trial, ('level', 'outcome', 'prediction', 'candidate_updates',
                    'candidate_end_update', 'matched_updates', 'target', 'candidate_grasp_rate',
                    'control_grasp_rate', 'reference_grasp_rate', 'grasp_delta', 'minimum_alignment_delta',
                    'selected_updates', 'evidence_design', 'declared_max_updates', 'full_declared_budget_completed',
                    'primary_rate', 'effect_delta', 'retention_delta', 'rates', 'promoted',
                    'failure_reasons', 'competing_explanation', 'falsification')) for trial in trials],
                'cases': [{**_pick(case, ('case_id', 'stage_id', 'classification', 'physical_observation',
                    'alternative_causes') if controlled else ('case_id', 'stage_id', 'classification',
                    'physical_observation', 'hypothesis', 'alternative_causes', 'expected_online_effect')),
                    'prediction': _pick(case.get('revision') or {},
                        ('decision', 'reason', 'phase_expectation', 'native_expectation', 'falsification'))}
                    for case in entry.get('cases', [])]})
    return result


def make_packet(cfg, descriptors, packet, evidence, cases, limits, objective):
    from .agent_feedback import memory_context
    from cadre.feedback.program import programs
    from cadre.rewards.program import language_spec
    course = cfg['_agent_context']['current_course']
    index = course['course_index']
    allowed = set(course.get('allowed_stage_ids') or [])
    templates = []
    for template, row in programs(descriptors).items():
        if not all(loc['stage_id'] in allowed for loc in row['locations']):
            continue
        templates.append({'template_id': template, 'locations': row['locations'],
            'required_outputs': list(active_roots(row['program'], course))})
    contracts = []
    # This adapter exposes physical contract values, not soft scales or programs.
    physical_keys = ('open_min_fraction', 'align_tolerance_m', 'stable_grasp_steps',
        'relative_motion_tolerance_m', 'lift_min_m', 'lift_fraction', 'closure_min_travel_m',
        'enclosure_tolerance_m', 'jaw_max_opening_m', 'interaction_regions', 'requires_grasp',
        'carry_requires_hold', 'require_open_before_close', 'requires_phase_prerequisites',
        'requires_completed_dependencies', 'release_sequence', 'release_alignment_site',
        'release_alignment_margin_m', 'release_max_height_above_site_m',
        'release_max_horizontal_speed_m_s')
    for task, descriptor in descriptors.items():
        contracts.append({'task_id': task, 'instruction': descriptor['instruction'],
            'stages': [{**_pick(stage, ('id', 'description', 'depends_on')),
                'physical_obligations': _pick(stage['constraint'], ('operator', 'subject', 'reference',
                    'coordinate_frame', 'geometry_source', 'completion_evidence')),
                'fixed_parameters': _pick(stage['constraint'].get('phase_contract', {}), physical_keys)}
                for stage in descriptor['stages']]})
    refs = {ref for case in cases.values() for ref in case.get('evidence_refs', [])}
    rows = [row for row in packet.get('physical_evidence', []) if isinstance(row, dict)
            and row.get('evidence_ref') in evidence and (not refs or row['evidence_ref'] in refs)]
    if not rows:
        rows = [row for row in evidence.values() if 'state' in row]
    rows.sort(key=lambda r: (r.get('update', 0), r.get('evidence_ref', '')))
    # A declared deterministic sample, not an implicit token truncation. Include
    # adjacent observations where available so motion is not inferred from a pose.
    groups = {}
    for row in rows:
        groups.setdefault((row.get('task_id'), row['evidence_ref'].rsplit(':', 1)[0]), []).append(row)
    selected = []
    for group in groups.values():
        group.sort(key=lambda r: r.get('control_step', 0))
        anchors = {0, max(0, len(group)//2-1), max(0, len(group)-2)}
        selected.extend(group[i] for i in sorted({j for a in anchors for j in (a, a+1) if j < len(group)}))
    physical = [_pick(row, ('evidence_ref', 'task_id', 'update', 'control_step', 'action', 'state',
        'native_success', 'terminated', 'truncated')) for row in selected]
    from .no_diagnosis import enabled as undiagnosed
    blind = undiagnosed(cfg)
    if blind:
        # The ablation supplies the numeric evaluation record, which is also what an edit may cite.
        physical = [_pick(row, ('evidence_ref', 'task_id', 'update', 'control_step', 'evaluation_record'))
                    for row in evidence.values()]
    if not physical:
        raise ValueError('Course redesign requires actual physical trajectory observations')
    prior = _history(memory_context(cfg, list(descriptors)))
    language = language_spec()
    language.update(roots=['state', 'initial'], temporal_semantics='No new or existing registers are exposed.',
        base='Unavailable in this isolated design.', dependencies='Fixed; not part of the generated artifact.')
    value = {'input_profile': PROFILE, 'task_requirements': contracts,
        'current_course': _pick(course, ('course', 'course_index', 'target', 'allowed_stage_ids',
            'training_objective', 'reference_descriptor_hash', 'evaluation_protocol_hash',
            'full_task_reward_handoff')),
        'interfaces': {'language': language, 'templates': templates,
            'state_schema_example': copy.deepcopy(packet['state_schema_example']),
            'state_notes': packet.get('state_notes'),
            'initial_schema': {'bodies': {name: {'bottom_z': 'scalar_m', 'height': 'scalar_m'}
                for name in packet['state_schema_example'].get('bodies', {})}},
            'initial_semantics': ('Only the declared per-body reset constants are exposed: bottom_z '
                'is the world-space lower bound at reset; height is the reset vertical extent. '
                'initial is not a copy of state. Initial poses, corners, gripper fields and mutable '
                'grasp histories are unavailable to course redesign.'),
            'independent_success': copy.deepcopy(packet.get('independent_success'))},
        'failure_evidence': physical,
        'sampling': {'policy': 'numeric_record_only' if blind else 'first_middle_last_adjacent_pairs_per_cited_trajectory',
            'available_rows': len(rows), 'delivered_rows': len(physical), 'whole_trajectory_delivered': len(rows) == len(physical)},
        'observations': [_pick(c, ('case_id', 'task_id', 'stage_id', 'template_id', 'classification',
            'physical_observation', 'alternative_causes')) for c in cases.values()],
        'prior_experience': prior,
        'prior_trial_outcome': _pick(packet.get('prior_trial_review') or {},
            ('status', 'update', 'outcome', 'observable_trial_assessment', 'physical_prediction_outcome')),
        'fixed_metrics': _pick(course, ('tasks', 'original_tasks')),
        'trial_limits': copy.deepcopy(limits), 'causal_objective': objective,
        'rules': copy.deepcopy(cfg['_agent_context'].get('rules', {})),
        'scope': {'course': course['course'], 'other_courses_editable': False,
            'task_strategy_revision': copy.deepcopy(cfg['_agent_context'].get('task_strategy_revision')),
            'old_reward_implementation_supplied': False, 'other_candidate_implementations_supplied': False}}
    return value


PACKET_FIELDS = {'input_profile', 'task_requirements', 'current_course', 'interfaces', 'failure_evidence',
                 'sampling', 'observations', 'prior_experience', 'prior_trial_outcome', 'fixed_metrics',
                 'trial_limits', 'causal_objective', 'scope', 'rules'}
# Present only when this round's earlier redesigns were rejected.
OPTIONAL_PACKET_FIELDS = {'rejected_designs'}


def transport_context(cfg, packet):
    """Called instead of normal context injection, including on retries."""
    from .bounded_evidence import measure_request
    from .agent_memory import MemoryBudgetExceeded
    fields = set(packet) - OPTIONAL_PACKET_FIELDS
    if packet.get('input_profile') != PROFILE or fields != PACKET_FIELDS:
        raise ValueError('Isolated design packet differs from its approved field allowlist')
    # The normal memory archive is neither inserted nor provided as a tool.
    tokens = measure_request(json.dumps(packet['prior_experience']), {})['text_tokens']
    limit = cfg.get('agent_runtime', {}).get('memory', {}).get('token_budget', 12000)
    if tokens > limit:
        raise MemoryBudgetExceeded('Projected course-design experience exceeds its independent memory budget')
    from .stage_skills import model_rules
    selected = model_rules(cfg, "course-reward-redesign")
    result = copy.deepcopy(packet)
    if selected is not None:
        result["rules"] = selected
    return result


def schema(cases, limits):
    from .constraint_search import _object, direct_submission_schema
    from .feedback_escalation import escalation_schema
    trial = copy.deepcopy(escalation_schema(limits, cases, ['unused'])['properties']['trial'])
    spec = trial['anyOf'][0]
    spec['properties'].pop('changed_paths'); spec['required'].remove('changed_paths')
    revisions = copy.deepcopy(direct_submission_schema(cases)['properties']['case_revisions'])
    revisions['items']['properties'].pop('edit_paths'); revisions['items']['required'].remove('edit_paths')
    text = {'type': 'string', 'minLength': 12}
    named = _object({'name': {'type': 'string', 'pattern': '^[A-Za-z][A-Za-z0-9_]{0,31}$'},
                     'expression_json': {'type': 'string', 'minLength': 2}})
    reward = _object({'template_id': {'type': 'string'}, 'hypothesis': text,
        'alternatives': text, 'expected_online_effect': text,
        'evidence_refs': {'type': 'array', 'items': {'type': 'string'}, 'minItems': 1},
        'helpers': {'type': 'array', 'items': named}, 'outputs': {'type': 'array', 'items': named, 'minItems': 1}})
    return _object({'status': {'type': 'string', 'enum': ['proposed', 'not_applicable']},
        'reason': text, 'rewards': {'type': 'array', 'items': reward},
        'case_revisions': revisions, 'trial': trial,
        'unavailable_measurements': {'type': 'array', 'items': {'type': 'string'}}})


def compile_design(value, input_packet, parent, cases, evidence, context):
    """Bind hashes/paths outside the model; isolate helpers before admission."""
    from cadre.feedback import program as protocol
    from .agent_feedback import check_scope
    from .multilevel_feedback import classify
    if value['status'] == 'not_applicable':
        if value['rewards'] or value['case_revisions'] or value['trial'] is not None:
            raise ValueError('Excluded redesign must not contain a candidate or trial')
        return {'level': 4, 'status': 'not_applicable', 'reason': value['reason'], 'submission': None, 'trial': None}, None
    course = context['current_course']; index = course['course_index']
    interface = {t['template_id']: t for t in input_packet['interfaces']['templates']}
    catalog = protocol.programs(parent)
    edits, paths_by_template = [], {}
    for item in value['rewards']:
        template = item['template_id']
        if template not in interface or template in paths_by_template:
            raise ValueError('Redesign template is unavailable or duplicated')
        helpers = {p['name']: json.loads(p['expression_json']) for p in item['helpers']}
        outputs = {p['name']: json.loads(p['expression_json']) for p in item['outputs']}
        if len(helpers) != len(item['helpers']) or len(outputs) != len(item['outputs']):
            raise ValueError('Duplicate generated helper/output')
        if set(outputs) != set(interface[template]['required_outputs']):
            raise ValueError('Redesign must provide exactly the current-course output interface')
        prefix = 'fresh_' + digest([helpers, outputs])[:12] + '_'
        def rewrite(expr):
            if not isinstance(expr, dict):
                raise ValueError('Generated expressions must be objects')
            if 'ref' in expr:
                if expr['ref'] not in helpers:
                    raise ValueError('Old reward helpers are not an available interface')
                return {'ref': prefix+expr['ref']}
            if 'read' in expr:
                if not expr['read'] or expr['read'][0] not in ('state', 'initial'):
                    raise ValueError('Only physical state/initial reads are allowed')
                if 'corners_summary_only' in expr['read']:
                    raise ValueError('Packet summaries are not executable measurements')
                if expr['read'][0] == 'initial':
                    path = expr['read']
                    if (len(path) != 4 or path[1] != 'bodies'
                            or path[3] not in ('bottom_z', 'height') or not isinstance(path[2], str)):
                        raise ValueError('Initial read is outside the declared reset-constant interface')
                    for loc in catalog[template]['locations']:
                        stage = next(s for s in parent[loc['task_id']]['stages'] if s['id'] == loc['stage_id'])
                        constraint = stage['constraint']
                        role = path[2]
                        if role.startswith('$'):
                            fallback = {'$support': 'reference', '$interaction_body': 'subject'}
                            role = constraint.get(role[1:], constraint.get(fallback.get(role, '')))
                        if role not in input_packet['interfaces']['initial_schema']['bodies']:
                            raise ValueError('Initial body is unavailable in the declared reset-constant interface')
            return {k: [rewrite(v) for v in x] if k == 'args' else copy.deepcopy(x) for k, x in expr.items()}
        program = catalog[template]['program']
        ops = []
        for name, expr in helpers.items():
            key = prefix+name
            if key in program['definitions']:
                raise ValueError('Redesign helper collides with an existing implementation')
            ops.append({'op': 'add', 'path': '/definitions/'+key, 'value_json': json.dumps(rewrite(expr))})
        for name, expr in outputs.items():
            full_task = course['full_task']
            section, key = ('outputs', 'score') if full_task else ('diagnostics', course_alias(course, name))
            ops.append({'op': 'replace' if key in program.get(section, {}) else 'add',
                'path': f'/{section}/{key}', 'value_json': json.dumps(rewrite(expr))})
        paths_by_template[template] = [op['path'] for op in ops]
        edits.append({**_pick(item, ('template_id', 'hypothesis', 'alternatives', 'expected_online_effect', 'evidence_refs')),
            'parent_program_hash': catalog[template]['program_hash'], 'operations': ops, 'checks': []})
    sub = {'summary': value['reason'], 'response': {'summary': value['reason'], 'decision': 'revise', 'edits': edits,
                       'unavailable_measurements': value['unavailable_measurements']}, 'case_revisions': []}
    if len(value['case_revisions']) != len(cases) or {c['case_id'] for c in value['case_revisions']} != set(cases):
        raise ValueError('Redesign must account for each diagnosed case')
    for case in value['case_revisions']:
        paths = paths_by_template.get(cases[case['case_id']]['template_id'], [])
        if case['decision'] == 'revise' and not paths:
            raise ValueError('Revised case has no generated course reward')
        sub['case_revisions'].append({**case, 'edit_paths': paths if case['decision'] == 'revise' else []})
    linked = {cases[c['case_id']]['template_id'] for c in value['case_revisions'] if c['decision'] == 'revise'}
    if linked != set(paths_by_template):
        raise ValueError('Every new course reward needs a revised case')
    revised, deltas = protocol.apply_response(sub['response'], parent, evidence, require_checks=False)
    check_scope(parent, revised, context); check_locality(parent, revised, course)
    actual = classify(parent, revised, course)
    if not actual:
        raise ValueError('Course redesign has no learner-effective change')
    from .reward_trial_review import reject_repeated_trial
    reject_repeated_trial(revised, context)
    if value['trial'] is None:
        raise ValueError('Redesign needs a bounded trial')
    trial = {**value['trial'], 'changed_paths': [p for paths in paths_by_template.values() for p in paths]}
    return {'level': 4, 'status': 'proposed', 'reason': value['reason'], 'submission': sub, 'trial': trial,
            'design_source': PROFILE, 'actual_intervention_level': actual}, (revised, deltas)


def run(cfg, destination, parent, packet, evidence, cases, limits, objective, *, rejected=None):
    import jsonschema
    from .temporal_evidence import call_agent
    from .agent_feedback import write
    folder = Path(destination)/'course_redesign'
    inputs = make_packet(cfg, parent, packet, evidence, cases, limits, objective)
    prompt = PROMPT
    if rejected:
        # Only this call's own earlier rejections; no other candidate is shown.
        inputs['rejected_designs'] = list(rejected)
        prompt = PROMPT + REJECTED_NOTE
    response_schema = schema(cases, limits)
    def validate(value):
        jsonschema.validate(value, response_schema)
        return compile_design(value, inputs, parent, cases, evidence, cfg['_agent_context'])
    # No preceding model session or candidate output is reused by this call.
    result = call_agent(cfg, folder, prompt, inputs, response_schema, [], validate,
                        input_profile=PROFILE)
    candidate, assembled = validate(result)
    write(folder/'input_isolation.json', {'profile': PROFILE, 'packet_hash': digest(inputs),
        'course': inputs['scope']['course'], 'old_implementation_supplied': False,
        'automatic_context_and_raw_memory_injection': False, 'fresh_ephemeral_call': True,
        'included_sections': sorted(inputs), 'sampling': inputs['sampling'],
        'compiler_binds_parent_version_after_generation': True}, immutable=True)
    if assembled:
        write(folder/'course_locality.json', check_locality(parent, assembled[0], cfg['_agent_context']['current_course']), immutable=True)
    return candidate, assembled
