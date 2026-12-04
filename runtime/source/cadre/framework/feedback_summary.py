"""Public outcome summary for one explicitly selected feedback directory."""
from __future__ import annotations

import json
from pathlib import Path


def read(file, default=None):
    if file.is_symlink():
        raise ValueError('Feedback summary cannot follow artifact symlinks')
    if not file.exists():
        return {} if default is None else default
    return json.loads(file.read_text())


def expression(value):
    if value is None: return '(absent)'
    if not isinstance(value, dict): return json.dumps(value, ensure_ascii=False)
    if set(value) == {'const'}: return str(value['const']).lower()
    if set(value) == {'ref'}: return value['ref']
    if set(value) == {'read'}: return '.'.join(map(str, value['read']))
    if 'op' in value:
        args = [expression(a) for a in value.get('args', [])]
        symbol = {'add': '+', 'sub': '-', 'mul': '*', 'div': '/', 'gt': '>', 'gte': '>='}.get(value['op'])
        if symbol and len(args) == 2: return '(' + f' {symbol} '.join(args) + ')'
        return value['op']+'('+', '.join(args)+')'
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'))


def pointer(root, path):
    try:
        for key in path.strip('/').split('/') if path else []:
            key = key.replace('~1', '/').replace('~0', '~')
            root = root[int(key)] if isinstance(root, list) else root[key]
        return root
    except (KeyError, IndexError, TypeError, ValueError):
        return None


def reward_changes(deltas, edits, level=None):
    result = []
    for edit in edits:
        delta = next((d for d in deltas if d['template_id'] == edit['template_id']), None)
        if delta is None: continue
        for operation in edit['operations']:
            key = operation['path']
            result.append({'stage': delta['stage_id'], 'path': key, 'level': level,
                'before': expression(pointer(delta['old_program'], key)),
                'after': expression(pointer(delta['new_program'], key))})
    return result


def reward_comparisons(deltas, context, level=None):
    """Show the active course credits, including course-local diagnostic aliases."""
    course = context.get('current_course') or {}
    objective = course.get('training_objective') or {}
    # Full-task objectives intentionally have null weights: they use stage
    # scores, rather than the prefix course's weighted potential.
    full_task = course.get('course') == 'full_task' or bool(objective.get('full_task_aggregation'))
    names = [] if full_task else (objective.get('credit_diagnostics') or [])
    weights = [] if full_task else (objective.get('weights') or [])
    result = []
    for delta in deltas:
        before, after = delta['old_program'], delta['new_program']
        components = []
        for name, weight in zip(names, weights):
            if not weight:
                continue
            values = []
            for program in (before, after):
                diagnostics = program.get('diagnostics', {})
                alias = 'course_'+str(course.get('course'))+'_'+name
                value = diagnostics.get(alias, diagnostics.get(name))
                seen = set()
                while isinstance(value, dict) and set(value) == {'ref'}:
                    key = value['ref']
                    if key in seen or key not in program.get('definitions', {}):
                        break
                    seen.add(key)
                    value = program['definitions'][key]
                values.append(expression(value))
            components.append({'name': name, 'weight': weight, 'before': values[0], 'after': values[1]})
        if not components:
            components = [{'name': 'score', 'weight': None,
                'before': expression(before.get('outputs', {}).get('score')),
                'after': expression(after.get('outputs', {}).get('score'))}]
        helpers = []
        old, new = before.get('definitions', {}), after.get('definitions', {})
        for name in sorted(set(old) | set(new)):
            if old.get(name) != new.get(name):
                helpers.append({'name': name, 'before': expression(old.get(name)),
                    'after': expression(new.get(name))})
        result.append({'task': delta.get('task_id'), 'stage': delta['stage_id'], 'level': level,
            'course': course.get('course'), 'components': components, 'changed_helpers': helpers,
            'original_program': before, 'modified_program': after})
    return result


def build(folder):
    folder = Path(folder).absolute()
    if folder.resolve() != folder:
        raise ValueError('Feedback summary directory cannot use symlinks')
    canonical = folder.parent.parent if folder.parent.name == 'method_attempts' else folder
    report = read(folder/'report.json')
    revision = read(folder/'revision_trace.json')
    activation = read(canonical/'activation.json')
    diagnosis = read(folder/'temporal_review.json')
    cases = [case for review in diagnosis.get('reviews', []) for case in review.get('diagnosis', {}).get('cases', [])]
    draft = False
    errors = []
    if not cases:
        for task in sorted((folder/'temporal_reviews').glob('task_*')):
            responses = sorted(task.glob('read_*/attempt_*/response.json'))
            if responses:
                value = read(responses[-1])
                cases.extend((value.get('diagnosis') or {}).get('cases', []))
                draft = draft or bool((value.get('diagnosis') or {}).get('cases'))
                rejected = read(responses[-1].parent/'rejected.json')
                if rejected.get('error'): errors.append(rejected['error'])
    if not cases:
        cases = list(read(folder/'cases.json').values())
    deltas = read(folder/'delta.json', [])
    edits = revision.get('response', read(folder/'response.json')).get('edits', [])
    changes = reward_changes(deltas, edits)
    context = read(folder/'agent_context.json')
    rewards = reward_comparisons(deltas, context)
    comparison = read(folder/'comparison_result.json')
    for candidate in report.get('admitted_candidates', []):
        if comparison and candidate['level'] != comparison.get('selected_level'):
            continue
        location = Path(candidate['artifact_dir']).absolute()
        if location.resolve() != location or not location.is_relative_to(folder/'candidates'):
            raise ValueError('Candidate summary must stay inside the explicit feedback folder')
        proposal = read(location/'proposal.json')
        candidate_deltas = read(location/'delta.json', [])
        changes.extend(reward_changes(candidate_deltas,
            proposal['submission']['response']['edits'], candidate['level']))
        rewards.extend(reward_comparisons(candidate_deltas, context, candidate['level']))
    deferred = read(canonical/'deferred.json')
    state = 'applied' if activation.get('status') == 'applied' else report.get('status', 'incomplete')
    if deferred: state = 'deferred'
    return {'schema': 'cadre.feedback_summary.v1', 'update': report.get('update', canonical.name.removeprefix('update_')),
        'diagnosis_validated': bool(diagnosis.get('reviews')) and not draft,
        'diagnoses': [{'case': c['case_id'].split('/')[-1], 'stage': c.get('stage_id'),
            'classification': c.get('classification'), 'finding': (c.get('blocked_condition') or {}).get('observed') or c.get('physical_observation'),
            'hypothesis': c.get('hypothesis')} for c in cases],
        'decision': {'status': state, 'decision': report.get('decision'),
            'reason': deferred.get('error') or report.get('reason') or revision.get('summary'),
            'errors': list(dict.fromkeys(errors)), 'diagnosis_completed': report.get('diagnosis_completed', False)},
        'changes': changes, 'changes_applied': activation.get('status') == 'applied',
        'reward_comparisons': rewards,
        'learner_reward': {'course': (context.get('current_course') or {}).get('course'),
            'objective': (context.get('current_course') or {}).get('training_objective'),
            'contract': context.get('learner_signal_contract')},
        'comparison': comparison,
        'source': str(folder), 'private_reasoning_included': False}
