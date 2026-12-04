"""The no-diagnosis ablation: reward candidates are generated from the numeric record alone.

At a stall, CADRE reads recorded episodes, frames and learner-signal replays and diagnoses the
blocked stage before it proposes reward candidates. This ablation withholds all of that. It keeps
what the evaluations already report as numbers (course target rates, native success, mean return and
episode length at each checkpoint of the stalled window) and the reviewed outcomes of earlier
candidates, and gives the proposal stage one placeholder case per editable template so that the
submission format, validation, admission, matched trials and selection are unchanged.
"""
from __future__ import annotations

NO_DIAGNOSIS = 'no_diagnosis'
NOTE = ('No diagnosis was performed (ablation). The cases only name the templates the stalled course '
        'can edit. The numeric evaluation record is the only evidence about the stall.')


def enabled(cfg):
    return cfg.get('ablation') == NO_DIAGNOSIS


def evaluation_record(histories, task):
    """The numbers of each checkpoint in the stalled window, with no episode-level content."""
    rows = []
    for history in histories:
        report = history['report']
        result = next(t for t in report['tasks'] if t['task_id'] == task)
        course = next((t for t in report.get('curriculum', {}).get('tasks', []) if t['task_id'] == task), {})
        rows.append({'update': report['update'], 'episode_count': result['episode_count'],
            'native_success_rate': result['native_success_rate'], 'mean_return': result['mean_return'],
            'mean_length': result['mean_length'], 'course_success_rates': course.get('success_rates', {})})
    return sorted(rows, key=lambda row: row['update'])


def placeholder_cases(cfg, descriptors, task, task_index, ref, update):
    from cadre.feedback.program import programs
    allowed = cfg['_agent_context']['current_course'].get('allowed_stage_ids')
    cases = []
    for template, row in programs(descriptors).items():
        for location in row['locations']:
            if location['task_id'] != task or (allowed and location['stage_id'] not in allowed):
                continue
            cases.append({'case_id': f'{task_index}:{location["stage_id"]}:{update}',
                'stage_id': location['stage_id'], 'template_id': template, 'blocked': False,
                'classification': 'unresolved', 'evidence_refs': [ref],
                'evidence_windows': [{'update': update, 'start_step': 0, 'end_step': 0, 'evidence_refs': [ref]}],
                'blocked_condition': {'source': 'program', 'pointer': '', 'observed': '', 'expected': ''},
                'physical_observation': 'Not observed: no diagnosis was performed.',
                'hypothesis': 'None: no diagnosis was performed.',
                'alternative_causes': 'None: no diagnosis was performed.',
                'expected_online_effect': 'None: no diagnosis was performed.'})
    return cases


def prepare_reviews(cfg, destination, descriptors, trajectories, before, episodes, histories, memory):
    """Same return as the diagnosing reader: reviews, evidence, images, coverage."""
    from pathlib import Path
    from .config import digest
    from .temporal_evidence import write
    update = max(h['report']['update'] for h in histories)
    reviews, evidence, coverage = [], {}, []
    for index, task in enumerate(descriptors):
        record = evaluation_record(histories, task)
        ref = f'record:{index}:{update}'
        evidence[ref] = {'evidence_ref': ref, 'task_id': task, 'update': update, 'control_step': 0,
                         'kind': 'evaluation_record', 'evaluation_record': record}
        cases = placeholder_cases(cfg, descriptors, task, index, ref, update)
        if not cases:
            raise ValueError('The stalled course has no editable template for the no-diagnosis ablation')
        diagnosis = {'summary': NOTE,
            'training_trend': {'checkpoint_updates': [row['update'] for row in record], 'direction': 'uncertain',
                'evidence': 'Numeric evaluation record only.', 'uncertainty': 'No physical observation was made.'},
            'cases': cases, 'prior_issue_reviews': [], 'additional_windows': [], 'physical_probes': [],
            'unavailable_measurements': ['Recorded episodes, frames, state timelines and learner-signal replays '
                                         'are withheld in this ablation.'],
            'evaluation_record': record}
        summary = {'task_id': task, 'diagnosis_performed': False, 'checkpoint_updates': [r['update'] for r in record]}
        reviews.append({'task_id': task, 'diagnosis': diagnosis, 'coverage': summary,
                        'probe_requests': [], 'evidence_requests': []})
        coverage.append(summary)
    write(Path(destination)/'temporal_review.json', {'diagnosis_mode': NO_DIAGNOSIS, 'reviews': reviews,
          'archive_hashes': [digest(h['manifest']) for h in histories]})
    return reviews, evidence, [], coverage
