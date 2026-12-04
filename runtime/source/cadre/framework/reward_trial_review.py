"""Fixed reward outcomes and source-linked experience for explicit retries."""
from __future__ import annotations

import copy
import math
from pathlib import Path

from .config import digest, read
from . import branch_trials as branches
from .retention_policy import prior_targets


def compare(rows, control, evaluations, *, target, prior, minimum_effect, regression_delta):
    """Compare complete candidate/control trials at common fixed evaluations."""
    from .retention_policy import selection_view, compatible, retained_metrics
    evaluations = {level: {u: selection_view(report) for u, report in reports.items()}
                   for level, reports in evaluations.items()}
    result = []
    for row in rows:
        candidate, baseline = evaluations[row['level']], evaluations[0]
        common = sorted(set(candidate) & set(baseline))[-3:]
        if len(common) < 2 or (len(common) < 3 and not (row['promoted'] or control['promoted'])):
            raise ValueError('Controlled trial lacks the required matched evaluation window')
        context = candidate[common[0]]
        required = retained_metrics(context['course_index'], promoted=row['promoted'],
                                   policy_id=context.get('retention_policy_id'), course=context)
        if not context.get('retention_policy_id'):
            required = [metric for metric in prior if metric in required]
        gains, retained, candidate_rates, control_rates = [], [], [], []
        for update in common:
            a, b = candidate[update], baseline[update]
            compatible(a, b)
            for key in ('course', 'course_index', 'reset', 'evaluation_protocol_hash', 'reference_descriptor_hash'):
                if a[key] != b[key]:
                    raise ValueError('Candidate and control evaluation contexts differ: '+key)
            for cohort in ('tasks', 'original_tasks'):
                if len(a[cohort]) != len(b[cohort]):
                    raise ValueError('Candidate/control task coverage differs')
                for x, y in zip(a[cohort], b[cohort]):
                    if x['task_id'] != y['task_id'] or x['episode_count'] != y['episode_count']:
                        raise ValueError('Candidate/control identities or episode coverage differ')
                    for task in (x, y):
                        for metric, rate in task['success_rates'].items():
                            n, count = task['episode_count'], task['success_counts'][metric]
                            if (type(count) is not int or type(n) is not int or n <= 0 or not 0 <= count <= n
                                    or not math.isfinite(rate) or abs(count/n-rate) > 1e-7):
                                raise ValueError('Invalid fixed evaluation success counts')
                    retained.extend(x['success_rates'][metric]-y['success_rates'][metric] for metric in required)
            candidate_rates.append([t['success_rates'][target] for t in a['tasks']])
            control_rates.append([t['success_rates'][target] for t in b['tasks']])
        for i in range(len(candidate_rates[0])):
            gains.append(sum(a[i]-b[i] for a, b in zip(candidate_rates, control_rates))/len(common))
        gain, retention = min(gains), min(retained, default=0.)
        improved = gain >= minimum_effect-1e-9 and retention >= -regression_delta-1e-9
        outcome = 'improved' if improved else 'regressed' if (
            gain < -regression_delta-1e-9 or retention < -regression_delta-1e-9) else 'no_improvement'
        result.append({'level': row['level'], 'matched_updates': common, 'grasp_delta': gain,
            'target': target, 'minimum_alignment_delta': retention, 'improved_vs_control': improved,
            'outcome': outcome, 'candidate_grasp_rate': min(sum(v[i] for v in candidate_rates)/len(common)
                for i in range(len(candidate_rates[0]))),
            'control_grasp_rate': min(sum(v[i] for v in control_rates)/len(common)
                for i in range(len(control_rates[0]))),
            'candidate_promoted': row['promoted'], 'control_promoted': control['promoted']})
    return result


def reject_repeated_trial(candidate, context):
    """Reject an identical tested signal only in an explicitly replayed origin."""
    experience = context.get('retry_experience')
    if not experience:
        return
    from .multilevel_feedback import effective_graph
    fingerprint = digest(effective_graph(candidate, context['current_course']))
    if any(t['outcome'] in ('no_improvement', 'regressed', 'stopped_without_selection') and t['effective_graph_hash'] == fingerprint
           and t['parent_descriptor_hash'] == experience['parent_descriptor_hash'] for t in experience['trials']):
        raise ValueError('This learner-effective reward was already tested without improvement at the same origin; propose a new signal')
