"""Earlier-course retention used by trial selection; measurements stay intact."""

# Label of this selection rule in trial reports.
POLICY_ID = 'grasp_supersedes_alignment_v1'


def selection_view(course):
    """The evaluated course context used for selection (a copy; promotion metrics are never replaced)."""
    import copy
    return copy.deepcopy(course)


def compatible(a, b):
    for key in ('retention_policy_id', 'retention_protocol_hash'):
        if a.get(key) != b.get(key):
            raise ValueError('Retention baseline requires re-evaluation under the same physical protocol')


def prior_targets(course):
    """Targets of the courses before the evaluated or current one."""
    from .course_reward import declared
    declared(course)
    return tuple(course['prior_targets'])


def retained_metrics(course_index, *, promoted=False, policy_id=None, course=None):
    """Every earlier course target is retained, except in the final course.

    The final course's target is the full task itself; there the earlier targets are
    scaffolding (a policy may drop the object in instead of lowering it held), so they
    are reported as diagnostics and do not veto.
    """
    if course['course_index'] == course['course_count'] - 1:
        return ()
    return prior_targets(course)


def summarize_retention(rates, baseline, *, promoted=False):
    prior = prior_targets(baseline)
    required = retained_metrics(baseline['course_index'], promoted=promoted,
                                policy_id=baseline.get('retention_policy_id'), course=baseline)
    deltas = {key: min(rates[cohort][task['task_id']][key] - task['success_rates'][key]
        for cohort in ('tasks', 'original_tasks') for task in baseline[cohort]) for key in set(prior) | set(required)}
    return {'selection_policy': baseline.get('retention_policy_id', POLICY_ID),
        'retention_protocol_hash': baseline.get('retention_protocol_hash'), 'retention_metrics': list(required),
        'diagnostic_only_metrics': [key for key in prior if key not in required],
        'retention_metric_deltas': deltas,
        'retention_delta': min((deltas[key] for key in required), default=0.)}
