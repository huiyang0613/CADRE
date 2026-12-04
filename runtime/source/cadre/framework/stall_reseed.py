"""Seed retries at a stall, before any reward change.

reseed_branches_then_reward_v1: a stall first trains `branches` unchanged-reward branches from the course
entry, each with its own seed, as a matched comparison (the earliest certified promotion continues); only
when none promotes is the stall diagnosed and answered with generated reward candidates. A regression or
a requested review goes straight to diagnosis.
"""
from __future__ import annotations

BRANCHES = 'reseed_branches_then_reward_v1'


def options(cfg):
    value = cfg.get('agent_runtime', {}).get('stall_response')
    if value is None:
        return None
    if (not isinstance(value, dict) or value.get('policy_id') != BRANCHES
            or set(value) != {'policy_id', 'seed_stride', 'branches'}
            or type(value['seed_stride']) is not int or value['seed_stride'] < 1):
        raise ValueError('Unknown stall response')
    from .course_origin import options as recovery
    if not recovery(cfg):
        raise ValueError('Seed retries restore course entries; enable course_entry_recovery')
    from .multilevel_feedback import options as multilevel
    policy = multilevel(cfg)
    if (not policy or type(value['branches']) is not int
            or not 2 <= value['branches'] <= len(policy['levels'])):
        raise ValueError('Reseed branches use the multilevel comparison slots, two up to its level count')
    return value


def branch_policy(cfg):
    value = options(cfg)
    return value if value and value['policy_id'] == BRANCHES else None


def reseed_first(coordinator):
    """A stall (not a regression or a review) whose course entry has not yet been retried with new seeds."""
    request = coordinator.state.get('diagnosis_request') or {}
    state = coordinator.state
    return bool(request.get('kind') == 'diagnosis' and not request.get('review_only') and not request.get('trigger')
                and state.get('recovery_required') and state.get('recovery_reason') == 'stall')


def branch_seeds(cfg, root, update):
    """Distinct, reproducible seeds: earlier reseed comparisons of this run used the preceding ones."""
    from pathlib import Path
    value = branch_policy(cfg)
    earlier = [p for p in (Path(root)/'comparisons').glob('update_*_reseed_v1')
               if int(p.name.split('_')[1]) < update]
    first = 1 + value['branches'] * len(earlier)
    return [cfg['seed'] + value['seed_stride'] * k for k in range(first, first + value['branches'])]


def apply(torch, cfg, saved, runtime):
    """Reseed a learner that starts from a fresh reseed continuation; otherwise do nothing."""
    marker = (saved or {}).get('reseed')
    if not options(cfg) or not marker or marker['update'] != saved['update']:
        return None
    seed = marker['seed']
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    for index, group in enumerate(runtime.groups):
        group.reset_generator.manual_seed(seed + index)
        sampler = getattr(group, 'reset_curriculum', None)
        if sampler is not None and hasattr(sampler, 'generator'):
            sampler.generator.manual_seed(seed + index + 271828)
    return {**marker, 'scope': 'policy sampling (torch CPU/CUDA) and reset samplers; evaluation seeds unchanged; '
                               'episodes reset before this point keep the base seed'}
