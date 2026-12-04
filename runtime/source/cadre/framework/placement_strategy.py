"""Explicit profile revision; ordinary feedback cannot change these hard fields."""
import copy

from ..rewards.constraints import validate_phase_contract

POLICY = 'aligned_or_supported_v1'
RELEASE_FIELDS = ('release_sequence', 'release_alignment_site', 'release_alignment_margin_m',
                  'release_max_height_above_site_m', 'release_max_horizontal_speed_m_s')


def revise(descriptors, task_id, stage_id, *, site, margin_m,
           max_height_above_site_m, max_horizontal_speed_m_s):
    """Revise placement order in stage and persistent copies, not native goals."""
    result = copy.deepcopy(descriptors)
    stages = [s for s in result[task_id]['stages'] if s['id'] == stage_id]
    if len(stages) != 1:
        raise ValueError('Placement strategy needs exactly one selected stage')
    constraint = stages[0]['constraint']
    if constraint['operator'] != 'in_region' or not constraint.get('require_release', True):
        raise ValueError('Aligned release requires a released containment task')
    finals = [c for c in result[task_id]['final_constraints']
        if all(c.get(k) == constraint.get(k) for k in ('operator','subject','reference'))]
    if not finals:
        raise ValueError('Placement revision has no matching persistent final constraint')
    for target in [constraint, *finals]:
        contract = target['phase_contract']
        if contract.get('requires_phase_prerequisites'):
            contract.update(release_sequence=POLICY, release_alignment_site=site,
                release_alignment_margin_m=margin_m,
                release_max_height_above_site_m=max_height_above_site_m,
                release_max_horizontal_speed_m_s=max_horizontal_speed_m_s)
        elif target is constraint:
            raise ValueError('Aligned release requires an ordered stage contract')
        validate_phase_contract(contract, target['operator'])
        target['desired_aperture'] = 'hold_until_aligned_over_container_or_supported_then_open'
    return result


def evidence_hashes(cfg, descriptors):
    """Allow explicitly pinned pre-revision physical evidence, never old activation."""
    from pathlib import Path
    from .config import digest, read
    from .branch_trials import verify_ref
    current = digest(descriptors)
    allowed = {current}
    spec = cfg.get('agent_runtime', {}).get('task_strategy_revision')
    if not spec or spec.get('descriptor_hash') != current:
        return allowed
    parent = read(verify_ref(spec['parent_descriptors'], Path(cfg['output'])))
    revised = revise(parent, spec['task_id'], spec['stage_id'], **spec['parameters'])
    if digest(revised) != current or spec['policy_id'] != POLICY:
        raise ValueError('Strategy evidence permission differs from the explicit profile revision')
    allowed.add(digest(parent))
    return allowed


def evidence_updates(cfg, descriptors, update):
    """Explicit old checkpoints supplement only the first revised-contract call."""
    from .config import digest
    spec = cfg.get('agent_runtime', {}).get('task_strategy_revision', {})
    if spec.get('descriptor_hash') != digest(descriptors) or spec.get('global_boundary_update') != update:
        return []
    evidence_hashes(cfg, descriptors)
    values = spec.get('evidence_evaluation_updates', [])
    if (not isinstance(values, list) or len(values) > 4
            or any(type(v) is not int or v <= 0 or v >= update
                   or v % cfg['temporal_evidence']['every_updates'] for v in values)
            or values != sorted(set(values))):
        raise ValueError('Strategy revision needs at most four ordered prior evaluation updates')
    return values
