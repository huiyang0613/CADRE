"""Budget model-visible course evidence independently of the trajectory archive."""
from __future__ import annotations

import copy
import json
from pathlib import Path

POLICY = 'bounded_course_evidence_v1'


def cohort(report, filename, initial):
    """Use recorded cohort membership; unknown membership never becomes primary."""
    import re
    match = re.search(r'_episode_(\d+)\.jsonl', Path(filename).name)
    index = int(match[1]) if match else None
    groups = report.get('trajectory_recording', {}).get('cohort_episode_indices', {})
    for name, indices in groups.items():
        if index in indices:
            return name
    if str(initial.get('init_index', '')).startswith('original_'):
        return 'original'
    if report.get('evaluation_cohorts', {}).get('video_and_trajectory_cohort') == 'primary':
        return 'primary'
    return 'unknown'


def _windows(record):
    steps = sorted({row['step'] for row in record['physical_states']})
    declared = record.get('windows')
    if declared:
        for window in declared:
            if not set(range(window['start_step'], window['end_step']+1)) <= set(steps):
                raise ValueError('Course evidence window has missing physical states')
        return copy.deepcopy(declared)
    # Packets without declared samples: gaps are never interpolated.
    result = []
    for step in steps:
        if result and result[-1]['end_step']+1 == step:
            result[-1]['end_step'] = step
        else:
            result.append({'start_step': step, 'end_step': step, 'reason': 'archived_sample'})
    return result


def _render(record, windows):
    visible = {i for w in windows for i in range(w['start_step'], w['end_step']+1)}
    return {**record, 'windows': windows,
            'physical_states': [s for s in record['physical_states'] if s['step'] in visible],
            'sampling': 'Only listed contiguous windows were supplied. Other states remain in the pinned trajectory; do not infer unobserved transitions.'}


def fit_request(cfg, folder, prompt, packet, schema):
    """Called after rules/memory projection, before provider invocation, including L4.

    Preserve mandatory context and every trial-memory case. Select physical
    evidence deterministically across branch, checkpoint, cohort and outcome.
    Archive omitted identities, with all fixed evaluation summaries in context.
    """
    from . import agent_feedback as hf, temporal_evidence as temporal
    from .bounded_evidence import measure_request
    from .config import digest
    from .feedback_errors import FeedbackCapacityError

    key = next((k for k in ('latest_physical_evidence', 'failure_evidence')
                if isinstance(packet.get(k), list) and packet[k]
                and all(isinstance(r, dict) and 'physical_states' in r and 'trajectory' in r
                        for r in packet[k])), None)
    if key is None:
        return packet
    records = packet[key]
    folder = Path(folder)
    budget = hf.context_limits(cfg)['text_token_budget']
    retry_reserve = min(4096, budget//8)
    target = budget-retry_reserve
    inventory, groups, summaries = [], {}, {}
    for index, record in enumerate(records):
        windows = _windows(record)
        if not windows:
            raise ValueError('Course evidence trajectory has no physical states')
        group = (record.get('level'), record.get('update'), record.get('cohort', 'unknown'),
                 record.get('episode_native_success', 'unknown'))
        groups.setdefault(group, []).append(index)
        inventory.append({k: v for k, v in record.items() if k != 'physical_states'})
        inventory[-1].update(candidate_windows=windows,
            candidate_steps=[s['step'] for s in record['physical_states']],
            candidate_states_sha256=digest(record['physical_states']))
        summary = {k: record[k] for k in ('level', 'update', 'report', 'manifest',
            'fixed_current_rates', 'fixed_original_rates', 'physical_retention') if k in record}
        summaries.setdefault(digest(summary), summary)
    archive = {'schema': POLICY, 'trajectories': inventory,
               'fixed_evaluations': list(summaries.values()),
               'raw_trajectories_preserved': True}
    hf.write(folder/'evidence_index.json', archive, immutable=True)
    source = hf.file_ref(folder/'evidence_index.json')
    # One deterministic representative per stratum, including rare successes.
    selected = [min(indices, key=lambda i: records[i]['trajectory']['path'])
                for _, indices in sorted(groups.items(), key=lambda kv: str(kv[0]))]
    windows = {i: _windows(records[i])[:3] for i in selected}
    available_states = sum(len(r['physical_states']) for r in records)

    def assemble():
        visible = [_render(records[i], windows[i]) for i in selected]
        delivery = {'policy': POLICY, 'text_token_budget': budget, 'selection_target_tokens': target,
            'validation_retry_reserve': retry_reserve, 'source_index': source,
            'available_trajectories': len(records), 'delivered_trajectories': len(visible),
            'available_candidate_states': available_states,
            'delivered_states': sum(len(r['physical_states']) for r in visible),
            'available_strata': len(groups), 'delivered_strata': len(selected),
            'unread_trajectories': len(records)-len(visible),
            'fixed_evaluations': list(summaries.values()),
            'scope': 'Source index inventories all considered trajectories. Only delivered windows were inspected; omitted states/outcomes are not failures. Raw trajectories and trial memory are unchanged.'}
        result = {**packet, key: visible}
        if key == 'failure_evidence':
            result['sampling'] = {**packet.get('sampling', {}), 'budgeted_evidence': delivery}
        else:
            result['evidence_delivery'] = delivery
        return result, delivery

    def measure(value):
        return measure_request(prompt+'\nINPUT:\n'+temporal.table_transport(value), schema)

    # The mandatory rules, schema and memories must fit without dropping cases.
    # Whole request accounting uses the exact production encoding, not bytes.
    reductions = 0
    while True:
        result, delivery = assemble()
        measured = measure(result)
        if measured['text_tokens'] <= target:
            receipt = {**delivery, **measured, 'reductions': reductions,
                'selected_trajectories': [r['trajectory'] for r in result[key]],
                'source_packet_sha256': digest(packet), 'delivered_packet_sha256': digest(result),
                'mandatory_context_preserved': True, 'physical_values_rounded': False}
            hf.write(folder/'evidence_selection.json', receipt, immutable=True)
            return result
        # Remove lowest-priority windows first; keep all strata as long as possible.
        shrink = [i for i in selected if len(windows[i]) > 1]
        if shrink:
            i = max(shrink, key=lambda n: (len(windows[n]), len(json.dumps(_render(records[n], windows[n])))))
            windows[i].pop()
        else:
            shrink = [i for i in selected if windows[i][0]['end_step']-windows[i][0]['start_step'] >= 2]
            if shrink:
                i = max(shrink, key=lambda n: len(json.dumps(_render(records[n], windows[n]))))
                windows[i][0]['start_step'] += 1
            elif len(selected) > 1:
                # Explicitly reported loss of physical strata; summaries stay visible.
                selected.pop()
            else:
                hf.write(folder/'evidence_budget_error.json', {**delivery, **measured,
                    'reason': 'Mandatory context plus minimum physical window exceeds budget; memories/rules were not discarded.'}, immutable=True)
                raise FeedbackCapacityError('Required course context and minimum physical evidence exceed text budget')
        reductions += 1
