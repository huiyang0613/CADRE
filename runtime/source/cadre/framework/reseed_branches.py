"""Reseed branches before rewards (stall_response reseed_branches_then_reward_v1).

At a stall the course-entry learner trains in `branches` matched branches with the unchanged reward,
each with its own seed for policy sampling and reset samplers, on the comparison's own GPU slots and
topology. The earliest certified promotion wins at a matched PPO update and the run continues
from it, as from a selected reward candidate. When none promotes, the stall's pending diagnosis runs
and its generated candidates train in an ordinary reward comparison that starts after the reseed
branches' updates; later reward rounds follow the usual failed-trial regeneration.
"""
from __future__ import annotations

import copy
from pathlib import Path
import shutil

from .branch_trials import (copy_file, learning_identity, options, read, ref, save, save_continuation,
                            verify_branch, verify_ref, write)


def slots(cfg, count):
    """The first `count` comparison levels name the GPU slots; each seed branch takes one."""
    return options(cfg)['levels'][:count]


def prepare(cfg, request, parent, slot, seed, folder, cap_update):
    from . import course_origin
    from .parallel_trials import branch_topology, topology_transition
    from .stall_reseed import BRANCHES
    root = Path(cfg['output'])
    learning = course_origin.restored(cfg, parent, request['course_entry_anchor'])
    if learning['descriptors'] != parent['descriptors']:
        raise ValueError('A reseed branch keeps the stalled reward unchanged')
    learning['reseed'] = {'policy_id': BRANCHES, 'seed': seed, 'update': learning['update'], 'slot': slot}
    folder.mkdir(parents=True, exist_ok=True)
    configuration = copy.deepcopy(cfg)
    configuration.update(output=str(folder), updates=cap_update,
                         device='cuda:' + options(cfg)['parallel']['device_groups'][slot-1][0])
    configuration['expected_world_size'], configuration['envs_per_task'] = branch_topology(cfg)
    configuration['agent_runtime'].update(run_root=str(folder),
        source_root=cfg['agent_runtime'].get('source_root', str(root/'runtime/source')))
    for key in ('method_revision', 'method_manifest_path', 'resolved_config_path',
                'feedback_method_attempt', 'method_snapshot'):
        configuration['agent_runtime'].pop(key, None)
    transition = topology_transition(cfg, configuration)
    configuration['_agent_branch'] = {'schema': 'cadre.matched_branch.v1', 'level': slot,
        'start_update': learning['update'], 'parent_checkpoint': request['parent_checkpoint'], 'root_run': str(root),
        'max_trial_updates': cfg['feedback']['trial_updates'], 'learning_state_sha256': learning_identity(learning),
        'unchanged_reward_control': True, 'reseed_branch': {'seed': seed, 'slot': slot, 'policy_id': BRANCHES},
        'course_entry_anchor': request['course_entry_anchor'],
        'learning_origin_update': learning['curriculum']['course_origin']['learning_origin_update'],
        'diagnosis_evidence_update': parent['update'], 'nonpromotion_stop': 'five_valid_evaluations',
        'clocks': 'global IDs continue; learning state restored',
        'feedback_during_trial': 'defer_requests_without_mutating_the_candidate',
        'physical_reset': 'fresh_episodes; simulator state is not checkpointed',
        'execution': {'mode': options(cfg)['execution'], 'device': configuration['device'],
            'expected_world_size': configuration['expected_world_size'], 'envs_per_task': configuration['envs_per_task'],
            'parent_topology_preserved': not transition['topology_changed'], 'topology_transition': transition,
            'stop': 'own_fixed_promotion_or_frozen_budget',
            'winner': 'earliest_ppo_update_not_wall_clock_completion'}}
    learning['config'] = configuration
    write(folder/'config.json', configuration)
    if not (folder/'start.pt').exists():
        save(folder/'start.pt', learning)
    write(folder/'branch_initialization.json', {'configuration': ref(folder/'config.json'),
        'checkpoint': ref(folder/'start.pt'), **configuration['_agent_branch'], 'unchanged_reward_control': True,
        'candidate_hash': parent['descriptor_hash'], 'memory_inherited': False, 'reseed_seed': seed})
    verify_branch(configuration, folder/'start.pt', learning)
    return configuration


def summarize(cfg, folder, slot, seed):
    """One branch: certified promotion, its update and the target rates of its evaluations."""
    complete = read(folder/'branch_complete.json')
    start, end = complete['start_update'], complete['update']
    reports = [r for r in (read(f) for f in sorted((folder/'evaluations').glob('update_*/report.json')))
               if start < r['update'] <= end]
    if not reports or reports[-1]['update'] != end:
        raise ValueError('A reseed branch has no fixed evaluation at its stop')
    rate = lambda r: min(t['success_rates'][r['curriculum']['target']] for t in r['curriculum']['tasks'])
    bar = cfg['curriculum']['promotion_rate']
    need = cfg['curriculum'].get('consecutive_evaluations', 2)
    certified = bool(complete['promoted']) and len(reports) >= need and all(rate(r) >= bar for r in reports[-need:])
    if complete['promoted'] and not certified:
        raise ValueError('A reseed promotion has no fixed-reference evidence')
    return {'level': slot, 'seed': seed, 'promoted': certified, 'end_update': end, 'start_update': start,
            'ppo_updates': end - start, 'primary_rate': rate(reports[-1]),
            'target_rates': [{'update': r['update'], 'rate': rate(r)} for r in reports],
            'stopped_after_matched_promotion': complete.get('stopped_after_matched_promotion'),
            'recovery_required': complete.get('recovery_required', False),
            'checkpoint': complete['checkpoint'], 'completion_ref': ref(folder/'branch_complete.json')}


def execute(cfg, request, folder):
    import torch
    from .parallel_trials import check_stopped, run_parallel
    from .stall_reseed import branch_policy
    root = Path(cfg['output'])
    check_stopped(root)
    policy = branch_policy(cfg)
    if request.get('stall_response') != policy or len(request['seeds']) != policy['branches']:
        raise ValueError('The reseed comparison differs from the frozen stall response')
    parent = torch.load(verify_ref(request['parent_checkpoint'], root), map_location='cpu', weights_only=False)
    limit = request['update'] + options(cfg)['max_trial_updates']
    jobs = []
    for slot, seed in zip(slots(cfg, len(request['seeds'])), request['seeds']):
        branch = folder/f'L{slot}'
        jobs.append({'level': slot, 'folder': branch, 'config': prepare(cfg, request, parent, slot, seed, branch, limit)})
    run_parallel(cfg, jobs, folder)
    rows = [summarize(cfg, folder/f'L{job["level"]}', job['level'], seed) for job, seed in zip(jobs, request['seeds'])]
    winners = sorted((r for r in rows if r['promoted']), key=lambda r: (r['end_update'], -r['primary_rate'], r['level']))
    result = {'schema': 'cadre.reseed_comparison.v1', 'update': request['update'], 'rows': rows,
        'selected_level': winners[0]['level'] if winners else None,
        'selected_seed': winners[0]['seed'] if winners else None,
        'rule': 'earliest certified promotion at a matched PPO update; ties -> higher rate',
        'outcome': 'reseed_promoted' if winners else 'diagnose_and_generate_rewards',
        'total_branch_updates': sum(r['ppo_updates'] for r in rows), 'reward': parent['descriptor_hash'],
        'parent_checkpoint': request['parent_checkpoint'], 'course_entry_anchor': request['course_entry_anchor']}
    write(folder/'result.json', result)
    if winners:
        return continue_from(cfg, folder, winners[0])
    return diagnose(cfg, request, folder, parent, rows)


def continue_from(cfg, folder, row):
    """The winner's policy, optimizer and scheduler state continue the run, as a selected reward branch does."""
    import torch
    from . import course_origin
    from .curriculum import Coordinator
    from .parallel_trials import check_stopped
    root = Path(cfg['output'])
    snapshot = torch.load(verify_ref(row['checkpoint'], root), map_location='cpu', weights_only=False)
    snapshot['config'] = copy.deepcopy(cfg)
    coordinator = Coordinator(cfg, snapshot['curriculum'])
    if coordinator.diagnosis_due():
        coordinator.state['deferred_feedback'] = {'kind': 'comparison_queued_diagnosis',
            'request_id': coordinator.state['diagnosis_request_id'], 'update': snapshot['update'],
            'next_retry_update': snapshot['update'] + cfg['eval_every']}
        snapshot['curriculum'] = coordinator.state_dict()
    branch = folder/f'L{row["level"]}'
    for category in ('evaluations', 'checkpoints', 'curriculum'):
        source = branch/category
        if not source.exists():
            continue
        for file in source.rglob('*'):
            if file.is_symlink():
                raise ValueError('Comparison artifacts cannot contain symlinks')
            if file.is_file() and file.name != 'state.json':
                copy_file(file, root/category/file.relative_to(source))
    if course_origin.options(cfg) and not snapshot['curriculum'].get('mastered'):
        course_origin.pin_anchor(cfg, snapshot)
    target = folder/'continuation.pt'
    save_continuation(target, snapshot)
    check_stopped(root)
    replacement = root/'latest.comparison.tmp'
    shutil.copyfile(target, replacement)
    replacement.replace(root/'latest.pt')
    write(folder/'commit.json', {'result': ref(folder/'result.json'), 'checkpoint': ref(target),
        'update': snapshot['update'], 'descriptor_hash': snapshot['descriptor_hash'],
        'policy_and_optimizer_selected_together': True, 'reseed_seed': row['seed']})
    return target


def diagnose(cfg, request, folder, parent, rows):
    """No seed promoted: the stall's pending diagnosis generates the first reward comparison."""
    from .curriculum import Coordinator
    from .failed_trial_retry import status
    from .feedback import run_feedback
    from .parallel_trials import check_stopped
    root = Path(cfg['output'])
    update = request['update']
    coordinator = Coordinator(cfg, parent['curriculum'])
    if not coordinator.diagnosis_due():
        raise ValueError('The reseeded stall has no pending diagnosis')
    local = copy.deepcopy(cfg)
    local['_agent_diagnosis'] = coordinator.begin_diagnosis(update)
    parent = copy.deepcopy(parent)
    parent.update(config=cfg, curriculum=coordinator.state_dict())
    save(root/'latest.pt', parent)
    status(cfg, 'diagnosing_after_reseed_branches', source_update=update, training_started=False,
           reseed_comparison=str(folder/'result.json'))
    report = run_feedback(local, root, update)
    check_stopped(root)
    coordinator.complete_diagnosis(report, update)
    coordinator.state['last_boundary_completed_update'] = update
    parent['curriculum'] = coordinator.state_dict()
    save(root/'latest.pt', parent)
    if report.get('status') != 'comparison_ready' or not report.get('admitted_candidates'):
        from .branch_trials import request_unchanged_reward
        request_unchanged_reward(cfg, request, update, parent, root/'feedback'/f'update_{update:06d}'/'report.json',
                                 f'update_{update:06d}_unchanged_reward_v1')
        return None
    reward = root/'comparisons'/f'update_{update:06d}_course_entry_v1'
    if reward.exists():
        raise FileExistsError('A reward comparison already exists for this stall: ' + str(reward))
    reward.mkdir(parents=True)
    save(reward/'parent_checkpoint.pt', parent)
    clock = max([update, *[r['end_update'] for r in rows]])
    new = {'schema': 'cadre.multilevel_comparison.v1', 'update': update, 'kind': 'reward_comparison',
        'report': ref(root/'feedback'/f'update_{update:06d}'/'report.json'),
        'parent_checkpoint': ref(reward/'parent_checkpoint.pt'), 'config': request['config'], 'policy': options(cfg),
        'source_snapshot': request['source_snapshot'], 'course_entry_anchor': request['course_entry_anchor'],
        'recovery_policy': request['recovery_policy'], 'trial_start_update': clock,
        'after_reseed_comparison': ref(folder/'result.json')}
    write(reward/'request.json', new)
    status(cfg, 'comparison_pending', pending_comparison=str(reward/'request.json'),
           source_update=update, trial_start_update=clock, training_started=False)
    return None
