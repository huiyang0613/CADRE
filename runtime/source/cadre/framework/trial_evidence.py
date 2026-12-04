"""Verified post-trial observations, separate from the policy restored for learning."""
from __future__ import annotations

import copy
import gzip
import json
from pathlib import Path

from .config import read, digest
from . import branch_trials as bt

POLICY = 'branch_trial_evidence_v1'


def prompt_state(record):
    """Keep task geometry and actual component scores; full state stays readable."""
    from .bounded_evidence import thin_state
    result = thin_state(record)
    result['evidence_source'] = record['evidence_source']
    result['recorded_evaluation_reward'] = record.get('recorded_evaluation_reward')
    result['physical']['sites'] = copy.deepcopy(record['state'].get('sites', {}))
    result['physical']['bodies'] = {name:{k:v for k,v in body.items() if k in ('position','rotation','velocity')}
                                  for name,body in record['state']['bodies'].items()}
    return result


def load(cfg, destination, descriptors):
    """Each latest tested branch contributes its own verified reward replay and RGB windows."""
    experience_ref = cfg.get('_retry_experience', {}).get('source_ref')
    if not experience_ref:
        return None
    root = Path(cfg['output'])
    experience = read(bt.verify_ref(experience_ref, root))
    result_ref = cfg['_agent_feedback_round']['previous_comparison']
    outcome = read(bt.verify_ref(result_ref, root))
    trials = {(t['level'], t['descriptor_hash'], t['candidate_end_update']): t for t in experience['trials']}
    sources, trajectories, measured, windows = {}, {}, {}, []
    target = Path(destination)/'post_trial_evidence'
    from cadre.feedback.program import replay
    from .temporal_evidence import file_hash, load_rows, exact_evidence, contact_sheet
    for result in outcome['rows']:
        trial = trials[(result['level'], result['descriptor_hash'], result['end_update'])]
        refs = trial['evaluation_refs']
        if not refs:
            raise ValueError('Required failed branch has no verified evaluation')
        # Source identity includes the branch, not just its reused update number.
        reports = [(ref, read(bt.verify_ref(ref, root))) for ref in refs]
        report_ref, report = max(reports, key=lambda item: item[1]['update'])
        branch = Path(report_ref['path']).parent.parent.parent
        config_path, descriptor_path = branch/'config.json', branch/'descriptors.json'
        branch_cfg, actual = read(config_path), read(descriptor_path)
        if outcome.get('execution',{}).get('receipt'):
            execution = read(bt.verify_ref(outcome['execution']['receipt'],root))
            worker = next((w for w in execution['workers'] if w['level']==result['level']), None)
            if worker is None:
                # A candidate rejected before this execution: its own rejection record names its configuration.
                worker = {'configuration_sha256': read(branch/'branch_rejected.json')['configuration']['sha256']}
            if worker['configuration_sha256'] != file_hash(config_path):
                raise ValueError('Post-trial configuration differs from the executed branch')
        if digest(actual) != result['descriptor_hash'] or report['descriptor_hash'] != result['descriptor_hash']:
            raise ValueError('Post-trial evidence changed its reward identity')
        checkpoint = bt.verify_ref(result['checkpoint'], root)
        # Verify the immutable evaluated policy, not a later mutable latest.pt.
        report_checkpoint = Path(report['checkpoint'])
        manifest_path = Path(report_ref['path']).parent/'evidence_manifest.json'
        manifest = read(manifest_path)
        if (manifest['report_hash'] != digest(report)
                or file_hash(report_checkpoint) != manifest['checkpoint_sha256']):
            raise ValueError('Post-trial evaluation/checkpoint provenance changed')
        if report.get('native_success_contracts') != read(root/'evaluations'/f'update_{outcome["update"]:06d}'/'report.json').get('native_success_contracts'):
            raise ValueError('Post-trial evidence uses a different independent success contract')
        sid = Path(result_ref['path']).parent.name+'/L'+str(result['level'])
        source = {'source_id':sid, 'level':result['level'], 'update':report['update'],
            'descriptor_hash':result['descriptor_hash'], 'evaluation':report_ref,
            'configuration':bt.ref(config_path), 'descriptors':bt.ref(descriptor_path),
            'checkpoint':bt.ref(report_checkpoint), 'completion_checkpoint':bt.ref(checkpoint),
            'independent_success':report.get('native_success_contracts'),
            'evaluation_results':report['tasks'], 'fixed_curriculum_metrics':report.get('curriculum'),
            'programs':{task:{s['id']:s['constraint'].get('program', {}) for s in desc['stages']}
                        for task,desc in actual.items()}}
        sources[sid] = source
        for video in manifest['videos']:
            task = video['task_id']
            if task not in descriptors: continue
            filename = Path(video['trajectory'])
            item = next(x for x in manifest['trajectories'] if x['path'] == str(filename))
            if file_hash(filename) != item['sha256'] or file_hash(Path(video['path'])) != video['sha256']:
                raise ValueError('Required post-trial trajectory/video changed')
            original = load_rows(filename)
            if ([x['control_step'] for x in original] != list(range(len(original)))
                    or any(x['update'] != report['update'] or x['task_id'] != task for x in original)
                    or not (original[-1].get('terminated') or original[-1].get('truncated'))):
                raise ValueError('Required post-trial trajectory is incomplete or mixed')
            rows = copy.deepcopy(original)
            for row in rows:
                row['original_evidence_ref'] = row['evidence_ref']
                row['evidence_ref'] = 'trial/'+sid+'/'+row['evidence_ref']
                row['evidence_source'] = {k:source[k] for k in ('source_id','level','update','descriptor_hash')}
            key = str(filename)+'#'+sid
            trajectories[key] = rows
            reward = read(Path(branch_cfg['reward_config']))
            outputs, _ = replay(actual, reward, {key:rows}, diagnostics_mode='preserve_v1')
            measured.update(outputs)
            parity = max(abs(sum(s['score'] for s in outputs[row['evidence_ref']]['stages'].values())-row['reward'])
                         for row in rows[1:])
            if parity > 2e-5:
                raise ValueError('Post-trial replay does not reproduce the recorded learner reward')
            summaries = {'recorded_steps':len(rows)-1, 'open_command_steps':sum(x['action'][-1]<0 for x in rows[1:]),
                'native_success_steps':sum(bool(x.get('native_success')) for x in rows[1:]),
                'reward_range':[min(x['reward'] for x in rows[1:]),max(x['reward'] for x in rows[1:])],
                'replay_error':parity, 'trajectory':bt.ref(filename), 'video':bt.ref(Path(video['path']))}
            source.setdefault('physical_summaries', {})[task] = summaries
            centers = [(len(rows)-1,'terminal'), (max(rows[1:],key=lambda x:x['reward'])['control_step'],'maximum_recorded_reward')]
            seen = set()
            for center, reason in centers:
                width = min(3,len(rows)-1)
                start = min(max(1,center-width//2),len(rows)-width)
                end = start+width-1
                if (start,end) in seen: continue
                seen.add((start,end))
                records = []
                for row in rows[start:end+1]:
                    record = exact_evidence(row,outputs[row['evidence_ref']],actual[task])
                    site_names = branch_cfg.get('policy',{}).get('observation',{}).get('sites_by_task',{}).get(task,[])
                    record['state']['sites'].update({k:copy.deepcopy(v) for k,v in row['state'].get('sites',{}).items() if k in site_names})
                    record.update(evidence_source=row['evidence_source'], original_evidence_ref=row['original_evidence_ref'],
                        recorded_evaluation_reward=row['reward'])
                    records.append(record)
                wid = 'trial_'+digest(sid+task)[:12]+f'_{start}_{end}'
                folder = target/(digest(sid+task)[:16])
                folder.mkdir(parents=True,exist_ok=True)
                window = {'window_id':wid, 'update':report['update'], 'task_id':task,
                    'control_steps':list(range(start,end+1)), 'evidence_refs':[x['evidence_ref'] for x in records],
                    'evidence_sha256':digest(records),'reason':'Post-trial deterministic '+reason,
                    'evidence_role':'post_trial','source_id':sid,'descriptor_hash':result['descriptor_hash']}
                window.update(contact_sheet(video,window['control_steps'],folder/(wid+'.png'),cfg['temporal_evidence']['tile_size']))
                windows.append((window,records))
    required = {r['level'] for r in outcome['rows']}
    if {x['level'] for x in sources.values()} != required or not required:
        raise ValueError('Post-trial evidence omitted a tested branch')
    from .agent_feedback import write
    receipt = {'schema':POLICY,'experience':experience_ref,'comparison_result':result_ref,
        'learning_origin':'Certified course-entry learning state; no branch weights imported.',
        'sources':sources,'windows':[w for w,_ in windows],
        'sampling':'One RGB episode per task and branch at the latest evaluation; 3-step terminal and maximum-reward windows. Other episodes and full trajectories remain archived.',
        'complete_trajectories_in_prompt':False,'branches_are_one_policy_timeline':False}
    write(target/'receipt.json',receipt,immutable=True)
    return {'receipt':receipt,'windows':windows,'trajectories':trajectories,'before':measured}
