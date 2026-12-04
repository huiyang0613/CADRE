"""Branch identities and reward versions survive bounded diagnosis delivery."""
import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from test_agent_feedback import load, config, fixture
from cadre.framework import agent_feedback as hf, temporal_evidence as temporal, trial_evidence
from cadre.feedback.program import replay


class BranchEvidenceTests(unittest.TestCase):
    def test_new_branch_windows_reach_the_first_diagnosis_and_remain_citable(self):
        parent = load('initial_descriptors.json'); task = next(iter(parent))
        cfg = config(); cfg['agent_runtime'] = {'context_budget': {'text_tokens':64000}}
        cfg['_agent_context'] = {'synthetic_test':True}
        trajectories = fixture(parent)
        before, episodes = replay(parent,load('reward_config.json'),trajectories,diagnostics_mode='preserve_v1')
        history = [{'report':{'update':100,'tasks':[{'task_id':task,'native_success_rate':0.}]},
                    'manifest':{'videos':[{'task_id':task,'trajectory':'synthetic_fixture','path':'base.mp4','frames':3}]}}]
        windows, sources, trial_rows, measured = [], {}, {}, {}
        for level in (2,4):
            sid = 'comparison/L'+str(level)
            rows = copy.deepcopy(trajectories['synthetic_fixture'])
            for row in rows:
                row.update(update=200,evidence_ref='trial/'+sid+'/update_000200/episode:'+str(row['control_step']))
            values,_ = replay(parent,load('reward_config.json'),{sid:rows},diagnostics_mode='preserve_v1')
            records = [temporal.exact_evidence(row,values[row['evidence_ref']],parent[task]) for row in rows[1:]]
            for row in records:
                row.update(evidence_source={'source_id':sid,'level':level,'update':200,'descriptor_hash':str(level)},
                           recorded_evaluation_reward=1.)
            sources[sid] = {'source_id':sid,'level':level,'update':200,'descriptor_hash':str(level),
                            'programs':{task:{s['id']:s['constraint'].get('program',{}) for s in parent[task]['stages']}}}
            windows.append(({'window_id':'trial_L'+str(level),'update':200,'task_id':task,
                'evidence_role':'post_trial','source_id':sid,'descriptor_hash':str(level),'control_steps':[1,2,3],
                'evidence_refs':[r['evidence_ref'] for r in records],'evidence_sha256':'fixture','reason':'terminal',
                'image_path':'trial.png'},records))
            trial_rows[sid]=rows;measured.update(values)
        bundle = {'receipt':{'sources':sources},'windows':windows,'trajectories':trial_rows,'before':measured}
        packets=[]
        def provider(cfg,folder,prompt,packet,schema,images,validate,**kwargs):
            packets.append(packet)
            self.assertEqual(packet['checkpoint_updates'],[100])
            self.assertEqual({w['source_id'] for w in packet['windows'] if w.get('evidence_role')=='post_trial'},set(sources))
            cases=[{'case_id':task+'/'+s['id']+'/post_trial','stage_id':s['id'],
                    'template_id':s['constraint']['phase_contract']['template_id'],'blocked':True,
                    'classification':'unresolved','window_ids':['trial_L2','trial_L4'] if s==parent[task]['stages'][0] else ['trial_L4'],
                    'blocked_condition':{'source':'program','pointer':'','observed':'Fixture','expected':'Fixture'},
                    'physical_observation':'Fixture','hypothesis':'Unknown','alternative_causes':'Unknown',
                    'expected_online_effect':'Unknown'} for s in parent[task]['stages']]
            response={'decision':'finish','diagnosis':{'summary':'Synthetic branch observations',
                'training_trend':{'checkpoint_updates':[100],'direction':'uncertain','evidence':'Fixture','uncertainty':'Fixture'},
                'cases':cases,'prior_issue_reviews':[],'physical_probes':[],'unavailable_measurements':[]},'windows':[],'details':[]}
            bad=copy.deepcopy(response)
            for c in bad['diagnosis']['cases']:c['window_ids']=['trial_L4']
            with self.assertRaisesRegex(ValueError,'every tested branch'):validate(bad)
            validate(response);return response
        with tempfile.TemporaryDirectory() as directory, patch.object(trial_evidence,'load',return_value=bundle), \
             patch.object(temporal,'contact_sheet',return_value={'image_path':'base.png'}), \
             patch.object(temporal,'call_agent',side_effect=provider):
            reviews,evidence,_,coverage=hf.prepare_reviews(cfg,Path(directory),parent,trajectories,before,episodes,history,[])
        self.assertEqual(len(packets),1)
        self.assertEqual(reviews[0]['diagnosis']['cases'][0]['evidence_windows'][0]['update'],200)
        self.assertTrue(all(x.startswith('trial/comparison/L4/') for x in reviews[0]['diagnosis']['cases'][1]['evidence_refs']))
        self.assertEqual(coverage[0]['post_trial_evidence']['required_sources_delivered'],sorted(sources))
        self.assertEqual(len([r for r in evidence if r.startswith('trial/')]),6)

    def test_branch_program_validation_uses_the_cited_reward_and_rejects_cross_branch_refs(self):
        parent=load('initial_descriptors.json');task=next(iter(parent));sid=parent[task]['stages'][0]['id']
        refs=['trial/comparison/L4/episode:'+str(i) for i in (10,11,12)]
        source='comparison/L4'
        evidence={ref:{'evidence_source':{'source_id':source}} for ref in refs}
        window={'update':200,'control_steps':[10,11,12],'evidence_refs':refs,'evidence_role':'post_trial','source_id':source}
        cases=[{'case_id':task+'/'+s['id']+'/trial','stage_id':s['id'],
                'template_id':s['constraint']['phase_contract']['template_id'],'evidence_refs':refs,
                'evidence_windows':[{'update':200,'start_step':10,'end_step':12,'evidence_refs':refs}],
                'blocked_condition':{'source':'program','pointer':'/definitions/branch_only' if s['id']==sid else ''}}
               for s in parent[task]['stages']]
        response={'training_trend':{'checkpoint_updates':[100]},'cases':cases,'prior_issue_reviews':[],
                  'additional_windows':[],'physical_probes':[]}
        programs={ref:{sid:{'definitions':{'branch_only':{'const':.5}}}} for ref in refs}
        arguments=(response,parent[task],{100:{}},{},evidence,[window],{'window_steps':11})
        temporal.validate_structured_diagnosis(*arguments,evidence_programs=programs)
        with self.assertRaisesRegex(ValueError,'pointer is absent'):
            temporal.validate_structured_diagnosis(*arguments)
        evidence[refs[1]]['evidence_source']['source_id']='comparison/L2'
        with self.assertRaisesRegex(ValueError,'branch identity'):
            temporal.validate_structured_diagnosis(*arguments,evidence_programs=programs)


if __name__=='__main__':unittest.main()
