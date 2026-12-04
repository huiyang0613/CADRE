"""Lossless transport and explicit bounded reads; no provider or simulator calls."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from test_agent_feedback import config, fixture, load, ROOT
from cadre.framework import agent_feedback as hf, temporal_evidence as temporal
from cadre.feedback.program import replay


def decode(text):
    envelope = json.loads(text)
    if envelope.get('encoding') == 'shared_values.v1':
        envelope = temporal.unpack_shared_values(envelope)
    return temporal.unpack_tables(envelope['packet'])


class ContextBudgetTests(unittest.TestCase):
    def test_lossless_types_shapes_absence_and_negative_zero(self):
        packet = {'rows': [{'float': -0.0 if i == 0 else i/10000., 'boolean': bool(i%2),
            'integer': i, 'null': None, 'empty': [], 'matrix': [[0., 1.], [1., 0.]],
            'evidence': 'episode.jsonl.gz:'+str(i)} for i in range(20)],
            'nonuniform': [{'x': None}, {}, {'x': [1]}, {'x': {'nested': 2}}]}
        restored = decode(temporal.table_transport(packet))
        dump = lambda value: json.dumps(value, sort_keys=True, separators=(',',':'))
        self.assertEqual(dump(restored), dump(packet))
        self.assertNotEqual(type(restored['rows'][0]['boolean']), type(restored['rows'][0]['integer']))


    def test_followup_read_preserves_exact_intervals_and_coverage(self):
        parent = load('initial_descriptors.json'); task = next(iter(parent)); cfg = config()
        cfg['agent_runtime'] = {'context_budget': {'text_tokens': 64000}}
        cfg['_agent_context'] = {'profile':hf.PROFILE, 'synthetic_test': True}
        trajectories = fixture(parent); initial = trajectories['synthetic_fixture'][0]
        trajectories['synthetic_fixture'] = [{**copy.deepcopy(initial), 'control_step': step,
            'evidence_ref': 'synthetic:'+str(step)} for step in range(21)]
        before, episodes = replay(parent, load('reward_config.json'), trajectories, diagnostics_mode='preserve_v1')
        history = [{'report': {'update':100, 'tasks':[{'task_id':task, 'native_success_rate':0.}]},
            'manifest': {'videos':[{'task_id':task, 'trajectory':'synthetic_fixture', 'path':'synthetic.mp4', 'frames':20}]}}]
        calls = []
        def model(cfg, folder, prompt, packet, schema, images, validate, **kwargs):
            calls.append(packet)
            if len(calls) == 1:
                self.assertIn([8,13], packet['coverage']['checkpoints'][0]['unread_step_ranges'])
                response = {'decision':'read', 'diagnosis':None, 'windows':[{'update':100,
                    'start_step':8, 'end_step':10, 'reason':'Synthetic provenance test'}], 'details':[]}
            else:
                window = next(w for w in packet['windows'] if w['start_step']==8)
                diagnosis = {'summary':'Synthetic test only', 'training_trend':{'checkpoint_updates':[100],
                    'direction':'uncertain', 'evidence':'Fixture', 'uncertainty':'Synthetic'},
                    'cases':[], 'prior_issue_reviews':[], 'physical_probes':[], 'unavailable_measurements':[]}
                for stage in parent[task]['stages']:
                    diagnosis['cases'].append({'case_id':task+'/'+stage['id']+'/unknown', 'stage_id':stage['id'],
                        'template_id':stage['constraint']['phase_contract']['template_id'], 'blocked':False,
                        'classification':'unresolved', 'window_ids':[window['window_id']],
                        'blocked_condition':{'source':'program','pointer':'','observed':'Unknown','expected':'Unknown'},
                        'physical_observation':'Synthetic', 'hypothesis':'Unknown', 'alternative_causes':'Unknown',
                        'expected_online_effect':'Unknown'})
                response = {'decision':'finish', 'diagnosis':diagnosis, 'windows':[], 'details':[]}
            import jsonschema
            jsonschema.validate(response, schema); validate(response)
            return response
        with tempfile.TemporaryDirectory() as temporary, patch.object(temporal,'call_agent',side_effect=model), patch.object(temporal,'contact_sheet',return_value={'image_path':'synthetic.png'}):
            reviews, evidence, images, coverage = hf.prepare_reviews(cfg,Path(temporary),parent,trajectories,before,episodes,history,[])
            self.assertEqual(len(calls),2)
            self.assertEqual(reviews[0]['diagnosis']['cases'][0]['evidence_refs'],['synthetic:8','synthetic:9','synthetic:10'])
            self.assertEqual(coverage[0]['checkpoints'][0]['unread_step_ranges'],[[11,13]])
            self.assertFalse(coverage[0]['full_video_claimed_viewed'])
            self.assertTrue(all(m['text_tokens']<=64000 for m in coverage[0]['request_metrics']))

    def test_budget_is_checked_before_provider_and_records_actual_transport(self):
        cfg = config(); cfg['agent_runtime']={'context_budget':{'text_tokens':16000}}
        cfg['_agent_context']={'synthetic_test':True}
        packet={'reading_protocol':'agent_bounded_context_v1','large_unique_text':' '.join('unique_token_'+str(i) for i in range(12000))}
        with tempfile.TemporaryDirectory() as temporary, patch.object(temporal.subprocess,'run') as provider:
            with self.assertRaisesRegex(ValueError,'declared text budget'):
                temporal.call_agent(cfg,Path(temporary),'Synthetic budget test',packet,{'type':'object'},[],lambda value:None)
            provider.assert_not_called()
            metrics=json.loads((Path(temporary)/'input_metrics.json').read_text())
            self.assertGreater(metrics['text_tokens'],16000)
            self.assertTrue(metrics['round_trip_verified'])
            self.assertIsNone(metrics['image_tokens'])
            self.assertTrue((Path(temporary)/'transported_packet.json').exists())


if __name__=='__main__':
    unittest.main()
