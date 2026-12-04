"""Evidence larger than the request budget is reduced in a fixed order until it fits."""
import copy
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

from test_agent_feedback import config, fixture, load
from cadre.framework import agent_feedback as hf, temporal_evidence as temporal
from cadre.feedback.program import replay

COURSES = [f'course_{k:02d}' for k in range(15)]


def curriculum(seed):
    rng = random.Random(seed)
    names = [*COURSES, 'native_success']
    def cohort():
        return [{'task_id': 'task', 'episode_count': 50,
                 'success_rates': {n: rng.random() for n in names},
                 'episodes': [{n: rng.random() < .5 for n in names} for _ in range(50)]}]
    return {'target': COURSES[4], 'prior_targets': COURSES[:4], 'tasks': cohort(), 'original_tasks': cohort()}


class ReductionOrderTests(unittest.TestCase):
    def test_checkpoints_then_episodes_then_courses_then_checkpoints(self):
        forms = list(hf.evidence_reductions(6))
        self.assertEqual([f['checkpoints'] for f in forms], [5, 4, 3, 3, 3, 2, 1])
        self.assertEqual([f['episodes'] for f in forms], [True]*3 + [False]*4)
        self.assertEqual([f['courses'] for f in forms], ['all']*4 + ['current_and_previous']*3)
        self.assertEqual([f['checkpoints'] for f in hf.evidence_reductions(2)], [2, 2, 1])

    def test_metrics_keep_aggregates_and_the_current_and_previous_course(self):
        value = curriculum(0)
        reduced = hf.reduce_fixed_metrics(value, {'checkpoints': 3, 'episodes': False, 'courses': 'current_and_previous'})
        task = reduced['tasks'][0]
        self.assertNotIn('episodes', task)
        self.assertEqual(set(task['success_rates']), {COURSES[4], COURSES[3], 'native_success'})
        self.assertIn('episodes', value['tasks'][0])  # the archived report is unchanged
        self.assertIs(hf.reduce_fixed_metrics(value, hf.FULL_EVIDENCE), value)


class ReducedDiagnosisTests(unittest.TestCase):
    def test_an_oversized_window_is_diagnosed_from_a_reduced_form(self):
        parent = load('initial_descriptors.json'); task = next(iter(parent)); cfg = config()
        cfg['agent_runtime'] = {'context_budget': {'text_tokens': 16000}}
        cfg['_agent_context'] = {'profile': hf.PROFILE, 'synthetic_test': True}
        trajectories = fixture(parent); initial = trajectories['synthetic_fixture'][0]
        trajectories['synthetic_fixture'] = [{**copy.deepcopy(initial), 'control_step': step,
            'evidence_ref': 'synthetic:'+str(step)} for step in range(21)]
        before, episodes = replay(parent, load('reward_config.json'), trajectories, diagnostics_mode='preserve_v1')
        history = [{'report': {'update': u, 'tasks': [{'task_id': task, 'native_success_rate': 0.}],
                               'curriculum': curriculum(u)},
                    'manifest': {'videos': [{'task_id': task, 'trajectory': 'synthetic_fixture',
                                             'path': 'synthetic.mp4', 'frames': 20}]}}
                   for u in range(100, 700, 100)]
        packets = []
        def model(cfg, folder, prompt, packet, schema, images, validate, **kwargs):
            packets.append(packet)
            window = packet['windows'][0]
            diagnosis = {'summary': 'Synthetic test only', 'training_trend': {'checkpoint_updates': [c['update'] for c in packet['coverage']['checkpoints']],
                'direction': 'uncertain', 'evidence': 'Fixture', 'uncertainty': 'Synthetic'},
                'cases': [], 'prior_issue_reviews': [], 'physical_probes': [], 'unavailable_measurements': []}
            for stage in parent[task]['stages']:
                diagnosis['cases'].append({'case_id': task+'/'+stage['id']+'/unknown', 'stage_id': stage['id'],
                    'template_id': stage['constraint']['phase_contract']['template_id'], 'blocked': False,
                    'classification': 'unresolved', 'window_ids': [window['window_id']],
                    'blocked_condition': {'source': 'program', 'pointer': '', 'observed': 'Unknown', 'expected': 'Unknown'},
                    'physical_observation': 'Synthetic', 'hypothesis': 'Unknown', 'alternative_causes': 'Unknown',
                    'expected_online_effect': 'Unknown'})
            response = {'decision': 'finish', 'diagnosis': diagnosis, 'windows': [], 'details': []}
            validate(response)
            return response
        with tempfile.TemporaryDirectory() as temporary, patch.object(temporal, 'call_agent', side_effect=model), \
             patch.object(temporal, 'contact_sheet', return_value={'image_path': 'synthetic.png'}):
            hf.prepare_reviews(cfg, Path(temporary), parent, trajectories, before, episodes, history, [])
            reduction = packets[0]['evidence_reduction']
            self.assertEqual(reduction['checkpoints_in_window'], 6)
            self.assertLess(reduction['checkpoints_supplied'], 6)
            self.assertTrue(reduction['omitted'])
            choice = Path(temporary)/'temporal_reviews'/'task_000_evidence_reduction.json'
            self.assertTrue(choice.exists())
            supplied = [c['update'] for c in packets[0]['coverage']['checkpoints']]
            self.assertEqual(supplied, list(range(100, 700, 100))[-len(supplied):])  # the most recent are kept


if __name__ == '__main__':
    unittest.main()
