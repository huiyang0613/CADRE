"""The no-diagnosis ablation hands the proposal stage a numeric record and placeholder cases only."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'runtime/source'))
from cadre.framework import constraint_search, course_redesign as redesign, agent_feedback as hf
from cadre.framework import method_profile, no_diagnosis, temporal_evidence
from cadre.feedback.program import programs
import test_agent_feedback as fixtures


def histories(task, updates=(1500, 1600, 1700)):
    rows = []
    for i, update in enumerate(updates):
        rows.append({'manifest': {'update': update}, 'report': {'update': update,
            'tasks': [{'task_id': task, 'episode_count': 50, 'native_success_rate': .1*i, 'mean_return': 100.+i,
                       'mean_length': 300., 'episodes': [{'init_index': 'near/1', 'native_success': False}]}],
            'curriculum': {'tasks': [{'task_id': task, 'success_rates': {'stage_01': .5+.1*i, 'native_success': .1*i},
                                      'event_counts': {'secret_event': 7}}]}}})
    return rows


class NoDiagnosisTests(unittest.TestCase):
    def setUp(self):
        self.parent = fixtures.load('initial_descriptors.json')
        self.task = next(iter(self.parent))
        self.cfg = fixtures.config()
        self.cfg['ablation'] = 'no_diagnosis'
        self.course = {**fixtures.course_context('raise'), 'target': 'raise',
                       'training_objective': {'weights': [.2, .3, .25, .25]}}
        self.cfg['_curriculum_feedback'] = self.course
        self.cfg['_agent_context'] = {'current_course': self.course, 'context_hash': 'fixture', 'rules': {}}
        self.history = histories(self.task)
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.reviews, self.evidence, self.images, self.coverage = no_diagnosis.prepare_reviews(
            self.cfg, self.directory.name, self.parent, {}, {}, [], self.history, [])

    def test_profile_admits_the_ablation_and_nothing_else(self):
        cfg = json.loads((ROOT/'configs/method/cadre_v1.json').read_text())
        cfg.pop('_comment', None)
        self.assertEqual(method_profile.check({**cfg, 'ablation': 'no_diagnosis'}), method_profile.PROFILE)
        with self.assertRaises(ValueError):
            method_profile.check({**cfg, 'ablation': 'no_diagnosis_and_more'})

    def test_the_diagnosing_reader_is_replaced_without_any_agent_call(self):
        with patch.object(temporal_evidence, 'call_agent', side_effect=AssertionError('agent called')):
            reviews, evidence, images, _ = temporal_evidence.prepare_reviews(
                self.cfg, self.directory.name, self.parent, {}, {}, [], self.history, [])
        self.assertEqual((reviews, images), (self.reviews, []))
        self.assertTrue((Path(self.directory.name)/'temporal_review.json').exists())

    def test_one_placeholder_case_per_editable_template_passes_the_case_provenance_check(self):
        cases = constraint_search.collect_cases({'temporal_reviews': self.reviews}, self.parent, self.evidence)
        allowed = set(self.course['allowed_stage_ids'])
        self.assertEqual({c['stage_id'] for c in cases.values()}, allowed)
        self.assertTrue(all(not c['blocked'] for c in cases.values()))

    def test_nothing_physical_is_supplied_only_the_numbers(self):
        text = json.dumps([self.reviews, self.evidence])
        for withheld in ('secret_event', 'init_index', '"state"', 'position', 'rgb'):
            self.assertNotIn(withheld, text)
        record = self.evidence[next(iter(self.evidence))]['evaluation_record']
        self.assertEqual([r['update'] for r in record], [1500, 1600, 1700])
        self.assertEqual(record[-1]['native_success_rate'], .2)
        self.assertEqual(record[-1]['course_success_rates']['stage_01'], .7)
        self.assertEqual(record[-1]['mean_return'], 102.)

    def test_redesign_input_cites_the_numeric_record_and_normal_runs_still_need_observations(self):
        cases = {c['case_id']: {**c, 'task_id': self.task} for r in self.reviews for c in r['diagnosis']['cases']}
        limits = {'fixed_target': 'raise', 'minimum_effect_delta': .1, 'trial_updates': 1000, 'min_post_evaluations': 3}
        packet = {'physical_evidence': list(self.evidence.values()), 'state_schema_example': {'bodies': {}}}
        with patch.object(hf, 'memory_context', return_value=None):
            inputs = redesign.make_packet(self.cfg, self.parent, packet, self.evidence, cases, limits, 'objective')
            self.assertEqual([r['evidence_ref'] for r in inputs['failure_evidence']], list(self.evidence))
            self.assertEqual(inputs['sampling']['policy'], 'numeric_record_only')
            self.assertNotIn('state', inputs['failure_evidence'][0])
            normal = copy.deepcopy(self.cfg)
            del normal['ablation']
            with self.assertRaises(ValueError):
                redesign.make_packet(normal, self.parent, {**packet, 'physical_evidence': []}, {}, cases, limits, 'objective')

    def test_a_redesign_that_cites_the_record_compiles(self):
        cases = {c['case_id']: {**c, 'task_id': self.task} for r in self.reviews for c in r['diagnosis']['cases']}
        limits = {'fixed_target': 'raise', 'minimum_effect_delta': .1, 'trial_updates': 1000, 'min_post_evaluations': 3}
        packet = {'physical_evidence': list(self.evidence.values()), 'state_schema_example': {'bodies': {}}}
        with patch.object(hf, 'memory_context', return_value=None):
            inputs = redesign.make_packet(self.cfg, self.parent, packet, self.evidence, cases, limits, 'objective')
        template = next(iter(programs(self.parent)))
        statement = 'A specific synthetic test statement.'
        value = {'status': 'proposed', 'reason': 'Test a new physical course-local signal.',
            'rewards': [{'template_id': template, 'hypothesis': 'A concrete synthetic guidance hypothesis.',
                'alternatives': 'Insufficient control may prevent the transition.',
                'expected_online_effect': 'Improve fixed retained lift observations.', 'evidence_refs': list(self.evidence),
                'helpers': [], 'outputs': [{'name': name, 'expression_json': '{"const":0.4}'}
                    for name in ('approach_credit', 'closing_credit', 'stability_credit', 'lifting_credit')]}],
            'case_revisions': [{'case_id': cid, 'decision': 'revise' if case['template_id'] == template else 'keep',
                **{k: statement for k in ('observation', 'hypothesis', 'reason', 'phase_expectation',
                                          'native_expectation', 'falsification')}} for cid, case in cases.items()],
            'trial': {'structural_strategy': 'Create independent physical credit signals.', 'causal_objective': 'objective',
                'predicted_transition': 'More stable held object elevation.', 'competing_explanation': 'Exploration remains insufficient.',
                'primary_metric': 'raise', 'primary_aggregation': 'each_task', 'minimum_effect_delta': .1,
                'max_updates': 1000, 'minimum_post_evaluations': 3,
                'falsification': 'No fixed lift improvement at the frozen deadline.',
                'stop_criteria': ['Stop on nonfinite rewards or protected-event changes.']},
            'unavailable_measurements': []}
        redesign.compile_design(value, inputs, self.parent, cases, self.evidence, self.cfg['_agent_context'])


if __name__ == '__main__':
    unittest.main()
