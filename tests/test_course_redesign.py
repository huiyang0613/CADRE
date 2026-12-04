"""Course-local execution and implementation-free model input."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'runtime/source'))
from cadre.framework import course_redesign as redesign, agent_feedback as hf
from cadre.framework import multilevel_feedback as levels, temporal_evidence
from cadre.framework.course_reward import check_locality
from cadre.feedback.program import programs
import test_agent_feedback as fixtures


class CourseRedesignTests(unittest.TestCase):
    def setUp(self):
        self.parent = fixtures.load('initial_descriptors.json')
        self.task = next(iter(self.parent))
        self.template = next(iter(programs(self.parent)))
        self.cfg = fixtures.config()
        self.course = {**fixtures.course_context('raise'), 'target': 'raise',
                       'training_objective': {'weights': [.2, .3, .25, .25]}}
        self.cfg['_curriculum_feedback'] = self.course
        self.cfg['_agent_context'] = {'current_course': self.course, 'context_hash': 'fixture', 'rules': {}}
        self.cfg['_agent_feedback_dir'] = '/unused'
        self.rows = fixtures.fixture(self.parent)['synthetic_fixture']
        self.evidence = {r['evidence_ref']: r for r in self.rows}
        self.cases = {'case': {'case_id': 'case', 'task_id': self.task, 'stage_id': 'stage_01',
            'template_id': self.template, 'physical_observation': 'The object stays on the table.',
            'evidence_refs': list(self.evidence), 'blocked_condition': {'implementation': 'DO_NOT_DELIVER_OLD_CODE'}}}
        self.packet = {'physical_evidence': self.rows, 'state_schema_example': self.rows[0]['state'],
            'programs': {'secret': 'DO_NOT_DELIVER_OLD_CODE'}, 'temporal_reviews': ['DO_NOT_DELIVER_OLD_CODE'],
            'case_memory': ['DO_NOT_DELIVER_OLD_CODE'], 'prior_trial_review': {'program': 'DO_NOT_DELIVER_OLD_CODE'}}
        self.limits = {'fixed_target': 'raise', 'minimum_effect_delta': .1,
                      'trial_updates': 1000, 'min_post_evaluations': 3}
        self.objective = 'Improve the observed transition to retained object elevation.'
        self.prior = {self.task: {'entries': [{'update': 1900, 'decision': 'revise', 'status': 'reviewed',
            'program': 'DO_NOT_DELIVER_OLD_CODE', 'cases': [{'case_id': 'previous',
            'physical_observation': 'Previous contact was brief.', 'hypothesis': 'Sustained contact may enable elevation.',
            'revision': {'decision': 'revise', 'falsification': 'No sustained elevation after the declared budget.',
                         'operations': ['DO_NOT_DELIVER_OLD_CODE']}}]}]}}
        with patch.object(hf, 'memory_context', return_value=self.prior):
            self.inputs = redesign.make_packet(self.cfg, self.parent, self.packet, self.evidence,
                                              self.cases, self.limits, self.objective)

    def design(self):
        return {'status': 'proposed', 'reason': 'Test a new physical course-local signal.',
            'rewards': [{'template_id': self.template, 'hypothesis': 'A concrete synthetic guidance hypothesis.',
                'alternatives': 'Insufficient control may prevent the transition.',
                'expected_online_effect': 'Improve fixed retained lift observations.', 'evidence_refs': list(self.evidence),
                'helpers': [], 'outputs': [{'name': name, 'expression_json': '{"const":0.4}'}
                    for name in ('approach_credit', 'closing_credit', 'stability_credit', 'lifting_credit')]}],
            'case_revisions': [{'case_id': 'case', 'decision': 'revise',
                **{k: 'A specific synthetic test statement.' for k in ('observation', 'hypothesis', 'reason',
                    'phase_expectation', 'native_expectation', 'falsification')}}],
            'trial': {'structural_strategy': 'Create independent physical credit signals.', 'causal_objective': self.objective,
                'predicted_transition': 'More stable held object elevation.', 'competing_explanation': 'Exploration remains insufficient.',
                'primary_metric': 'raise', 'primary_aggregation': 'each_task', 'minimum_effect_delta': .1,
                'max_updates': 1000, 'minimum_post_evaluations': 3,
                'falsification': 'No fixed lift improvement at the frozen deadline.',
                'stop_criteria': ['Stop on nonfinite rewards or protected-event changes.']},
            'unavailable_measurements': []}

    def compile(self, value=None):
        import jsonschema
        value = value or self.design()
        jsonschema.validate(value, redesign.schema(self.cases, self.limits))
        return redesign.compile_design(value, self.inputs, self.parent, self.cases, self.evidence,
                                       self.cfg['_agent_context'])

    def test_input_keeps_experience_but_excludes_old_programs_patches_and_diagnosis_trees(self):
        text = json.dumps(self.inputs)
        self.assertNotIn('DO_NOT_DELIVER_OLD_CODE', text)
        self.assertIn('No sustained elevation after the declared budget.', text)
        self.assertIn('Previous contact was brief.', text)
        self.assertGreater(len(self.inputs['failure_evidence']), 0)
        injected = {**self.inputs, 'prior_feedback': self.prior}
        with self.assertRaisesRegex(ValueError, 'allowlist'):
            redesign.transport_context(self.cfg, injected)

    def test_current_diagnosis_reward_explanations_are_not_l4_evidence(self):
        cases = copy.deepcopy(self.cases)
        cases['case']['hypothesis'] = 'DO_NOT_DELIVER_OLD_CODE: closing_credit=0.5 and Phi=0.466667.'
        cases['case']['expected_online_effect'] = 'DO_NOT_DELIVER_OLD_CODE: change the old total_score.'
        with patch.object(hf, 'memory_context', return_value=self.prior):
            inputs = redesign.make_packet(self.cfg, self.parent, self.packet, self.evidence,
                                           cases, self.limits, self.objective)
        self.assertNotIn('DO_NOT_DELIVER_OLD_CODE', json.dumps(inputs))
        self.assertEqual(inputs['observations'][0]['physical_observation'], 'The object stays on the table.')

    def test_transport_does_not_reinject_context_or_raw_memory(self):
        captured = {}
        def take_packet(folder, prompt, packet, *args):
            captured.update(packet)
            return {'synthetic': 'no provider called'}
        with tempfile.TemporaryDirectory() as tmp:
            self.cfg['_agent_feedback_dir'] = tmp
            with patch.object(hf, 'prompt_context', side_effect=AssertionError('raw context injection')), \
                 patch.object(temporal_evidence, 'reuse_archived_review', side_effect=take_packet):
                temporal_evidence.call_agent(self.cfg, Path(tmp), redesign.PROMPT, self.inputs,
                    {'type': 'object'}, [], lambda x: None, input_profile=redesign.PROFILE)
        self.assertNotIn('agent_context', captured)
        self.assertNotIn('curriculum_context', captured)
        self.assertNotIn('prior_feedback', captured)
        self.assertEqual(captured['prior_experience'], self.inputs['prior_experience'])

    def test_removed_review_policy_cannot_extend_isolated_input(self):
        injected = copy.deepcopy(self.inputs)
        injected['reward_guidance_policy'] = {'old_program': self.parent}
        with self.assertRaisesRegex(ValueError, 'allowlist'):
            redesign.transport_context(self.cfg, injected)

    def test_lift_design_preserves_shared_implementation_and_other_courses(self):
        proposal, (candidate, _) = self.compile()
        before = self.parent[self.task]['stages'][0]['constraint']['program']
        after = candidate[self.task]['stages'][0]['constraint']['program']
        self.assertEqual(before['definitions'], after['definitions'])
        self.assertEqual(before['outputs'], after['outputs'])
        for name, expr in before['diagnostics'].items(): self.assertEqual(after['diagnostics'][name], expr)
        self.assertEqual(proposal['level'], 4)
        self.assertEqual(check_locality(self.parent, candidate, self.course)['status'], 'passed')
        for index, name in enumerate(('reach', 'couple', 'raise', 'full_task')):
            cfg = copy.deepcopy(self.cfg); cfg['_curriculum_feedback'] = fixtures.course_context(name)
            old = hf.learner_signal_evidence(cfg, self.parent[self.task], self.rows)
            new = hf.learner_signal_evidence(cfg, candidate[self.task], self.rows)
            a = [row['learner_reward'] for row in old['transitions']]
            b = [row['learner_reward'] for row in new['transitions']]
            if index == 2: self.assertNotEqual(a, b)
            else: self.assertEqual(a, b)

    def test_trial_mechanism_description_need_not_repeat_the_input_objective(self):
        value = self.design()
        value['trial']['causal_objective'] = 'Test an alternative mechanism for the frozen lift target.'
        proposal, assembled = self.compile(value)
        self.assertIsNotNone(assembled)
        self.assertEqual(proposal['trial']['causal_objective'], value['trial']['causal_objective'])

    def test_old_helper_and_reward_reads_cannot_be_reused(self):
        for expression in ({'ref': 'lifting_credit'}, {'read': ['base', 'score']},
                           {'read': ['memory', 'was_holding']}, {'read': ['stages', 'stage_01', 'score']}):
            value = self.design(); value['rewards'][0]['outputs'][0]['expression_json'] = json.dumps(expression)
            with self.assertRaises(ValueError): self.compile(value)

    def test_initial_interface_matches_executable_reset_constants(self):
        interface = self.inputs['interfaces']
        self.assertNotIn('same measurement layout', interface['initial_semantics'])
        self.assertEqual(set(interface['initial_schema']['bodies']['salad_dressing_1']), {'bottom_z', 'height'})
        for field in ('bottom_z', 'height'):
            value = self.design()
            value['rewards'][0]['outputs'][0]['expression_json'] = json.dumps(
                {'read': ['initial', 'bodies', '$subject', field]})
            _, (candidate, _) = self.compile(value)
            signal = hf.learner_signal_evidence(self.cfg, candidate[self.task], self.rows)
            self.assertTrue(signal['transitions'])

    def test_undeclared_initial_fields_fail_before_candidate_execution(self):
        for path in (['initial', 'gripper', 'aperture_fraction'],
                     ['initial', 'bodies', '$subject', 'position'],
                     ['initial', 'bodies', '$subject', 'corners'],
                     ['initial', 'bodies', '$subject', 'seen_grasp'],
                     ['initial', 'bodies', 'missing_body', 'height']):
            value = self.design()
            value['rewards'][0]['outputs'][0]['expression_json'] = json.dumps({'read': path})
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, 'reset-constant interface'):
                self.compile(value)

    def test_shared_helper_side_effect_is_rejected(self):
        _, (candidate, _) = self.compile()
        program = candidate[self.task]['stages'][0]['constraint']['program']
        program['definitions']['approach_credit'] = {'const': .9}
        with self.assertRaisesRegex(ValueError, 'another course'):
            check_locality(self.parent, candidate, self.course)

    def test_out_of_course_output_is_rejected(self):
        value = self.design(); value['rewards'][0]['outputs'][0]['name'] = 'score'
        with self.assertRaisesRegex(ValueError, 'current-course output'):
            self.compile(value)

    def test_independent_admission_records_course_locality(self):
        proposal, (candidate, _) = self.compile()
        helper = fixtures.AdmissionTests(); helper.setUp()
        with tempfile.TemporaryDirectory() as tmp:
            cfg, original, history, report = helper.make_round(Path(tmp))
            cfg['_curriculum_feedback'] = copy.deepcopy(self.course)
            folder = original/'candidate_L4'
            hf.prepare_context(cfg, folder, self.parent, history[0]['report'])
            hf.write(folder/'candidate_descriptors.json', candidate)
            report.update(level=4, descriptors=str(folder/'candidate_descriptors.json'),
                          descriptor_hash=levels.digest(candidate))
            checked = hf.finish_round(cfg, folder, report, self.parent, fixtures.load('reward_config.json'),
                                      fixtures.fixture(self.parent), history, {})
            self.assertEqual(checked['admission_status'], 'trial_permitted')
            receipt = hf.read(checked['admission_receipt'])
            self.assertTrue(any(c['name'] == 'other_course_reward_preservation' for c in receipt['checks']))
            self.assertEqual(hf.verify_activation(cfg, Path(tmp), 100, checked, self.parent), candidate)


if __name__ == '__main__': unittest.main()
