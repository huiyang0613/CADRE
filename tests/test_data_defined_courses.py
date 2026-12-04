"""Data-defined curricula: course validation, frozen targets, potentials and promotion."""
import copy
from pathlib import Path
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'runtime/source'))
sys.path.insert(0, str(ROOT/'tests'))
from cadre.framework import curriculum_spec as spec
from cadre.framework.curriculum import Coordinator, RewardSession, validate_descriptor
from test_curriculum_scheduler import configuration


def target(threshold):
    aperture = {'read': ['state', 'gripper', 'aperture_fraction']}
    return {'version': 'cadre.constraint_program.v1', 'definitions': {}, 'memory': {},
            'outputs': {'score': aperture, 'complete': {'op': 'ge', 'args': [aperture, {'const': threshold}]}}}


def courses():
    return [{'id': 'approach', 'horizon': 120, 'prerequisites': [], 'hold_steps': 2, 'program': target(.5),
             'potential': [{'source': 'diagnostic', 'stage': 'stage_01', 'name': 'approach_credit', 'weight': .5},
                           {'source': 'target', 'course': 'approach', 'weight': .5}]},
            {'id': 'engage', 'horizon': 200, 'prerequisites': ['approach'], 'hold_steps': 3, 'program': target(.9),
             'potential': [{'source': 'target', 'course': 'engage', 'weight': 1.}]},
            {'id': 'full_task', 'horizon': 300}]


def data_config(base):
    cfg = copy.deepcopy(base)
    cfg['curriculum'].update(course_adapter=spec.DATA_ADAPTER, courses=courses())
    return cfg


class CourseValidationTests(unittest.TestCase):
    def setUp(self):
        self.cfg = data_config(configuration())

    def test_valid_courses_define_metrics_and_events(self):
        spec.validate_courses(self.cfg)
        self.assertEqual(spec.course_ids(self.cfg), ('approach', 'engage', 'full_task'))
        self.assertEqual(spec.course_targets(self.cfg), ('approach', 'engage', 'native_success'))
        self.assertEqual(spec.metric_names(self.cfg), ('approach', 'engage', 'native_success'))
        self.assertEqual(spec.event_names(self.cfg), ('approach', 'engage'))
        self.assertEqual(set(spec.physical_programs(self.cfg)), {'approach', 'engage'})

    def test_invalid_courses_are_rejected(self):
        def changed(edit):
            cfg = copy.deepcopy(self.cfg); edit(cfg['curriculum']['courses']); return cfg
        cases = {
            'own course IDs': changed(lambda c: c[0].update(id='lift')),
            'linear sequence': changed(lambda c: c[1].update(prerequisites=[])),
            'sum to one': changed(lambda c: c[0]['potential'][0].update(weight=.7)),
            'current or an earlier': changed(lambda c: c[0]['potential'][1].update(course='engage')),
            'Unknown potential source': changed(lambda c: c[1]['potential'][0].update(source='reward')),
            'native success': changed(lambda c: c[-1].update(program=target(.5))),
            'hold duration': changed(lambda c: c[0].update(hold_steps=0)),
            'Invalid data-defined course': changed(lambda c: c[0].update(retention_weight=.5)),
        }
        for message, cfg in cases.items():
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                spec.validate_courses(cfg)

    def test_learned_reward_must_keep_potential_diagnostics(self):
        descriptor = {'stages': [{'id': 'stage_01', 'constraint': {'program': {'diagnostics': {'approach_credit': {}}}}}]}
        validate_descriptor(descriptor, self.cfg)
        del descriptor['stages'][0]['constraint']['program']['diagnostics']['approach_credit']
        with self.assertRaisesRegex(ValueError, 'stage_01/approach_credit'):
            validate_descriptor(descriptor, self.cfg)


class DataDefinedSessionTests(unittest.TestCase):
    def setUp(self):
        from test_agent_feedback import config, fixture, load
        from cadre.framework.config import reward_config
        from cadre.rewards.program import ProgramConstraintScoreSession
        self.cfg = data_config(config())
        self.cfg['runtime_mode'] = 'training'
        descriptors = load('initial_descriptors.json')
        self.descriptor = descriptors[next(iter(descriptors))]
        self.rows = next(iter(fixture(descriptors).values()))
        reward = reward_config(self.cfg)
        self.base = ProgramConstraintScoreSession(self.descriptor, reward, device='cpu', diagnostics_mode='preserve_v1')
        self.session = RewardSession(self.base, self.descriptor, self.cfg, reward, 'cpu')

    def state(self, aperture):
        from cadre.feedback.program import tensor_state
        row = copy.deepcopy(self.rows[0]['state'])
        row['gripper']['aperture_fraction'] = aperture
        return tensor_state(row)

    def test_target_hold_terminates_course_with_weighted_potential(self):
        session = self.session
        session.reset(self.state(.2))
        approach = self.base.program_results[0][1]['approach_credit'].to(self.base.dtype)
        self.assertTrue(torch.allclose(session.previous_potential, .5*approach + .5*.2))
        first = session.step(self.state(.6))
        self.assertFalse(first['curriculum_terminated'].any())
        second = session.step(self.state(.6))
        self.assertTrue(second['curriculum_terminated'].all())
        self.assertIn('curriculum_potential', second)
        session.record(torch.zeros(1, 7), torch.tensor([False]))
        report = session.report()
        self.assertEqual(report['success_counts'], {'approach': 1, 'engage': 0, 'native_success': 0})
        self.assertEqual(report['event_counts'], {'approach': 1, 'engage': 0})

    def test_full_task_keeps_learned_reward(self):
        session = self.session
        session.rehearsal = 0.  # isolate the full-task reward from course rehearsal worlds
        session.course_index = 2
        session.reset(self.state(.95))
        result = session.step(self.state(.95))
        self.assertNotIn('curriculum_potential', result)
        self.assertNotIn('full_task_reward', result)
        self.assertFalse(result['curriculum_terminated'].any())
        session.record(torch.zeros(1, 7), torch.tensor([True]))
        self.assertEqual(session.report()['success_counts']['native_success'], 1)


class DataDefinedPromotionTests(unittest.TestCase):
    def test_promotion_follows_declared_course_targets(self):
        cfg = data_config(configuration())
        coordinator = Coordinator(cfg)
        def report(update, passed):
            # Task success is reached only in the final course here.
            counts = {name: (10 if passed and name != 'native_success' else 0) for name in spec.metric_names(cfg)}
            task = {'task_id': 'synthetic/task', 'episode_count': 10, 'success_counts': counts,
                    'success_rates': {k: v/10 for k, v in counts.items()}, 'event_counts': {},
                    'gripper_switch_fraction': 0., 'arm_action_saturation_fraction': 0.}
            return {'update': update, 'checkpoint': f'checkpoints/update_{update:06d}.pt', 'descriptor_hash': 'R0',
                    'curriculum': {**coordinator.summary(), 'tasks': [task]}, 'tasks': [{'task_id': 'synthetic/task', 'episode_count': 10}]}
        self.assertEqual(coordinator.review(report(100, True), 100)['action'], 'continue')
        decision = coordinator.review(report(200, True), 200)
        self.assertEqual((decision['action'], decision['next_course']), ('promote', 'engage'))
        self.assertEqual(coordinator.summary()['target'], 'engage')


class DataDefinedFeedbackTests(unittest.TestCase):
    """The feedback context keeps the pick/place shape, filled from declared courses."""

    def setUp(self):
        from test_agent_feedback import config, load
        self.cfg = data_config(config())
        descriptors = load('initial_descriptors.json')
        self.task = next(iter(descriptors))
        self.descriptors = descriptors

    def context(self, index):
        from cadre.framework.curriculum import feedback_context
        coordinator = Coordinator(self.cfg)
        coordinator.state['course_index'] = index
        task = {'task_id': self.task, 'episode_count': 10, 'success_rates': {}, 'success_counts': {}}
        return feedback_context(self.cfg, {'curriculum': coordinator.state_dict()},
                                {'curriculum': {'tasks': [task], 'original_tasks': None}})

    def test_context_is_filled_from_the_current_course(self):
        first, final = self.context(0), self.context(2)
        self.assertEqual((first['course'], first['course_index'], first['full_task']), ('approach', 0, False))
        self.assertEqual(first['allowed_stage_ids'], ['stage_01'])
        self.assertEqual(first['training_objective']['credit_diagnostics'], ['approach_credit'])
        self.assertEqual(first['training_objective']['weights'], [.5])
        self.assertEqual(first['prior_targets'], [])
        self.assertEqual(final['prior_targets'], ['approach', 'engage'])
        self.assertTrue(final['full_task'])
        self.assertEqual(final['allowed_stage_ids'], [s['id'] for s in self.descriptors[self.task]['stages']])
        self.assertIsNone(final['training_objective']['weights'])
        self.assertEqual(Coordinator(self.cfg).summary()['prior_targets'], [])

    def test_course_signals_and_locality(self):
        from cadre.framework import course_reward as cr
        first = self.context(0)
        program = self.descriptors[self.task]['stages'][0]['constraint']['program']
        self.assertEqual(set(cr.active_roots(program, first)), {'approach_credit'})
        self.assertEqual(cr.allowed_aliases(first), {'course_approach_approach_credit'})
        self.assertEqual(cr.shaping_diagnostics(first), {'approach_credit'})
        self.assertEqual(cr.active_roots(program, self.context(2)), {'score': program['outputs']['score']})
        # A course-local alias edits only the approach course.
        local = copy.deepcopy(self.descriptors)
        diagnostics = local[self.task]['stages'][0]['constraint']['program']['diagnostics']
        diagnostics['course_approach_approach_credit'] = {'const': .5}
        self.assertEqual(cr.check_locality(self.descriptors, local, first)['editable_course'], 'approach')
        # The engage course reads the same diagnostic through its own potential.
        self.cfg['curriculum']['courses'][1]['potential'] = [
            {'source': 'diagnostic', 'stage': 'stage_01', 'name': 'approach_credit', 'weight': 1.}]
        shared = copy.deepcopy(self.descriptors)
        shared[self.task]['stages'][0]['constraint']['program']['diagnostics']['approach_credit'] = {'const': .5}
        with self.assertRaisesRegex(ValueError, 'changed another course: engage'):
            cr.check_locality(self.descriptors, shared, self.context(0))

    def test_revision_keeps_potential_diagnostics_and_scope(self):
        from cadre.framework.curriculum import validate_revision
        first = self.context(0)
        removed = copy.deepcopy(self.descriptors)
        del removed[self.task]['stages'][0]['constraint']['program']['diagnostics']['approach_credit']
        with self.assertRaisesRegex(ValueError, 'potential diagnostic'):
            validate_revision(self.descriptors, removed, first)
        outside = copy.deepcopy(self.descriptors)
        outside[self.task]['stages'][1]['description'] = 'edited'
        with self.assertRaisesRegex(ValueError, 'outside the course potential'):
            validate_revision(self.descriptors, outside, first)
        validate_revision(self.descriptors, outside, self.context(2))

    def test_retention_and_structural_objectives(self):
        from cadre.framework import retention_policy as retention
        from cadre.framework.feedback_escalation import declared_objective
        middle, final = self.context(1), self.context(2)
        self.assertEqual(retention.prior_targets(final), ('approach', 'engage'))
        self.assertEqual(retention.retained_metrics(middle['course_index'], course=middle), ('approach',))
        # The full-task course reports earlier targets without letting them veto.
        self.assertEqual(retention.retained_metrics(final['course_index'], course=final), ())
        rates = {cohort: {self.task: {'approach': 0., 'engage': 0., final['target']: .6}} for cohort in ('tasks', 'original_tasks')}
        baseline = {**final, 'original_tasks': [{'task_id': self.task, 'success_rates': {'approach': 1., 'engage': 1., final['target']: 0.}}],
                    'tasks': [{'task_id': self.task, 'success_rates': {'approach': 1., 'engage': 1., final['target']: 0.}}]}
        summary = retention.summarize_retention(rates, baseline)
        self.assertEqual((summary['retention_delta'], summary['retention_metrics']), (0., []))
        self.assertEqual(summary['retention_metric_deltas']['engage'], -1.)
        objective = declared_objective(self.context(0))
        self.assertEqual(objective['credit_diagnostics'], ['approach_credit', 'course_approach_approach_credit'])


if __name__ == '__main__':
    unittest.main()
