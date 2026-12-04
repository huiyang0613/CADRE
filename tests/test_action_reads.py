"""Reward scores may read the policy action; completion, registers, course targets and potentials may not."""
import copy
from pathlib import Path
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'runtime/source'))
sys.path.insert(0, str(ROOT/'tests'))
from cadre.rewards.program import VERSION, Program, reads_action, validate_program
from cadre.framework import curriculum_spec as spec
from cadre.framework.curriculum import validate_descriptor
from cadre.framework.state import portable_state, with_action
from test_data_defined_courses import data_config, target
from test_curriculum_scheduler import configuration

ON_GOAL = {'op': 'ge', 'args': [{'read': ['state', 'gripper', 'aperture_fraction']}, {'const': .5}]}
# 1 for a zero command, falling toward 0 as the raw arm command grows.
CALM = {'op': 'sub', 'args': [{'const': 1.}, {'op': 'tanh', 'args': [{'op': 'div', 'args': [
    {'op': 'norm', 'args': [{'op': 'stack', 'args': [
        {'op': 'index', 'index': i, 'args': [{'read': ['state', 'action', 'raw']}]} for i in range(6)]}]},
    {'const': 10.}]}]}]}


def program(**outputs):
    base = {'score': {'op': 'mul', 'args': [{'op': 'where', 'args': [ON_GOAL, {'const': 1.}, {'const': 0.}]}, {'ref': 'calm'}]},
            'complete': ON_GOAL}
    return {'version': VERSION, 'definitions': {'calm': CALM}, 'memory': {}, 'outputs': {**base, **outputs},
            'diagnostics': {'calm': {'ref': 'calm'}}}


def state(aperture, raw=None):
    value = {'gripper': {'aperture_fraction': torch.tensor(aperture)}}
    return value if raw is None else with_action(value, torch.tensor(raw))


class ActionReadTests(unittest.TestCase):
    def test_a_score_penalizes_the_raw_command(self):
        still, spinning = [0.] * 7, [0., 0., 0., 40., -200., 5., -30.]
        outputs, _ = Program(program(), {'subject': 'cube'}).evaluate(
            {'state': state([1., 1.], [still, spinning]), 'base': {}}, torch.ones(2, dtype=torch.bool))
        self.assertEqual(outputs['complete'].tolist(), [True, True])
        self.assertAlmostEqual(outputs['score'][0].item(), 1.)
        self.assertLess(outputs['score'][1].item(), .01)

    def test_a_state_no_action_produced_reads_a_zero_command(self):
        outputs, _ = Program(program(), {'subject': 'cube'}).evaluate(
            {'state': state([1.]), 'base': {}}, torch.ones(1, dtype=torch.bool))
        self.assertAlmostEqual(outputs['score'][0].item(), 1.)

    def test_only_scores_and_diagnostics_read_the_action(self):
        validate_program(program())
        gated = {'op': 'and', 'args': [ON_GOAL, {'op': 'ge', 'args': [{'ref': 'calm'}, {'const': .5}]}]}
        register = copy.deepcopy(program())
        register['memory'] = {'peak': {'initial': {'const': 0.}, 'next': {'ref': 'calm'}}}
        reset = program(score={'read': ['initial', 'action', 'raw']})
        for label, value, message in (('complete', program(complete=gated), "Output 'complete' must not read the action"),
                                      ('hold gate', program(hold_valid=gated), "Output 'hold_valid' must not read the action"),
                                      ('register', register, "'action'"),
                                      ('reset state', reset, 'A reset state has no action')):
            with self.subTest(label), self.assertRaisesRegex(ValueError, message):
                validate_program(value)

    def test_reads_action_follows_definitions(self):
        value = program()
        self.assertTrue(reads_action(value, value['outputs']['score']))
        self.assertFalse(reads_action(value, value['outputs']['complete']))


class CourseActionTests(unittest.TestCase):
    def setUp(self):
        self.cfg = data_config(configuration())

    def test_course_targets_do_not_read_the_action(self):
        value = target(.5)
        value['outputs']['score'] = {'read': ['state', 'action', 'applied']}
        with self.assertRaisesRegex(ValueError, 'not the action'):
            spec.validate_program(value)

    def test_course_potentials_do_not_read_the_action(self):
        descriptor = {'stages': [{'id': 'stage_01', 'constraint': {'program': program()}}]}
        descriptor['stages'][0]['constraint']['program']['diagnostics']['approach_credit'] = {'const': .5}
        validate_descriptor(descriptor, self.cfg)
        descriptor['stages'][0]['constraint']['program']['diagnostics']['approach_credit'] = {'ref': 'calm'}
        with self.assertRaisesRegex(ValueError, 'stage_01/approach_credit reads the action'):
            validate_descriptor(descriptor, self.cfg)


class RecordedActionTests(unittest.TestCase):
    def test_recorded_evidence_keeps_the_action(self):
        from cadre.feedback.program import tensor_state
        raw = [[0., 0., 0., 40., -200., 5., -30.], [0.] * 7]
        recorded = portable_state(state([1., 1.], raw), 0)
        self.assertEqual(recorded['action']['raw'], raw[0])
        self.assertEqual(recorded['action']['applied'], [0., 0., 0., 1., -1., 1., -1.])
        outputs, _ = Program(program(), {'subject': 'cube'}).evaluate(
            {'state': tensor_state(recorded), 'base': {}}, torch.ones(1, dtype=torch.bool))
        self.assertLess(outputs['score'][0].item(), .01)


if __name__ == '__main__':
    unittest.main()
