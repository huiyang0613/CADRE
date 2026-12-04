"""A stall waits while recent evaluations raise the attempt's best target, up to a cap."""
import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'runtime/source'))
from cadre.framework import course_origin as origin
from cadre.framework.curriculum import Coordinator
from test_promotion_regression import configured, rated

EXTENSION = {'policy_id': origin.EXTENSION, 'max_evaluations': 10, 'min_improvement': .1}


def extended():
    cfg = configured()
    cfg['agent_runtime']['course_entry_recovery']['stall_extension'] = copy.deepcopy(EXTENSION)
    return cfg


def run(c, rates, start=100):
    """Review one evaluation per rate of the first course's target; return the decisions."""
    target = c.targets[c.state['course_index']]
    return [c.review(rated(c, start + 100*i, {target: rate}), start + 100*i)['action']
            for i, rate in enumerate(rates)]


class StallExtensionTests(unittest.TestCase):
    def test_a_flat_attempt_still_stalls_at_five(self):
        c = Coordinator(extended())
        self.assertEqual(run(c, [0, 0, 0, 0, 0])[-1], 'diagnose')
        self.assertEqual(c.state['recovery_reason'], 'stall')

    def test_rising_learning_continues_until_the_cap(self):
        c = Coordinator(extended())
        actions = run(c, [0, 0, 0, .1, .7, .7, .7, .7, .7, .7])
        self.assertEqual(actions[:-1], ['continue'] * 9)
        self.assertEqual(actions[-1], 'diagnose')
        self.assertEqual(c.state['attempt_no_advancement_count'], 10)

    def test_a_plateau_after_a_rise_stalls_five_evaluations_after_the_last_gain(self):
        c = Coordinator(extended())
        actions = run(c, [0, .3, .3, .3, .3, .3, .3])
        self.assertEqual(actions, ['continue'] * 6 + ['diagnose'])

    def test_an_extended_attempt_can_still_promote(self):
        c = Coordinator(extended())
        self.assertEqual(run(c, [0, 0, 0, 0, .7, .9, .9])[-1], 'promote')

    def test_without_the_extension_a_rise_at_five_stalls(self):
        c = Coordinator(configured())
        self.assertEqual(run(c, [0, 0, 0, 0, .7])[-1], 'diagnose')

    def test_invalid_extension_is_rejected(self):
        for change in ({'max_evaluations': 5}, {'max_evaluations': 21}, {'min_improvement': 0}, {'policy_id': 'x'}, {'extra': 1}):
            cfg = extended()
            cfg['agent_runtime']['course_entry_recovery']['stall_extension'].update(change)
            with self.subTest(change), self.assertRaisesRegex(ValueError, 'progress-extended'):
                origin.options(cfg)


if __name__ == '__main__':
    unittest.main()
