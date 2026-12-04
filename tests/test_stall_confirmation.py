"""A passing evaluation that reaches the stall count waits for its confirming evaluation."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'runtime/source'))
from cadre.framework.curriculum import Coordinator
from test_curriculum_scheduler import configuration, evaluation
from test_promotion_regression import configured


def stalled(c, count=4):
    for update in range(100, 100*count + 1, 100):
        c.review(evaluation(c, update, False), update)
    return 100*count


class StallConfirmationTests(unittest.TestCase):
    def test_a_pass_at_the_stall_count_waits_and_its_confirmation_promotes(self):
        c = Coordinator(configured())
        update = stalled(c)
        decision = c.review(evaluation(c, update+100, True), update+100)
        self.assertEqual(decision['action'], 'continue')
        self.assertFalse(c.state['recovery_required'])
        self.assertFalse(c.diagnosis_due())
        self.assertEqual((c.state['pass_streak'], c.state['no_promotion_count'],
                          c.state['attempt_no_advancement_count']), (1, 5, 5))
        self.assertEqual(c.review(evaluation(c, update+200, True), update+200)['action'], 'promote')

    def test_a_failed_confirmation_triggers_the_waiting_stall(self):
        c = Coordinator(configured())
        update = stalled(c)
        c.review(evaluation(c, update+100, True), update+100)
        decision = c.review(evaluation(c, update+200, False), update+200)
        self.assertEqual(decision['action'], 'diagnose')
        self.assertEqual((c.state['recovery_reason'], c.state['recovery_trigger']['update']), ('stall', update+200))

    def test_the_scheduler_without_course_entry_recovery_also_waits(self):
        c = Coordinator(configuration())
        update = stalled(c)
        self.assertEqual(c.review(evaluation(c, update+100, True), update+100)['action'], 'continue')
        self.assertEqual(c.review(evaluation(c, update+200, False), update+200)['action'], 'diagnose')


if __name__ == '__main__':
    unittest.main()
