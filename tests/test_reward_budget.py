"""Diagnosis rounds that may generate rewards are limited per course and per run; a spent budget ends training."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'runtime/source'))
from cadre.framework import reward_budget
from cadre.framework.curriculum import Coordinator
from test_promotion_regression import configured, rated

RULE = {'policy_id': reward_budget.POLICY, 'max_rounds_per_course': 2, 'max_rounds_per_run': 3}
ROW = {'evaluation_id': 'evaluation'}


def budgeted(rule=RULE):
    cfg = configured()
    cfg['agent_runtime']['reward_budget'] = dict(rule)
    return Coordinator(cfg)


def request(c, update, kind='diagnosis', **extra):
    c._request(update, ROW, kind=kind, final=False, **extra)
    return c.state.get('early_stop')


class RewardBudgetTests(unittest.TestCase):
    def test_rounds_are_limited_per_course_then_per_run(self):
        c = budgeted()
        self.assertIsNone(request(c, 100))
        self.assertIsNone(request(c, 200, kind='reward_retry'))
        stop = request(c, 300)
        self.assertEqual((stop['reason'], stop['scope'], stop['spent']['run']), ('reward_budget_exhausted', 'course', 2))
        c.state.pop('early_stop')
        c.state['course_index'] = 1
        self.assertIsNone(request(c, 400))
        self.assertEqual(request(c, 500)['scope'], 'run')

    def test_reviews_retries_of_a_deferred_request_and_branches_are_not_charged(self):
        c = budgeted({**RULE, 'max_rounds_per_course': 1, 'max_rounds_per_run': 1})
        request(c, 100, kind='trial_review')
        request(c, 200, charged=False)
        self.assertEqual(reward_budget.spent(c.state)['run'], 0)
        cfg = configured()
        cfg['agent_runtime']['reward_budget'] = dict(RULE)
        cfg['_agent_branch'] = {'max_trial_updates': 1000}
        branch = Coordinator(cfg)
        for update in (100, 200, 300, 400):
            self.assertIsNone(request(branch, update))
        self.assertEqual(reward_budget.spent(branch.state)['run'], 0)

    def test_a_stall_with_a_spent_budget_ends_with_the_best_checkpoint(self):
        c = budgeted({**RULE, 'max_rounds_per_course': 1, 'max_rounds_per_run': 1})
        reward_budget.charge(c.state, {'request_id': 'earlier', 'kind': 'diagnosis', 'trigger_update': 0}, 0)
        decisions = []
        for k, rate in enumerate((.3, .5, .2, .1, .1)):
            update = 100*(k+1)
            report = rated(c, update, {'reach': .1})
            report['curriculum']['original_tasks'] = [{'success_rates': {'native_success': rate}}]
            decisions.append(c.review(report, update))
        self.assertFalse(decisions[-1]['diagnosis_due'])
        stop = c.state['early_stop']
        self.assertEqual((stop['best'], stop['best_update'], stop['best_checkpoint']),
                         (.5, 200, 'checkpoints/update_000200.pt'))
        self.assertFalse(c.state['recovery_required'])

    def test_null_limits_never_end_training(self):
        # The CADRE profile sets no round limit; rounds are still recorded.
        c = budgeted({**RULE, 'max_rounds_per_course': None, 'max_rounds_per_run': None})
        for update in range(100, 2100, 100):
            self.assertIsNone(request(c, update, kind='reward_retry'))
        self.assertEqual(reward_budget.spent(c.state)['run'], 20)

    def test_the_budget_is_validated(self):
        for change in ({'policy_id': 'other'}, {'max_rounds_per_course': 0}, {'max_rounds_per_course': 7},
                       {'max_rounds_per_run': 51}, {'extra': 1}, {'max_rounds_per_run': 'many'}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                reward_budget.options({'agent_runtime': {'reward_budget': {**RULE, **change}}})


if __name__ == '__main__':
    unittest.main()
