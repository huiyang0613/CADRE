"""Rival reward branches stop once one promotes, at a matched PPO update."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'runtime/source'))
from cadre.framework import branch_trials
from cadre.framework.multilevel_feedback import EARLY_STOP


def cfg(early=True):
    return {'agent_runtime': {'multilevel': {'early_stop': EARLY_STOP} if early else {}}}


class MatchedEarlyStopTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.comparison = Path(self.tmp.name)
        for level in range(1, 5):
            (self.comparison/f'L{level}').mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def branch(self, level):
        return self.comparison/f'L{level}', {'level': level, 'start_update': 1000}

    def test_rivals_stop_at_their_first_boundary_after_the_promotion(self):
        output, branch = self.branch(2)
        self.assertIsNone(branch_trials.matched_promotion(cfg(), output, 1300, branch, promoted=True))
        rival_output, rival = self.branch(1)
        # A slower rival keeps training until it reaches the promoted update.
        self.assertIsNone(branch_trials.matched_promotion(cfg(), rival_output, 1200, rival, promoted=False))
        self.assertEqual(branch_trials.matched_promotion(cfg(), rival_output, 1300, rival, promoted=False),
                         {'level': 2, 'update': 1300})
        self.assertEqual(branch_trials.matched_promotion(cfg(), rival_output, 1400, rival, promoted=False)['level'], 2)

    def test_earliest_promotion_ends_rivals_and_a_matched_promotion_is_still_recorded(self):
        for level, update in ((3, 1500), (2, 1300)):
            output, branch = self.branch(level)
            branch_trials.matched_promotion(cfg(), output, update, branch, promoted=True)
        output, branch = self.branch(4)
        self.assertEqual(branch_trials.matched_promotion(cfg(), output, 1600, branch, promoted=False)['level'], 2)
        # A rival promoting at the same update writes its own record and continues to selection.
        output, branch = self.branch(1)
        self.assertIsNone(branch_trials.matched_promotion(cfg(), output, 1300, branch, promoted=True))
        self.assertTrue((self.comparison/'promotions'/'L1.json').is_file())

    def test_disabled_without_the_policy_or_for_the_control(self):
        output, branch = self.branch(2)
        branch_trials.matched_promotion(cfg(), output, 1300, branch, promoted=True)
        rival_output, rival = self.branch(1)
        self.assertIsNone(branch_trials.matched_promotion(cfg(early=False), rival_output, 1400, rival, promoted=False))
        self.assertIsNone(branch_trials.matched_promotion(cfg(), rival_output, 1400, {'level': 0}, promoted=False))

    def test_policy_requires_single_rank_concurrent_branches(self):
        from cadre.framework import multilevel_feedback
        base = {'enabled': True, 'policy_id': multilevel_feedback.POLICY_ID, 'levels': [3, 4],
                'selection': 'first_promotion_then_fixed_progress_v1', 'max_trial_updates': 1000,
                'early_stop': EARLY_STOP, 'execution': 'parallel_matched_checkpoint_v1',
                'parallel': {'device_groups': [['0'], ['0'], ['1'], ['2']], 'poll_seconds': 1, 'shutdown_grace_seconds': 30}}
        value = {'feedback': {'trial_updates': 1000}, 'expected_world_size': 2, 'agent_runtime': {'multilevel': base}}
        with self.assertRaisesRegex(ValueError, 'single-rank'):
            multilevel_feedback.options(value)
        value['expected_world_size'] = 1
        value['agent_runtime']['multilevel']['early_stop'] = 'sometimes'
        with self.assertRaisesRegex(ValueError, 'Unknown multilevel early stop'):
            multilevel_feedback.options(value)



class PromotionSupersedesRetentionTests(unittest.TestCase):
    def rows(self):
        row = lambda level, promoted, end, primary, retention: {'level': level, 'promoted': promoted, 'end_update': end,
            'primary_rate': primary, 'effect_delta': primary, 'retention_delta': retention}
        return [row(1, True, 1400, .98, -.99), row(2, False, 1500, 0., -1.), row(3, False, 1500, 0., -.79), row(4, False, 1500, 0., -.99)]

    def test_declared_courses_select_the_promoted_branch(self):
        kwargs = dict(min_effect=.1, regression_delta=.1, tie_tolerance=.05)
        self.assertEqual(branch_trials.select(self.rows(), **kwargs),
                         (None, 'no_candidate_met_frozen_progress_and_retention_criteria'))
        self.assertEqual(branch_trials.select(self.rows(), promotion_supersedes_retention=True, **kwargs),
                         (1, 'first_fixed_promotion_superseding_prior_targets'))

    def test_retention_still_breaks_ties_and_vetoes_unpromoted_branches(self):
        kwargs = dict(min_effect=.1, regression_delta=.1, tie_tolerance=.05, promotion_supersedes_retention=True)
        rows = self.rows()
        rows[2].update(promoted=True, end_update=1400, primary_rate=.97, retention_delta=0.)
        self.assertEqual(branch_trials.select(rows, **kwargs), (3, 'first_fixed_promotion'))
        rows = [dict(r, promoted=False, primary_rate=.5, effect_delta=.5) for r in self.rows()]
        self.assertEqual(branch_trials.select(rows, **kwargs)[0], None)

    def test_only_declared_curricula_opt_in(self):
        self.assertTrue(branch_trials.promotion_supersedes_retention({'curriculum': {'course_adapter': 'data_defined_courses_v1'}}))


if __name__ == '__main__':
    unittest.main()
