"""Reseed branches before rewards: policy, trigger, seeds and the earliest certified promotion."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'runtime/source'))
sys.path.insert(0, str(ROOT/'tests'))
from cadre.framework import reseed_branches, stall_reseed
from cadre.framework.curriculum import Coordinator
from test_curriculum_scheduler import evaluation
from test_multilevel_trials import policy
from test_promotion_regression import configured

POLICY = {'policy_id': stall_reseed.BRANCHES, 'seed_stride': 1000, 'branches': 2}


def with_policy(value=POLICY):
    cfg = configured()
    cfg['feedback']['trial_updates'] = 1000
    cfg['expected_world_size'] = 1
    cfg['agent_runtime']['multilevel'] = policy()
    cfg['agent_runtime']['stall_response'] = copy.deepcopy(value)
    return cfg


def report(update, rate, target='open_alignment'):
    return {'update': update, 'curriculum': {'target': target, 'tasks': [{'success_rates': {target: rate}}]}}


def branch(folder, start, rates, promoted):
    for i, rate in enumerate(rates):
        update = start + 100*(i+1)
        (folder/'evaluations'/f'update_{update:06d}').mkdir(parents=True)
        (folder/'evaluations'/f'update_{update:06d}'/'report.json').write_text(json.dumps(report(update, rate)))
    (folder/'branch_complete.json').write_text(json.dumps({'start_update': start, 'update': start + 100*len(rates),
        'promoted': promoted, 'checkpoint': {'path': str(folder/'latest.pt'), 'sha256': 'x'}}))


class ReseedBranchTests(unittest.TestCase):
    def test_policy_is_validated_against_the_comparison_slots(self):
        self.assertEqual(stall_reseed.branch_policy(with_policy())['branches'], 2)
        for wrong in ({**POLICY, 'branches': 3}, {**POLICY, 'branches': 1}, {'policy_id': stall_reseed.BRANCHES, 'seed_stride': 1000}):
            with self.subTest(wrong), self.assertRaises(ValueError):
                stall_reseed.options(with_policy(wrong))

    def test_a_stall_triggers_reseed_first_but_a_review_does_not(self):
        c = Coordinator(with_policy())
        for update in range(100, 600, 100):
            c.review(evaluation(c, update, False), update)
        self.assertTrue(c.diagnosis_due())
        self.assertTrue(stall_reseed.reseed_first(c))
        c.state['diagnosis_request'] = {**c.state['diagnosis_request'], 'trigger': {'policy_id': 'post_promotion_regression_v1'}}
        self.assertFalse(stall_reseed.reseed_first(c))

    def test_seeds_continue_after_earlier_reseed_comparisons(self):
        with tempfile.TemporaryDirectory() as folder:
            cfg = with_policy()
            self.assertEqual(stall_reseed.branch_seeds(cfg, folder, 1300), [cfg['seed'] + 1000*k for k in (1, 2)])
            (Path(folder)/'comparisons'/'update_000800_reseed_v1').mkdir(parents=True)
            self.assertEqual(stall_reseed.branch_seeds(cfg, folder, 1300), [cfg['seed'] + 1000*k for k in (3, 4)])
            self.assertEqual(stall_reseed.branch_seeds(cfg, folder, 800), [cfg['seed'] + 1000*k for k in (1, 2)])

    def test_rows_certify_promotion_and_the_earliest_wins(self):
        cfg = with_policy()
        cfg['curriculum']['promotion_rate'] = .8
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            branch(root/'L1', 800, [0, 0, 0, 0, 0], False)
            branch(root/'L3', 800, [0, .7, .9, .95], True)
            branch(root/'L4', 800, [0, 0, .85, .9], True)
            rows = [reseed_branches.summarize(cfg, root/f'L{slot}', slot, seed) for slot, seed in ((1, 1042), (3, 2042), (4, 3042))]
            self.assertEqual([r['promoted'] for r in rows], [False, True, True])
            winners = sorted((r for r in rows if r['promoted']), key=lambda r: (r['end_update'], -r['primary_rate'], r['level']))
            self.assertEqual((winners[0]['level'], winners[0]['seed'], winners[0]['end_update']), (3, 2042, 1200))
            branch(root/'bad', 800, [0, .5], True)
            with self.assertRaisesRegex(ValueError, 'no fixed-reference evidence'):
                reseed_branches.summarize(cfg, root/'bad', 1, 1)

    def test_slots_follow_the_configured_levels(self):
        self.assertEqual(reseed_branches.slots(with_policy(), 2), [3, 4])


if __name__ == '__main__':
    unittest.main()
