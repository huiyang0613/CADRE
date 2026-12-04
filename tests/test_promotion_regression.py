"""A collapsed earlier skill right after promotion triggers rollback and diagnosis at once."""
import copy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'runtime/source'))
from cadre.framework import course_origin as origin
from cadre.framework.curriculum import Coordinator, RewardSession
from test_curriculum_scheduler import TARGETS, configuration, evaluation, completion

RULE = {'policy_id': origin.REGRESSION, 'window_evaluations': 2, 'retained_fraction': .5}


def configured(rule=RULE):
    cfg = configuration()
    cfg.update(output='/tmp/synthetic', updates=10000)
    cfg['curriculum']['min_effect_delta'] = .1  # validated configs always declare it
    recovery = {'policy_id': origin.POLICY, 'stall_evaluations': 5, 'max_retries_per_context': 3}
    if rule:
        recovery['promotion_regression'] = copy.deepcopy(rule)
    cfg['agent_runtime'] = {'course_entry_recovery': recovery}
    return cfg


def rated(coordinator, update, rates):
    report = evaluation(coordinator, update)
    task = report['curriculum']['tasks'][0]
    for name in TARGETS:
        task['success_counts'][name] = round(rates.get(name, 0.) * 10)
        task['success_rates'][name] = task['success_counts'][name] / 10
    return report


def promoted():
    c = Coordinator(configured())
    for update in (100, 200):
        c.review(evaluation(c, update, True), update)
    assert c.state['course_index'] == 1
    return c


class PromotionRegressionTests(unittest.TestCase):
    def test_collapse_after_promotion_requires_recovery_and_immediate_diagnosis(self):
        c = promoted()
        decision = c.review(rated(c, 300, {'reach': .3}), 300)
        self.assertEqual(decision['action'], 'diagnose')
        self.assertTrue(c.state['recovery_required'])
        self.assertEqual(c.state['recovery_reason'], 'post_promotion_regression')
        self.assertEqual(c.state['no_promotion_count'], 1)
        drop = c.state['promotion_regression']
        self.assertEqual((drop['previous_target'], drop['promotion_update'], drop['promotion_rate'], drop['rate']),
                         ('reach', 200, 1., .3))
        self.assertEqual(c.state['diagnosis_request']['trigger'], drop)
        self.assertEqual(c.begin_diagnosis(300)['reason'], 'post_promotion_regression')
        self.assertEqual(decision['promotion_progress']['recovery_reason'], 'post_promotion_regression')

    def test_a_collapse_the_current_course_does_not_pay_for_is_a_change_of_strategy(self):
        actions = {}
        for current_rate in (.4, .05):
            c = Coordinator(configured())
            first, current = c.targets[0], c.targets[1]
            for update in (100, 200):
                c.review(rated(c, update, {first: 1.}), update)
            self.assertEqual(c.state['course_index'], 1)
            actions[current_rate] = c.review(rated(c, 300, {first: .3, current: current_rate}), 300)['action']
            self.assertEqual(c.state['recovery_required'], current_rate < c.options['min_effect_delta'])
        self.assertEqual(actions, {.4: 'continue', .05: 'diagnose'})

    def test_retained_skill_or_late_drop_waits_for_the_stall_rule(self):
        c = promoted()
        c.review(rated(c, 300, {'reach': .5}), 300)
        self.assertFalse(c.state['recovery_required'] or c.diagnosis_due())
        c.review(rated(c, 400, {'reach': .6}), 400)
        # Third evaluation since entry is outside the two-evaluation window.
        c.review(rated(c, 500, {'reach': 0.}), 500)
        self.assertFalse(c.state['recovery_required'] or c.diagnosis_due())
        for update in (600, 700):
            c.review(rated(c, update, {}), update)
        self.assertTrue(c.diagnosis_due())
        self.assertEqual(c.state['recovery_reason'], 'stall')
        self.assertNotIn('trigger', c.state['diagnosis_request'])

    def test_first_course_and_disabled_rule_never_trigger(self):
        c = Coordinator(configured())
        c.review(rated(c, 100, {}), 100)
        self.assertFalse(c.state['recovery_required'])
        c = Coordinator(configured(rule=None))
        for update in (100, 200):
            c.review(evaluation(c, update, True), update)
        c.review(rated(c, 300, {}), 300)
        self.assertFalse(c.state['recovery_required'] or c.diagnosis_due())

    def test_trigger_is_kept_until_the_next_promotion(self):
        c = promoted()
        c.review(rated(c, 300, {}), 300)
        c.complete_diagnosis(completion(c), 300)
        c.review(rated(c, 400, {}), 400)
        self.assertEqual(c.state['promotion_regression']['update'], 300)
        for update in (500, 600):
            c.review(rated(c, update, {'couple': 1.}), update)
        self.assertEqual(c.state['course_index'], 2)
        self.assertFalse(c.state['recovery_required'])
        self.assertNotIn('promotion_regression', c.state)

    def test_invalid_rules_are_rejected(self):
        for rule in ({**RULE, 'retained_fraction': 1.}, {**RULE, 'window_evaluations': 0},
                     {**RULE, 'policy_id': 'other'}, {**RULE, 'extra': 1}):
            with self.subTest(rule=rule), self.assertRaisesRegex(ValueError, 'regression'):
                origin.options(configured(rule))


class PriorTargetPotentialTests(unittest.TestCase):
    def session(self, weight, index):
        courses = [{'id': 'reach', 'potential': [{'source': 'diagnostic', 'stage': 's', 'name': 'reach', 'weight': 1.}]},
                   {'id': 'raise', 'potential': [{'source': 'diagnostic', 'stage': 's', 'name': 'raise', 'weight': 1.}]},
                   {'id': 'full_task'}]
        base = SimpleNamespace(dtype=torch.float32, program_results=[(None, {
            'reach': torch.tensor([.2, 1.]), 'raise': torch.tensor([0., .5])})])
        return SimpleNamespace(data_defined=True, options={'courses': courses}, course_index=index,
            prior_weight=weight, base=base, stage_index={'s': 0}, steps=torch.zeros(2),
            extra_values={'reach': {'score': torch.tensor([.4, 1.])}})

    def test_later_course_keeps_the_previous_target_share(self):
        phi = RewardSession.course_potential(self.session(.3, 1), 1)
        torch.testing.assert_close(phi, torch.tensor([.7*0. + .3*.4, .7*.5 + .3*1.]))
        torch.testing.assert_close(RewardSession.course_potential(self.session(0., 1), 1), torch.tensor([0., .5]))
        torch.testing.assert_close(RewardSession.course_potential(self.session(.3, 0), 0), torch.tensor([.2, 1.]))

    def test_weight_does_not_change_the_evaluation_identity(self):
        cfg = configured()
        plain = Coordinator(cfg)
        cfg['curriculum']['prior_target_weight'] = .3
        shaped = Coordinator(cfg)
        self.assertEqual(plain.identity, shaped.identity)
        self.assertEqual(plain.state['evaluation_protocol_hash'], shaped.state['evaluation_protocol_hash'])


if __name__ == '__main__':
    unittest.main()
