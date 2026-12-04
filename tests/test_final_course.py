"""Final course: judged by its own best (early stop, diagnosis below the floor, reset plateau) and absorbing success."""
from pathlib import Path
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'runtime/source'))
sys.path.insert(0, str(ROOT/'tests'))
from cadre.framework import curriculum_spec as spec
from cadre.framework.curriculum import Coordinator
from test_curriculum_scheduler import TARGETS, configuration, evaluation
from test_course_transitions import SessionFixture

POLICY = {'policy_id': spec.FINAL_COURSE, 'good_floor': .5, 'decline_delta': .15, 'decline_evaluations': 2,
          'patience_evaluations': 5, 'min_improvement': .1, 'reset_plateau_evaluations': 3}


def report(c, update, original, current=None):
    value = evaluation(c, update)
    task = value['curriculum']['tasks'][0]
    task['success_counts']['native_success'] = round((original if current is None else current) * 10)
    task['success_rates']['native_success'] = task['success_counts']['native_success'] / 10
    value['curriculum']['original_tasks'] = [{'success_rates': {'native_success': original}}]
    return value


def at_full_task(reset=False):
    cfg = configuration(reset=reset)
    cfg['curriculum']['final_course'] = dict(POLICY)
    c = Coordinator(cfg)
    update = 0
    while c.state['course_index'] < len(c.courses) - 1:
        update += 100
        c.review(evaluation(c, update, True), update)
    return c, update


class FinalCourseTests(unittest.TestCase):
    def test_confirmed_decline_from_a_good_best_stops_with_the_best_checkpoint(self):
        c, update = at_full_task()
        actions = []
        for value in (.6, .7, .5, .5):
            update += 100
            actions.append(c.review(report(c, update, value), update)['action'])
        self.assertEqual(actions[-1], 'early_stop')
        stop = c.state['early_stop']
        self.assertEqual((stop['reason'], stop['best'], stop['best_update']), ('decline', .7, update - 200))
        self.assertEqual(stop['best_checkpoint'], f'checkpoints/update_{update - 200:06d}.pt')
        self.assertEqual(c.review(report(c, update + 100, .9), update + 100)['action'], 'early_stop')

    def test_patience_stops_a_good_plateau_and_diagnoses_a_weak_one(self):
        c, update = at_full_task()
        for value in (.6, .62, .58, .6, .61, .6):
            update += 100
            decision = c.review(report(c, update, value), update)
        self.assertEqual((decision['action'], c.state['early_stop']['reason']), ('early_stop', 'patience'))
        weak, update = at_full_task()
        for value in (.2, .25, .2, .22, .2, .21):
            update += 100
            decision = weak.review(report(weak, update, value), update)
        self.assertNotIn('early_stop', weak.state)
        self.assertEqual(decision['action'], 'diagnose')

    def test_progress_resets_the_stall_count_and_mastery_keeps_tracking(self):
        c, update = at_full_task()
        for value in (.1, .1, .1, .3):
            update += 100
            c.review(report(c, update, value), update)
        self.assertEqual(c.state['no_promotion_count'], 0)
        for value in (.9, .9):
            update += 100
            c.review(report(c, update, value), update)
        self.assertTrue(c.state['mastered'])
        for value in (.7, .7):
            update += 100
            decision = c.review(report(c, update, value), update)
        self.assertEqual(decision['action'], 'early_stop')

    def test_a_plateau_at_the_current_distance_raises_the_reset_level(self):
        c, update = at_full_task(reset=True)
        level = c.state['reset_level']
        actions = []
        for current in (.4, .42, .41, .4):
            update += 100
            actions.append(c.review(report(c, update, .3, current=current), update)['action'])
        self.assertEqual(actions[-1], 'increase_distance')
        self.assertEqual(c.state['reset_level'], level + 1)

    def test_a_comparison_branch_keeps_its_reset_level_on_a_plateau(self):
        c, update = at_full_task(reset=True)
        c.cfg['_agent_branch'] = {'level': 1}
        level = c.state['reset_level']
        for current in (.4, .42, .41, .4):
            update += 100
            self.assertNotEqual(c.review(report(c, update, .3, current=current), update)['action'], 'increase_distance')
        self.assertEqual(c.state['reset_level'], level)

    def test_policy_is_validated_and_excluded_from_the_identity(self):
        cfg = configuration()
        before = Coordinator(cfg).identity
        cfg['curriculum']['final_course'] = dict(POLICY)
        spec.validate_training_transitions(cfg)
        self.assertEqual(Coordinator(cfg).identity, before)
        for bad in ({'good_floor': 1.2}, {'patience_evaluations': 0}, {'policy_id': 'other'}):
            cfg['curriculum']['final_course'] = {**POLICY, **bad}
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                spec.validate_training_transitions(cfg)


class AbsorbingSuccessTests(SessionFixture, unittest.TestCase):
    def test_full_task_success_keeps_its_reward_as_an_absorbing_state(self):
        rewards = {}
        for mode in (None, spec.TERMINAL_VALUE):
            session = self.session(course=2)
            session.cfg['curriculum']['full_task_terminal_value'] = mode
            session.absorbing_success = bool(mode)
            session.reset(self.state([.95, .95]))
            rewards[mode] = session.step(self.state([.95, .95]), succeeded=torch.tensor([True, False]))['reward']
        gamma = session.cfg['rsl_rl']['algorithm']['gamma']
        plain, absorbed = rewards[None], rewards[spec.TERMINAL_VALUE]
        torch.testing.assert_close(absorbed[0], plain[0] / (1 - gamma))
        torch.testing.assert_close(absorbed[1], plain[1])

    def test_prefix_courses_and_evaluation_are_unchanged(self):
        for mode, course in (('training', 1), ('evaluation', 2)):
            session = self.session(mode=mode, course=course)
            session.absorbing_success = True
            session.reset(self.state([.6, .6]))
            reference = self.session(mode=mode, course=course)
            reference.reset(self.state([.6, .6]))
            a = session.step(self.state([.6, .6]), succeeded=torch.tensor([True, True]))['reward']
            b = reference.step(self.state([.6, .6]), succeeded=torch.tensor([True, True]))['reward']
            torch.testing.assert_close(a, b)


if __name__ == '__main__':
    unittest.main()
