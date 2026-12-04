"""Reaching task success in an earlier course ends the curriculum: the next course is full_task.

Task success at the promotion rate does so at once; a stalled course does so when native task
success held a floor over its last evaluations.
"""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'runtime/source'))
from cadre.framework import curriculum_spec as spec
from cadre.framework.curriculum import Coordinator, RewardSession
from test_curriculum_scheduler import COURSES
from test_promotion_regression import configured, rated


STALL = {'policy_id': spec.STALL_TASK_SUCCESS, 'min_native_success': .2, 'evaluations': 2}


def with_stall_rule(rule=STALL):
    cfg = configured()
    cfg['curriculum']['stall_task_success'] = dict(rule)
    return cfg


def run(c, rates, start=100):
    decisions = []
    for k, value in enumerate(rates):
        update = start + 100*k
        decisions.append(c.review(rated(c, update, value), update))
    return decisions


def promote_twice(c, rates, start=100):
    c.review(rated(c, start, rates), start)
    return c.review(rated(c, start+100, rates), start+100)


class TaskSuccessPromotionTests(unittest.TestCase):
    def test_native_success_in_an_early_course_promotes_straight_to_full_task(self):
        c = Coordinator(configured())
        decision = promote_twice(c, {'native_success': .9})
        self.assertEqual((decision['action'], decision['next_course']), ('promote', 'full_task'))
        self.assertEqual(c.state['course_index'], len(COURSES)-1)
        self.assertEqual(c.state['rehearsal_index'], 0)
        event = [e for e in c.state['scheduler_events'] if e['reason'] == 'task_success_promotion'][0]
        self.assertEqual((event['from_course'], event['skipped']), ('reach', ['couple', 'raise']))

    def test_the_course_target_alone_still_promotes_one_course(self):
        c = Coordinator(configured())
        decision = promote_twice(c, {'reach': .9})
        self.assertEqual((decision['action'], decision['next_course']), ('promote', 'couple'))
        self.assertNotIn('rehearsal_index', c.state)

    def test_task_success_in_the_last_prefix_course_skips_nothing(self):
        c = Coordinator(configured())
        c.state['course_index'] = 2
        decision = promote_twice(c, {'raise': .9, 'native_success': .9})
        self.assertEqual(decision['next_course'], 'full_task')
        self.assertNotIn('rehearsal_index', c.state)
        self.assertFalse([e for e in c.state['scheduler_events'] if e['reason'] == 'task_success_promotion'])

    def test_native_success_below_the_bar_does_not_promote(self):
        c = Coordinator(configured())
        decision = promote_twice(c, {'native_success': .7})
        self.assertEqual(decision['action'], 'continue')
        self.assertEqual(c.state['course_index'], 0)

    def test_the_session_rehearses_the_course_that_reached_task_success(self):
        session = SimpleNamespace(course_index=3, rehearsal_index=None)
        self.assertEqual(RewardSession.previous_index(session), 2)
        session.rehearsal_index = 0
        self.assertEqual(RewardSession.previous_index(session), 0)

    def test_sync_gives_a_session_the_course_and_its_rehearsal(self):
        c = Coordinator(configured())
        session = SimpleNamespace(course_index=None, rehearsal_index=None)
        promote_twice(c, {'native_success': .9})
        c.sync(session)
        self.assertEqual((session.course_index, session.rehearsal_index), (3, 0))



class StallTaskSuccessTests(unittest.TestCase):
    FLAT = [{'reach': .3}]*3

    def test_a_stall_with_task_success_on_its_last_two_evaluations_enters_full_task(self):
        c = Coordinator(with_stall_rule())
        decisions = run(c, self.FLAT + [{'reach': .3, 'native_success': .2}, {'reach': .3, 'native_success': .3}])
        self.assertEqual([d['action'] for d in decisions[:-1]], ['continue']*4)
        self.assertEqual((decisions[-1]['action'], decisions[-1]['next_course']), ('promote', 'full_task'))
        self.assertEqual((c.state['course_index'], c.state['rehearsal_index']), (len(COURSES)-1, 0))
        self.assertFalse(c.state['recovery_required'] or c.diagnosis_due())
        event = [e for e in c.state['scheduler_events'] if e['reason'] == 'task_success_promotion'][0]
        self.assertEqual((event['trigger'], event['skipped'], event['native_success']), ('stall', ['couple', 'raise'], .3))

    def test_one_evaluation_below_the_floor_leaves_the_stall_response(self):
        c = Coordinator(with_stall_rule())
        decisions = run(c, self.FLAT + [{'reach': .3, 'native_success': .1}, {'reach': .3, 'native_success': .5}])
        self.assertEqual(decisions[-1]['action'], 'diagnose')
        self.assertEqual((c.state['course_index'], c.state['recovery_reason']), (0, 'stall'))

    def test_task_success_before_the_stall_does_not_promote(self):
        c = Coordinator(with_stall_rule())
        decisions = run(c, [{'reach': .3, 'native_success': .5}]*4)
        self.assertEqual([d['action'] for d in decisions], ['continue']*4)
        self.assertEqual(c.state['course_index'], 0)

    def test_without_the_rule_a_stall_is_diagnosed(self):
        c = Coordinator(configured())
        decisions = run(c, [{'reach': .3, 'native_success': .5}]*5)
        self.assertEqual(decisions[-1]['action'], 'diagnose')

    def test_a_stall_in_the_last_prefix_course_enters_full_task_and_rehearses_it(self):
        c = Coordinator(with_stall_rule())
        c.state['course_index'] = 2
        decision = run(c, [{'raise': .3, 'native_success': .4}]*5)[-1]
        self.assertEqual(decision['next_course'], 'full_task')
        self.assertNotIn('rehearsal_index', c.state)
        event = [e for e in c.state['scheduler_events'] if e['reason'] == 'task_success_promotion'][0]
        self.assertEqual((event['trigger'], event['skipped']), ('stall', []))

    def test_branches_keep_their_own_stop_rules(self):
        cfg = with_stall_rule()
        cfg['_agent_branch'] = {'max_trial_updates': 1000}
        c = Coordinator(cfg)
        self.assertEqual(run(c, [{'reach': .3, 'native_success': .5}]*5)[-1]['action'], 'diagnose')

    def test_the_rule_is_validated(self):
        for change in ({'policy_id': 'other'}, {'min_native_success': 0}, {'min_native_success': .8},
                       {'evaluations': 0}, {'evaluations': 6}, {'extra': 1}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                spec.validate_training_transitions(with_stall_rule({**STALL, **change}))
        spec.validate_training_transitions(with_stall_rule())


if __name__ == '__main__':
    unittest.main()
