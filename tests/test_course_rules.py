"""Course rules: a complete audit, no manner constraints, success relations that hold in success, transport, grasp."""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'runtime/source'))
sys.path.insert(0, str(ROOT/'tools'))
from generate_initialization import COURSE_RULES, REWARD_PROMPT, check_course_audit, task_relations

IDS = ['align', 'grasp', 'lift', 'carried', 'released_in_goal', 'let_go']
COURSES = [{'id': i} for i in IDS] + [{'id': 'full_task'}]
GOAL = {'instructed_goal': {'courses': {i: {'complete': i in ('released_in_goal', 'let_go')} for i in IDS}}}
IN_BASKET = {'subject': 'bottle', 'relation': 'in_region', 'destination': 'basket_region'}
CARRY = {'subject': 'bottle', 'destination': 'basket_region'}
TASK = task_relations({'final_constraints': [
    {'operator': 'in_region', 'subject': 'bottle', 'reference': 'basket', 'site': 'basket_region'}]})


def row(course, relations=(), tolerances='none', manner=(), transport=None, grasp=None, release=None, withdraw=None):
    return {'id': course, 'new_event': 'one event', 'success_relations': list(relations), 'tolerances': tolerances,
            'grasp': grasp and {'subject': grasp[0], 'step': grasp[1]}, 'transport': transport,
            'release': release and {'subject': release}, 'withdraw': withdraw and {'subject': withdraw},
            'manner_constraints': list(manner)}


def plan(**replace):
    rows = {'align': row('align', grasp=('bottle', 'align')), 'grasp': row('grasp', grasp=('bottle', 'couple')),
            'lift': row('lift', grasp=('bottle', 'lift')), 'carried': row('carried', transport=CARRY),
            'released_in_goal': row('released_in_goal', [IN_BASKET], 'as_success'),
            'let_go': row('let_go', [IN_BASKET], 'as_success', release='bottle')}
    rows.update(replace)
    return list(rows.values())


def check(audit, courses=COURSES, goal=GOAL, **options):
    return check_course_audit(audit, courses, goal, TASK, **options)


class CourseRuleTests(unittest.TestCase):
    def test_rules_are_in_the_initialization_prompt(self):
        self.assertIn(COURSE_RULES, REWARD_PROMPT)
        self.assertNotIn('{COURSE_RULES}', REWARD_PROMPT)
        self.assertIn('1..16 courses', REWARD_PROMPT)

    def test_a_success_relation_must_hold_in_the_success_state(self):
        self.assertEqual(check(plan()), [])
        held = plan(released_in_goal=row('released_in_goal', [IN_BASKET], 'as_success'),
                    carried=row('carried', transport=CARRY))
        self.assertEqual(check(held), [])
        stuck = plan(released_in_goal=row('released_in_goal', [IN_BASKET], 'as_success'))
        goal = {'instructed_goal': {'courses': {**GOAL['instructed_goal']['courses'], 'released_in_goal': {'complete': False}}}}
        self.assertTrue(any('released_in_goal' in f and 'C1' in f for f in check(stuck, goal=goal)))

    def test_tighter_tolerances_manner_and_incomplete_audits_are_rejected(self):
        self.assertTrue(any('C1' in f for f in check(plan(released_in_goal=row('released_in_goal', [IN_BASKET], 'tighter')))))
        self.assertTrue(any('C3' in f for f in check(plan(align=row('align', manner=['upright'], grasp=('bottle', 'align'))))))
        self.assertTrue(check([row('align')]))
        self.assertTrue(check([{**r, 'success_relations': ['inside']} for r in plan()]))

    def test_a_relocation_needs_an_earlier_transport_course(self):
        self.assertTrue(any('released_in_goal' in f and 'C4' in f for f in check(plan(carried=row('carried')))))
        other = plan(carried=row('carried', transport={'subject': 'bottle', 'destination': 'plate'}))
        self.assertTrue(any('use the same destination' in f for f in check(other)))
        both = plan(carried=row('carried', [IN_BASKET], 'as_success', transport=CARRY))
        self.assertTrue(any('does not yet require its subject' in f for f in check(both)))
        self.assertTrue(check(plan(carried=row('carried', transport={'subject': 'bottle'}))))

    def test_the_reference_body_and_its_site_name_the_same_destination(self):
        body = plan(carried=row('carried', transport={'subject': 'bottle', 'destination': 'basket'}))
        self.assertEqual(check(body), [])

    def test_full_task_relations_also_need_a_transport_course(self):
        courses = [{'id': i} for i in IDS[:3]] + [{'id': 'full_task'}]
        self.assertTrue(any(f.startswith('full_task') and 'C4' in f for f in check(plan()[:3], courses=courses)))

    def test_a_transported_subject_is_aligned_coupled_and_lifted_first(self):
        no_lift = plan(lift=row('lift'))
        self.assertTrue(any('C5' in f for f in check(no_lift)))
        swapped = plan(align=row('align', grasp=('bottle', 'couple')), grasp=row('grasp', grasp=('bottle', 'align')))
        self.assertTrue(any('C5' in f for f in check(swapped)))
        other = plan(lift=row('lift', grasp=('cup', 'lift')))
        self.assertTrue(any('C5' in f for f in check(other)))

    def test_another_subject_may_be_in_progress_while_an_earlier_one_keeps_its_relation(self):
        red, red_by_site = ({'subject': 'red', 'relation': 'on_support', 'destination': s} for s in ('blue', 'blue_top'))
        task = task_relations({'final_constraints': [
            {'operator': 'on_support', 'subject': 'red', 'reference': 'blue', 'site': 'blue_top'},
            {'operator': 'on_support', 'subject': 'green', 'reference': 'red', 'site': 'red_top'}]})
        audit = [row('ra', grasp=('red', 'align')), row('rc', grasp=('red', 'couple')), row('rl', grasp=('red', 'lift')),
                 row('rt', transport={'subject': 'red', 'destination': 'blue_top'}), row('rs', [red], 'as_success'),
                 row('rr', [red], 'as_success', release='red'), row('rw', [red], 'as_success', withdraw='red'),
                 row('gp', [red], 'as_success', grasp=('green', 'approach')),
                 row('ga', [red], 'as_success', grasp=('green', 'align')), row('gc', [red], 'as_success', grasp=('green', 'couple')),
                 row('gl', [red], 'as_success', grasp=('green', 'lift')),
                 row('gt', [red_by_site], 'as_success', transport={'subject': 'green', 'destination': 'red_top'})]
        courses = [{'id': r['id']} for r in audit] + [{'id': 'full_task'}]
        goal = {'instructed_goal': {'courses': {r['id']: {'complete': r['id'] in ('rs', 'rr', 'rw')} for r in audit}}}
        self.assertEqual(check_course_audit(audit, courses, goal, task), [])
        held = [*audit[:4], row('rs', [red], 'as_success', grasp=('red', 'lift')), *audit[5:]]
        unreleased = [r for r in audit if r['id'] != 'rr']
        for missing, rule in (('rw', 'C7'), ('gp', 'C8')):
            plan = [r for r in audit if r['id'] != missing]
            self.assertTrue(any(rule in f for f in check_course_audit(
                plan, [{'id': r['id']} for r in plan] + [{'id': 'full_task'}], goal, task)), rule)
        self.assertTrue(any('course rs' in f and 'C6' in f for f in check_course_audit(
            unreleased, [{'id': r['id']} for r in unreleased] + [{'id': 'full_task'}], goal, task)))
        self.assertTrue(any('course rs' in f and 'C1' in f for f in check_course_audit(held, courses, goal, task)))
        self.assertTrue(any('C4' in f for f in check_course_audit(audit[:5], courses[:5] + [courses[-1]], goal, task)))

    def test_a_revision_may_rely_on_fixed_earlier_transport_and_grasp_courses(self):
        revised = [row('released_in_goal', [IN_BASKET], 'as_success')]
        courses = [{'id': 'released_in_goal'}, {'id': 'full_task'}]
        self.assertTrue(any('C4' in f for f in check(revised, courses=courses)))
        self.assertEqual(check(revised, courses=courses, require_order=False), [])


    def test_a_pushed_tool_is_aligned_and_contacted_and_its_subject_needs_no_release(self):
        on_goal = {'subject': 'cube', 'relation': 'in_region', 'destination': 'goal_disk'}
        task = task_relations({'final_constraints': [
            {'operator': 'in_region', 'subject': 'cube', 'reference': 'goal', 'site': 'goal_disk'}]})
        push = {'subject': 'cube', 'destination': 'goal_disk', 'pushed_tool': 'peg'}
        audit = [row('peg_align', grasp=('peg', 'align')), row('peg_contact', grasp=('peg', 'contact')),
                 row('cube_push', transport=push)]
        courses = [{'id': r['id']} for r in audit] + [{'id': 'full_task'}]
        goal = {'instructed_goal': {'courses': {r['id']: {'complete': False} for r in audit}}}
        self.assertIn('C10 Pushed tool', COURSE_RULES)
        self.assertEqual(check_course_audit(audit, courses, goal, task), [])
        no_contact = [audit[0], row('peg_contact'), audit[2]]
        self.assertTrue(any('C10' in f for f in check_course_audit(no_contact, courses, goal, task)))
        held_chain = [audit[0], row('peg_contact', grasp=('peg', 'couple')), audit[2]]
        self.assertTrue(any('C10' in f for f in check_course_audit(held_chain, courses, goal, task)))
        placed = audit + [row('cube_on_goal', [on_goal], 'as_success')]
        goal['instructed_goal']['courses']['cube_on_goal'] = {'complete': True}
        self.assertEqual(check_course_audit(placed, [{'id': r['id']} for r in placed] + [{'id': 'full_task'}], goal, task), [])

    def test_a_revision_may_rely_on_fixed_earlier_transport_and_grasp_courses(self):
        revised = [row('released_in_goal', [IN_BASKET], 'as_success')]
        courses = [{'id': 'released_in_goal'}, {'id': 'full_task'}]
        self.assertTrue(any('C4' in f for f in check(revised, courses=courses)))
        self.assertEqual(check(revised, courses=courses, require_order=False), [])

    def test_a_held_tool_takes_the_grasp_chain_and_its_subject_needs_no_release(self):
        task = task_relations({'final_constraints': [
            {'operator': 'in_region', 'subject': 'cube', 'reference': 'goal', 'site': 'goal_disk'}]})
        push = {'subject': 'cube', 'destination': 'goal_disk', 'tool': 'stick'}
        audit = [row('stick_align', grasp=('stick', 'align')), row('stick_grasp', grasp=('stick', 'couple')),
                 row('stick_lift', grasp=('stick', 'lift')), row('cube_push', transport=push)]
        courses = [{'id': r['id']} for r in audit] + [{'id': 'full_task'}]
        goal = {'instructed_goal': {'courses': {r['id']: {'complete': False} for r in audit}}}
        self.assertIn('C9 Tool', COURSE_RULES)
        self.assertEqual(check_course_audit(audit, courses, goal, task), [])
        no_lift = [*audit[:2], row('stick_lift'), audit[3]]
        self.assertTrue(any('C5' in f and 'stick' in f for f in check_course_audit(no_lift, courses, goal, task)))

if __name__ == '__main__':
    unittest.main()
