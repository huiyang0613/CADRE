"""Course-aware displays and non-blocking presentation failure boundaries."""
import copy
import io
import json
from contextlib import redirect_stderr
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'runtime/source'))
sys.path.insert(0, str(ROOT/'tools'))
from cadre.framework import feedback_summary as summary, agent_feedback as hf
import render_trace


class FeedbackPresentationTests(unittest.TestCase):
    def delta(self):
        before = {'outputs': {'score': {'ref': 'total'}}, 'definitions': {'total': {'const': .2}},
            'diagnostics': {'approach_credit': {'const': .1},
                'course_stable_grasp_approach_credit': {'ref': 'total'},
                'closing_credit': {'const': .4}}}
        after = copy.deepcopy(before)
        after['definitions']['total'] = {'const': .8}
        return {'task_id': 'task', 'stage_id': 'stage_01', 'old_program': before, 'new_program': after}

    def test_full_task_null_weights_show_scores_not_prefix_credits(self):
        context = {'current_course': {'course': 'full_task', 'training_objective': {
            'weights': None, 'credit_diagnostics': ['approach_credit', 'closing_credit'],
            'full_task_aggregation': 'sum of dependency-gated stage scores',
            'prefix_reward': 'gamma * Phi_next - Phi_previous'}}}
        rewards = summary.reward_comparisons([self.delta()], context, 4)
        self.assertEqual([r['name'] for r in rewards[0]['components']], ['score'])
        self.assertEqual(rewards[0]['changed_helpers'], [{'name': 'total', 'before': '0.2', 'after': '0.8'}])
        self.assertEqual(rewards[0]['level'], 4)
        output = render_trace.reward_comparison_view({'reward_comparisons': rewards,
            'learner_reward': {'course': 'full_task', 'objective': context['current_course']['training_objective'],
                'contract': {'gamma': .98, 'subgoal_bonus': 1}}})
        self.assertIn('sum of dependency-gated stage scores', output)
        self.assertNotIn('gamma * Phi_next', output)
        self.assertNotIn('Phi =', output)
        self.assertNotIn('Subgoal bonus:', output)

    def test_prefix_courses_preserve_weights_and_course_local_aliases(self):
        for course, weights in [('open_alignment', [1., 0.]),
                                ('stable_grasp', [.4, .6]), ('lift', [.2, .3])]:
            with self.subTest(course=course):
                objective = {'credit_diagnostics': ['approach_credit', 'closing_credit'], 'weights': weights}
                context = {'current_course': {'course': course, 'training_objective': objective}}
                rewards = summary.reward_comparisons([self.delta()], context)
                components = rewards[0]['components']
                self.assertEqual([c['weight'] for c in components], [w for w in weights if w])
                self.assertEqual(components[0]['before'], '0.2' if course == 'stable_grasp' else '0.1')
                self.assertEqual(components[0]['after'], '0.8' if course == 'stable_grasp' else '0.1')
                output = render_trace.reward_comparison_view({'reward_comparisons': rewards,
                    'learner_reward': {'course': course, 'objective': objective}})
                self.assertIn('Phi =', output)

    def test_absent_and_null_display_metadata_remain_readable(self):
        for context in [{}, {'current_course': None}, {'current_course': {'training_objective': None}},
                        {'current_course': {'training_objective': {'weights': None, 'credit_diagnostics': None}}}]:
            with self.subTest(context=context):
                rewards = summary.reward_comparisons([self.delta()], context)
                self.assertEqual(rewards[0]['components'][0]['name'], 'score')
                self.assertTrue(render_trace.reward_comparison_view({'reward_comparisons': rewards}))

    def test_export_failure_is_recorded_and_can_be_regenerated(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            hf.write(folder/'phase_timings.json', {'phases': [{'phase': 'diagnosis', 'status': 'completed'}]})
            with patch.object(summary, 'build', side_effect=TypeError('null display field')), redirect_stderr(io.StringIO()):
                result = hf.export_trace({}, folder)
            self.assertEqual(result['status'], 'failed')
            self.assertFalse(result['affects_admission'])
            self.assertEqual(len(list((folder/'trace_export_failures').glob('*.json'))), 1)
            self.assertEqual(json.loads((folder/'trace_export_status.json').read_text())['error_type'], 'TypeError')
            result = hf.export_trace({}, folder)
            self.assertEqual(result['status'], 'completed')
            self.assertTrue((folder/'agent_steps.json').is_file())
            self.assertEqual(len(list((folder/'trace_export_failures').glob('*.json'))), 1)

    def test_presentation_receipt_io_failure_and_interrupt_have_distinct_behavior(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(hf, '_export_trace', side_effect=TypeError('display bug')), \
                    patch.object(hf, 'write', side_effect=OSError('derived output unavailable')), redirect_stderr(io.StringIO()):
                result = hf.export_trace({}, tmp)
            self.assertEqual(result['status'], 'failed')
            self.assertIn('derived output unavailable', result['receipt_error'])
            with patch.object(hf, '_export_trace', side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
                hf.export_trace({}, tmp)


if __name__ == '__main__':
    unittest.main()
