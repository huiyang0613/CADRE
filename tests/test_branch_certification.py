"""A branch promotion is certified by its fixed evaluations: the course target or native task success."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'runtime/source'))
from cadre.framework import branch_trials as branches

CONTEXT = {'course': 'reach', 'course_index': 0, 'course_started_update': 100, 'reference_descriptor_hash': 'r',
           'evaluation_protocol_hash': 'p', 'reset': 0}


def course(target, native):
    task = {'task_id': 't', 'episode_count': 50,
            'success_rates': {'reach': target, 'native_success': native},
            'success_counts': {'reach': round(target*50), 'native_success': round(native*50)}}
    return {**CONTEXT, 'target': 'reach', 'tasks': [task], 'original_tasks': [dict(task)]}


def branch(root, rates):
    (root/'config.json').write_text(json.dumps({'curriculum': {'consecutive_evaluations': 1, 'promotion_rate': .8},
                                                '_agent_branch': {'max_trial_updates': 1000}}))
    (root/'branch_complete.json').write_text(json.dumps({'start_update': 100, 'update': 100 + 100*len(rates),
                                                         'promoted': True, 'checkpoint': 'c.pt'}))
    for k, (target, native) in enumerate(rates):
        folder = root/'evaluations'/f'update_{200+100*k:06d}'
        folder.mkdir(parents=True)
        (folder/'report.json').write_text(json.dumps({'update': 200+100*k, 'descriptor_hash': 'h',
                                                      'curriculum': course(target, native)}))


class BranchCertificationTests(unittest.TestCase):
    def summarize(self, rates):
        with tempfile.TemporaryDirectory() as folder, \
             patch('cadre.framework.retention_policy.selection_view', side_effect=lambda value: value), \
             patch('cadre.framework.retention_policy.compatible'), \
             patch('cadre.framework.retention_policy.summarize_retention', return_value={}):
            root = Path(folder)
            branch(root, rates)
            return branches.summarize_branch(root, {'level': 3, 'descriptor_hash': 'h', 'actual_intervention_level': 3},
                                             course(.2, .1), 10)

    def test_course_target_or_native_success_certifies_a_promotion(self):
        self.assertTrue(self.summarize([(.3, .1), (.9, .1)])['promoted'])
        self.assertTrue(self.summarize([(.3, .1), (.4, .86)])['promoted'])

    def test_a_promotion_label_without_either_rate_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'fixed-reference evidence'):
            self.summarize([(.3, .1), (.5, .6)])

    def test_a_rejected_candidate_is_reported_at_its_last_evaluation_and_cannot_be_selected(self):
        with tempfile.TemporaryDirectory() as folder, \
             patch('cadre.framework.retention_policy.selection_view', side_effect=lambda value: value), \
             patch('cadre.framework.retention_policy.compatible'), \
             patch('cadre.framework.retention_policy.summarize_retention', return_value={'retention_delta': 0.}):
            root = Path(folder)
            branch(root, [(.5, .4)])
            (root/'branch_complete.json').unlink()
            (root/'branch_rejected.json').write_text(json.dumps({'start_update': 100, 'update': 200,
                'promoted': False, 'recovery_required': True, 'recovery_reason': 'nonfinite_simulator_state',
                'checkpoint': 'c.pt'}))
            row = branches.summarize_branch(root, {'level': 4, 'descriptor_hash': 'h', 'actual_intervention_level': 3},
                                            course(.2, .1), 10)
            self.assertEqual((row['end_update'], row['ppo_updates'], row['selection_eligible']), (200, 100, False))
            self.assertEqual(row['recovery_reason'], 'nonfinite_simulator_state')
            self.assertTrue(row['completion_ref']['path'].endswith('branch_rejected.json'))
            winner = dict(row, level=3, selection_eligible=True, recovery_required=False)
            self.assertEqual(branches.select([row], min_effect=.05, regression_delta=.05, tie_tolerance=.05)[0], None)
            self.assertEqual(branches.select([row, winner], min_effect=.05, regression_delta=.05, tie_tolerance=.05)[0], 3)


if __name__ == '__main__':
    unittest.main()
