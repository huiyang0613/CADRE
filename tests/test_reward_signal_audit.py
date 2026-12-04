"""Curve attribution, version isolation, and actual-wrapper audit regressions."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'runtime/source'))
from cadre.framework.reward_signal_audit import read_training_evidence, training_summary, transition_summary


class SignalAuditTests(unittest.TestCase):
    def config(self):
        return {'rollout_steps': 24, 'curriculum': {'courses': [{'id': 'lift', 'horizon': 240}]}}

    def rows(self, n=60):
        return [{'update': u, 'descriptor_hash': 'r0',
            'curriculum': {'course': 'lift', 'reset': {'id': 'near'}},
            'tasks': [{'task_id': 'task', 'mean_step_reward': (u % 10) / 10.,
                       'completed_episodes': 100 if u % 10 == 0 else 0}],
            'ppo': {'entropy': 5.}} for u in range(1, n + 1)]

    def test_reset_period_and_missing_learner_fields(self):
        result = training_summary(self.rows(), self.config())['segments'][0]
        self.assertEqual(result['expected_horizon_period_updates'], 10)
        self.assertAlmostEqual(result['tasks'][0]['horizon_period_correlation'], 1.)
        self.assertEqual(result['tasks'][0]['largest_completion_phase_fraction'], 1.)
        self.assertIsNone(result['ppo']['kl']['mean'])

    def test_versions_reset_context_and_gaps_are_not_pooled(self):
        rows = self.rows()
        for row in rows[20:]: row['descriptor_hash'] = 'r1'
        for row in rows[40:]: row['curriculum']['reset']['id'] = 'far'
        rows = [r for r in rows if r['update'] != 10]
        result = training_summary(rows, self.config())['segments']
        self.assertEqual([r['updates'] for r in result], [9, 10, 20, 20])

    def test_constant_potential_discount_is_not_positive_hold_reward(self):
        rows = [{'reward': -.015, 'potential': .75, 'terminal': False} for _ in range(5)]
        result = transition_summary(rows, .98, .75)
        self.assertAlmostEqual(result['reward_sum'], -.075)
        self.assertEqual(result['potential']['total_variation'], 0.)
        self.assertAlmostEqual(result['potential']['unchanged_potential_expected_discount_term']['mean'], -.015)

    def test_terminal_bonus_not_classified_as_flat_potential_decay(self):
        rows = [{'reward': .25, 'potential': .75, 'terminal': True}]
        result = transition_summary(rows, .98, .75)
        self.assertEqual(result['potential']['unchanged_potential_reward']['count'], 0)

    def test_cutoff_partial_line_and_bounded_window(self):
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / 'rank_00/updates.jsonl'; log.parent.mkdir()
            lines = [json.dumps(x) + '\n' for x in self.rows()]
            log.write_text(''.join(lines) + '{"update":61')
            result = read_training_evidence(folder, self.config(), 30, max_rows=10)
            self.assertEqual(result['line_numbers'], list(range(21, 31)))
            self.assertEqual(result['segments'][0]['last_update'], 30)
            log.write_text(''.join(lines) + json.dumps(self.rows(61)[-1]) + '\n')
            again = read_training_evidence(folder, self.config(), 30, max_rows=10)
            self.assertEqual(result['selected_complete_lines_sha256'], again['selected_complete_lines_sha256'])

    def test_actual_candidate_audit_retains_parent_comparison(self):
        from test_agent_feedback import config, fixture, load
        from cadre.framework.agent_feedback import execution_check
        parent = load('initial_descriptors.json'); task = next(iter(parent))
        candidate = copy.deepcopy(parent)
        candidate[task]['stages'][0]['constraint']['program']['definitions']['approach_credit'] = {'const': .4}
        result = execution_check(config(), parent, candidate, load('reward_config.json'), fixture(parent))
        audit = result['episodes'][0]['signal_audit']
        self.assertEqual(set(audit), {'parent', 'candidate'})
        self.assertAlmostEqual(audit['candidate']['reward']['mean'], -.008, places=6)
        self.assertEqual(audit['candidate']['potential']['maximum_step_change'], 0.)
        self.assertEqual(result['status'], 'passed')  # A negative reward is not a defect.

    def test_small_peaks_can_still_increase_signal_turnover(self):
        before = transition_summary([{'reward': -.5, 'potential': 0., 'terminal': False}], .98, .5)
        after = transition_summary([{'reward': .1 if i % 2 == 0 else -.1,
            'potential': .1 if i % 2 == 0 else 0., 'terminal': False} for i in range(20)], .98, 0.)
        self.assertLess(after['potential']['maximum_step_change'], before['potential']['maximum_step_change'])
        self.assertGreater(after['potential']['total_variation'], before['potential']['total_variation'])
        self.assertEqual(after['reward_sign_changes'], 19)

    def test_frozen_diagnosis_context_delivers_local_log_evidence(self):
        from test_agent_feedback import AdmissionTests
        from cadre.framework.agent_feedback import prepare_context, prompt_context
        fixture = AdmissionTests(); fixture.setUp()
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            cfg, destination, history, report = fixture.make_round(root)
            log = root / 'rank_00/updates.jsonl'; log.parent.mkdir()
            log.write_text(''.join(json.dumps(x) + '\n' for x in self.rows()))
            # A separate request directory represents a later immutable diagnosis.
            output = root / 'feedback/update_000101'
            context = prepare_context(cfg, output, fixture.parent, {'update': 60})
            self.assertEqual(context['training_signal_audit']['status'], 'measured')
            self.assertEqual(context['training_signal_audit']['segments'][0]['last_update'], 60)
            self.assertEqual(json.loads((output / 'training_signal_audit.json').read_text()),
                             context['training_signal_audit'])
            self.assertNotIn('reward_guidance_policy', context)
            _, delivered = prompt_context(cfg, 'Synthetic diagnosis request.', {})
            self.assertEqual(delivered['agent_context']['training_signal_audit'],
                             context['training_signal_audit'])
            self.assertNotIn('reward_guidance_policy', delivered['agent_context'])


if __name__ == '__main__':
    unittest.main()
