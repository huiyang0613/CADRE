"""Exact prior-criterion delivery and retryable feedback failures."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'runtime/source'))
from cadre.framework import agent_feedback as hf, feedback_escalation as escalation
from cadre.framework.agent_memory import project_summary, MemoryBudgetExceeded
from cadre.framework.feedback_errors import (FeedbackUnavailableError, FeedbackCapacityError,
    FeedbackImplementationError, FeedbackIntegrityError, FeedbackPendingActionError,
    classify_failure, defer_feedback)
from cadre.framework.curriculum import Coordinator
import test_curriculum_scheduler as scheduler
import test_feedback_escalation as escalation_fixtures


class ResilienceTests(unittest.TestCase):
    def setUp(self):
        original = json.loads((ROOT/'tests/fixtures/memory_completed_1900.json').read_text())['v2_summary']
        self.entry = project_summary(original)
        self.context = {'identity': 'verified-delivery', 'entries': [self.entry]}
        self.descriptor = json.loads((ROOT/'tests/fixtures/salad_r0/initial_descriptors.json').read_text())[original['source_tasks'][0]]
        self.prior = []
        for case in self.entry['cases']:
            self.prior.append({**{k: copy.deepcopy(v) for k, v in case.items() if k not in ('evidence_refs', 'evidence_windows', 'revision')},
                'trial_id': self.entry['trial_id'], 'selected_at_update': self.entry['update'],
                'prior_criterion_available': True,
                'expected_outcome': {k: case['revision'][k] for k in ('case_id', 'phase_expectation', 'native_expectation', 'falsification')}})

    def test_duplicate_trial_case_acknowledges_exact_delivered_criterion(self):
        self.assertTrue(all(not hf.prior_criterion_is_delivered(p, self.context) for p in self.prior))
        repaired = hf.prior_feedback_issues(self.prior, self.context, self.descriptor)
        self.assertEqual(len(repaired), 4)
        for old, new in zip(self.prior, repaired):
            self.assertTrue(hf.prior_criterion_is_delivered(new, self.context))
            self.assertEqual(new['expected_outcome'], old['expected_outcome'])
            self.assertEqual(new['blocked_condition'], old['blocked_condition'])
        self.assertNotIn('memory_context_identity', self.prior[0])

    def test_case_id_alone_cannot_certify_unseen_or_changed_criterion(self):
        for mutate in (
            lambda issue: issue.update(selected_at_update=1400),
            lambda issue: issue.update(trial_id='other-trial'),
            lambda issue: issue['expected_outcome'].update(falsification='A different original criterion.'),
            lambda issue: issue['blocked_condition'].update(expected='Different physical target.'),
        ):
            prior = copy.deepcopy(self.prior); mutate(prior[0])
            repaired = hf.prior_feedback_issues(prior, self.context, self.descriptor)
            self.assertFalse(hf.prior_criterion_is_delivered(repaired[0], self.context))
        repaired = hf.prior_feedback_issues(self.prior, self.context, self.descriptor)
        changed = copy.deepcopy(self.context); changed['entries'][0]['cases'][0]['revision']['falsification'] = 'Changed after delivery'
        self.assertFalse(hf.prior_criterion_is_delivered(repaired[0], changed))

    def test_deferred_failure_preserves_counters_reward_and_retries_new_evidence(self):
        cfg = scheduler.configuration(); cfg['updates'] = 10000
        coordinator = Coordinator(cfg)
        decisions = scheduler.consume(coordinator, [False]*5)
        request = coordinator.begin_diagnosis(500)
        cfg['_agent_diagnosis'] = request
        error = FeedbackUnavailableError('Provider timeout', kind='provider_attempts_exhausted')
        coordinator.fail_diagnosis(request['request_id'], 500, error)
        with tempfile.TemporaryDirectory() as temporary:
            receipt = defer_feedback(cfg, temporary, coordinator, decisions[-1], 500, error)
            self.assertFalse(receipt['diagnosis_completed'])
            self.assertEqual(coordinator.state['no_promotion_count'], 5)
            self.assertEqual(coordinator.state['last_reward_hash'], 'R0')
            self.assertEqual(coordinator.state['diagnosis_status'], 'failed')
            self.assertFalse((Path(temporary)/'feedback/update_000500/report.json').exists())
        restored = Coordinator(cfg, coordinator.state_dict())
        restored.review(scheduler.evaluation(restored, 600), 600)
        retried = restored.begin_diagnosis(600)
        self.assertNotEqual(retried['request_id'], request['request_id'])
        self.assertEqual(retried['retry_of_request_id'], request['request_id'])
        self.assertEqual(retried['evidence_cutoff_update'], 600)
        self.assertEqual(restored.state['no_promotion_count'], 6)
        self.assertEqual(restored.state['last_reward_hash'], 'R0')

    def test_integrity_failures_are_not_deferred(self):
        cfg = scheduler.configuration()
        with self.assertRaisesRegex(ValueError, 'hash changed'):
            defer_feedback(cfg, '/unused', Coordinator(cfg), {}, 100, ValueError('Evidence hash changed'))
        self.assertIsInstance(MemoryBudgetExceeded('Too large'), FeedbackUnavailableError)

    def test_recovery_routes_do_not_depend_on_error_message_keywords(self):
        examples = [
            (FeedbackUnavailableError('provider unavailable'), 'availability', 'defer'),
            (FeedbackCapacityError('required summary does not fit'), 'availability', 'defer'),
            (FeedbackPendingActionError('implementation needs a new profile'), 'pending_action', 'needs_action'),
            (FeedbackImplementationError('advertised reset field missing'), 'implementation', 'repair'),
            (FeedbackIntegrityError('timeout-looking corrupt evidence'), 'integrity', 'needs_attention'),
            (ValueError('Provider timeout; evidence hash changed'), 'integrity', 'needs_attention'),
            (RuntimeError('implementation defect?'), 'unclassified', 'needs_attention'),
        ]
        for error, category, recovery in examples:
            with self.subTest(error=type(error).__name__):
                result = classify_failure(error)
                self.assertEqual((result['category'], result['recovery']), (category, recovery))

    def test_delayed_review_cannot_extend_original_trial_metric_budget(self):
        cfg = escalation_fixtures.config()
        spec = escalation_fixtures.trial_spec()
        histories = escalation_fixtures.histories(0.)
        histories.append({'report': {'update': 500, 'descriptor_hash': 'R1',
            'curriculum': escalation_fixtures.metrics(1.)}})
        result = escalation.classify_trial_review(cfg, {'trial_spec': spec, 'update': 500}, histories,
                                                  candidate_descriptor_hash='R1')
        self.assertTrue(result['qualified']); self.assertEqual(result['outcome'], 'no_improvement')
        self.assertEqual(result['metric_cutoff_update'], 400)
        self.assertEqual(result['post_evaluation_updates'], [200, 300, 400])


if __name__ == '__main__': unittest.main()
