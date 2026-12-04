"""Bounded future evidence, deadline reconciliation and immutable trial budgets."""
import copy
from pathlib import Path
import tempfile
import unittest

from test_curriculum_scheduler import configuration, evaluation, consume, completion
from test_escalation_context import setup
from test_agent_feedback import load
from cadre.framework.curriculum import Coordinator
from cadre.framework import agent_feedback as hf
from cadre.framework.config import digest
from cadre.framework.feedback_escalation import EscalationPendingAction, validate_collection_budget
from cadre.framework.feedback_errors import FeedbackIntegrityError


def action(coordinator, budget=200):
    start = coordinator.state['last_review_update']
    return {'action_id': 'synthetic-evidence', 'status': 'pending',
        'created_update': start, 'review_after_update': start + budget,
        'max_training_updates': budget, 'reward_hash': coordinator.state['last_reward_hash'],
        'context_id': coordinator.context_id(), 'request_id': coordinator.state['diagnosis_request_id'],
        'measurement_path': '/curriculum/tasks/0/success_rates/open_alignment',
        'escalation_level': 1}


def review(pending, coordinator):
    receipt = coordinator.diagnosis_context(coordinator.state['last_review_update'])['pending_evidence_evaluation']
    return {'action_id': pending['action_id'], 'spec': copy.deepcopy(pending),
        'review_completed': True, 'evaluation_update': pending['review_after_update'],
        'evaluation_sha256': receipt['report_hash'], 'evaluation_receipt': receipt}


class EvidenceSchedulerTests(unittest.TestCase):
    def scheduled(self, budget=200):
        coordinator = Coordinator(configuration())
        consume(coordinator, [False] * 5)
        coordinator.begin_diagnosis(500)
        pending = action(coordinator, budget)
        coordinator.complete_diagnosis({**completion(coordinator), 'pending_evidence_action': pending}, 500)
        return coordinator, pending

    def test_deadline_triggers_before_fifth_eval_and_survives_restart(self):
        c, pending = self.scheduled()
        c = Coordinator(c.cfg, c.state_dict())
        self.assertEqual(c.review(evaluation(c, 600), 600)['action'], 'continue')
        self.assertEqual(c.review(evaluation(c, 700), 700)['action'], 'diagnose')
        request = c.begin_diagnosis(700)
        self.assertEqual(request['pending_evidence_action'], pending)
        self.assertEqual(request['kind'], 'evidence_review')
        self.assertEqual(request['pending_evidence_evaluation']['update'], 700)
        self.assertTrue(request['allow_activation'])
        before = c.state_dict()
        with self.assertRaisesRegex(ValueError, 'Due evidence'):
            c.complete_diagnosis(completion(c), 700)
        self.assertEqual(c.state, before)
        c.complete_diagnosis({**completion(c), 'prior_evidence_review': review(pending, c)}, 700)
        self.assertIsNone(c.state['evidence_action'])
        self.assertEqual(c.state['evidence_action_history'][0]['status'], 'reviewed')

    def test_interim_diagnosis_keeps_original_evidence_deadline(self):
        c, pending = self.scheduled(1000)
        consume(c, [False] * 5, start=600)
        request = c.begin_diagnosis(1000)
        self.assertFalse(request['allow_activation'])
        self.assertEqual(request['reason'], 'pending_evidence_not_due')
        c.complete_diagnosis(completion(c), 1000)
        self.assertEqual(c.state['evidence_action'], pending)
        self.assertEqual(c.state['evidence_action']['review_after_update'], 1500)

    def test_renewal_cannot_evade_escalation_and_completion_is_atomic(self):
        c, pending = self.scheduled()
        consume(c, [False, False], start=600)
        c.begin_diagnosis(700)
        before = c.state_dict()
        with self.assertRaisesRegex(ValueError, 'replace or extend'):
            c.complete_diagnosis({**completion(c), 'prior_evidence_review': review(pending, c),
                'pending_evidence_action': action(c)}, 700)
        self.assertEqual(c.state, before)

    def test_promotion_expires_old_context_action(self):
        c, pending = self.scheduled()
        consume(c, [True, True], start=600)
        self.assertIsNone(c.state['evidence_action'])
        self.assertEqual(c.state['evidence_action_history'][0]['status'], 'stale')
        self.assertEqual(c.state['evidence_action_history'][0]['action_id'], pending['action_id'])

    def test_invalid_deadline_cannot_consume_unbounded_extra_training(self):
        c, _ = self.scheduled()
        consume(c, [False], start=600)
        bad = evaluation(c, 700)
        bad['curriculum']['tasks'][0]['episode_count'] = 1
        with self.assertRaisesRegex(FeedbackIntegrityError, 'no valid fixed evaluation'):
            c.review(bad, 700)
        self.assertEqual(c.state['evidence_action']['review_after_update'], 700)

    def test_collection_does_not_extend_pending_reward_trial(self):
        c = Coordinator(configuration())
        consume(c, [False] * 5)
        c.begin_diagnosis(500)
        c.state['trial'] = {'trial_id': 'existing', 'status': 'pending', 'review_after_update': 650}
        with self.assertRaisesRegex(ValueError, 'extend a pending reward trial'):
            c.complete_diagnosis({**completion(c), 'pending_evidence_action': action(c)}, 500)
        self.assertEqual(c.state['trial']['review_after_update'], 650)
        self.assertEqual(c.state['no_promotion_count'], 5)


class EvidenceAdmissionTests(unittest.TestCase):
    def inputs(self, root):
        cfg, escalation = setup(root)
        cfg['_agent_context'] = {'context_hash': 'synthetic'}
        cfg['_feedback_escalation'] = {**escalation, 'trial_updates': 1000,
            'current_update': 1900, 'evaluation_every': 100, 'evidence_collection_used': False}
        parent = load('initial_descriptors.json')
        task = next(iter(parent))
        request = {'execution': 'new_training', 'tool': 'fixed_evaluation',
            'task_id': task, 'measurement_path': '/curriculum/tasks/0/success_rates/lift',
            'max_training_updates': 200, 'review_after_update': 2100, 'checkpoint_update': 2100}
        report = {'update': 1900, 'status': 'evidence_requested', 'escalation_status': 'pending_evidence',
            'escalation_level': 1, 'escalation_plan': {'action': 'request_specific_evidence',
                'evidence_request': request}}
        measured = {'update': 1900, 'descriptor_hash': digest(parent),
            'curriculum': {'tasks': [{'task_id': task, 'success_rates': {'lift': 0.}}]}}
        return cfg, parent, report, measured

    def test_admitted_collection_completes_diagnosis_without_reward_activation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); cfg, parent, report, measured = self.inputs(root)
            result = hf.finish_round(cfg, root/'feedback/update_001900', report, parent,
                load('reward_config.json'), {}, [{'report': measured}], {})
            self.assertTrue(result['diagnosis_completed'])
            self.assertTrue(result['training_may_continue'])
            self.assertEqual(result['decision'], 'collect_evidence')
            self.assertEqual(result['descriptor_hash'], digest(parent))
            self.assertEqual(result['pending_evidence_action']['review_after_update'], 2100)
            self.assertIsNone(result['trial_id'])

    def test_missing_interface_remains_blocked(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); cfg, parent, report, measured = self.inputs(root)
            report['escalation_plan']['evidence_request']['measurement_path'] = '/curriculum/unavailable'
            with self.assertRaisesRegex(EscalationPendingAction, 'absent'):
                hf.finish_round(cfg, root/'feedback/update_001900', report, parent,
                    load('reward_config.json'), {}, [{'report': measured}], {})
            self.assertFalse(report['diagnosis_completed'])

    def test_frozen_measurement_is_delivered_and_missing_deadline_never_extends(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); cfg, parent, report, measured = self.inputs(root)
            result = hf.finish_round(cfg, root/'feedback/update_001900', report, parent,
                load('reward_config.json'), {}, [{'report': measured}], {})
            cfg['_agent_diagnosis']['pending_evidence_action'] = result['pending_evidence_action']
            self.assertFalse(hf.review_evidence_action(cfg, {**measured, 'update': 2000})['review_completed'])
            at_deadline = {**measured, 'update': 2100}
            with self.assertRaisesRegex(EscalationPendingAction, 'no valid consumed'):
                hf.review_evidence_action(cfg, at_deadline)
            cfg['_agent_diagnosis']['pending_evidence_evaluation'] = {
                'update': 2100, 'report_hash': digest(at_deadline),
                'context_id': result['pending_evidence_action']['context_id'],
                'descriptor_hash': digest(parent)}
            reviewed = hf.review_evidence_action(cfg, at_deadline)
            self.assertTrue(reviewed['review_completed'])
            self.assertEqual(reviewed['measured_value'], 0.)
            with self.assertRaisesRegex(EscalationPendingAction, 'cannot extend'):
                hf.review_evidence_action(cfg, {**measured, 'update': 2200})
            hf.write(root/'evaluations/update_002100/report.json', at_deadline)
            later = copy.deepcopy(measured)
            later['update'] = 2200
            later['curriculum']['tasks'][0]['success_rates']['lift'] = 1.
            delayed = hf.review_evidence_action(cfg, later)
            self.assertEqual(delayed['evaluation_sha256'], reviewed['evaluation_sha256'])
            self.assertEqual(delayed['measured_value'], 0.)
            self.assertEqual(delayed['excluded_later_training_updates'], 100)
            self.assertEqual(delayed['measurement_cutoff_update'], 2100)
            self.assertTrue(delayed['review_delayed'])
            changed = copy.deepcopy(at_deadline)
            changed['curriculum']['tasks'][0]['success_rates']['lift'] = 1.
            hf.write(root/'evaluations/update_002100/report.json', changed)
            with self.assertRaisesRegex(FeedbackIntegrityError, 'differs from its consumed'):
                hf.review_evidence_action(cfg, {**measured, 'update': 2200})

    def test_repeated_collection_and_off_grid_deadline_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            cfg, _, report, _ = self.inputs(Path(temporary))
            request = report['escalation_plan']['evidence_request']
            context = cfg['_feedback_escalation']
            validate_collection_budget(request, context)
            with self.assertRaises(EscalationPendingAction):
                validate_collection_budget(request, {**context, 'evidence_collection_used': True})
            with self.assertRaisesRegex(ValueError, 'coincide'):
                validate_collection_budget({**request, 'max_training_updates': 150,
                    'review_after_update': 2050, 'checkpoint_update': 2050}, context)


if __name__ == '__main__':
    unittest.main()
