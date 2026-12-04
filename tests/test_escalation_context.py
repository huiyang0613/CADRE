"""Escalation enters diagnosis before proposal; no provider or simulator calls."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from test_agent_feedback import config, fixture, load
from cadre.framework import agent_feedback as hf, temporal_evidence as temporal, feedback
from cadre.framework.config import digest
from cadre.framework.feedback_escalation import EscalationPendingAction
from cadre.feedback.program import replay


def setup(root):
    cfg = config()
    cfg['agent_runtime'] = {'run_root':str(root), 'method_id':'synthetic-escalation',
        'escalation':{'enabled':True, 'policy_id':'structural_reward_escalation_v1',
            'keep_threshold':2, 'min_post_evaluations':3}}
    for key in ('rules_path',):
        filename = root/'rules'/key
        filename.parent.mkdir(exist_ok=True)
        filename.write_text('Frozen synthetic escalation rule; no task-specific answer.')
        cfg['agent_runtime'][key] = str(filename)
    cfg['_agent_diagnosis'] = {'request_id':'synthetic-1900', 'trigger_update':1900,
        'evidence_cutoff_update':1900, 'context_id':'synthetic-course-reset',
        'allow_activation':True, 'pending_trial':None}
    escalation = {'schema':'cadre.feedback_escalation.v1', 'policy_id':'structural_reward_escalation_v1',
        'active':True, 'level':1, 'trigger':'consecutive_keep', 'consecutive_keep_count':2,
        'context_key':'synthetic-course-reset', 'history':[],
        'allowed_actions':['structural_reward_trial','targeted_measurement','separate_version'],
        'trial_updates':1000, 'criterion_review':None}
    return cfg, escalation


class EscalationContextTests(unittest.TestCase):
    def test_pending_actions_do_not_publish_a_completed_boundary(self):
        parent = load('initial_descriptors.json')
        for status, action in (('pending_evidence', 'request_specific_evidence'),
                               ('blocked_profile_validation', 'request_profile_revision')):
            with self.subTest(status=status), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary); cfg, escalation = setup(root)
                destination = root/'feedback/update_001900'
                history = [{'report': {'update':1900}}]
                with patch('cadre.framework.feedback_escalation.build_context', return_value=escalation):
                    hf.prepare_context(cfg, destination, parent, history[0]['report'])
                report = {'update':1900, 'status':'evidence_requested',
                    'escalation_status':status, 'escalation_level':1,
                    'escalation_plan':{'action':action}}
                def finish(options, output, update):
                    return hf.finish_round(options, destination, report, parent,
                        load('reward_config.json'), {}, history, {})
                for _ in range(2):
                    with patch.object(feedback, '_run_feedback', side_effect=finish), \
                            patch.object(feedback, 'complete_memory_round') as complete, \
                            patch.object(hf, 'export_trace') as export:
                        with self.assertRaisesRegex(EscalationPendingAction, status):
                            feedback.run_feedback(cfg, root, 1900)
                        export.assert_called_once()
                        complete.assert_not_called()
                    self.assertFalse((destination/'report.json').exists())
                    self.assertFalse(report['diagnosis_completed'])
                receipt = hf.read(destination/'escalation_action_pending.json')
                self.assertFalse(receipt['executed'])
                self.assertFalse(receipt['training_may_continue'])
                self.assertEqual(receipt['plan'], report['escalation_plan'])

    def test_failed_structural_admission_keeps_the_request_pending(self):
        parent = load('initial_descriptors.json'); task = next(iter(parent))
        for failure in ('fixed_semantics', 'coverage'):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary); cfg, escalation = setup(root)
                destination = root/'feedback/update_001900'
                history = [{'report': {'update':1900}}]
                with patch('cadre.framework.feedback_escalation.build_context', return_value=escalation):
                    hf.prepare_context(cfg, destination, parent, history[0]['report'])
                candidate = copy.deepcopy(parent)
                name = 'event_lifting' if failure == 'fixed_semantics' else 'approach_credit'
                candidate[task]['stages'][0]['constraint']['program']['definitions'][name] = {'const':.4}
                filename = destination/'candidate_descriptors.json'; hf.write(filename, candidate)
                report = {'update':1900, 'status':'accepted_for_trial', 'trial_id':'synthetic',
                    'parent_descriptor_hash':digest(parent), 'descriptor_hash':digest(candidate),
                    'descriptors':str(filename), 'escalation_status':'structural_trial_proposed',
                    'escalation_level':1, 'escalation_plan':{'action':'propose_bounded_trial', 'trial':{}}}
                with self.assertRaisesRegex(EscalationPendingAction, 'admission_failed'):
                    hf.finish_round(cfg, destination, report, parent,
                        load('reward_config.json'), {}, history, {})
                self.assertFalse(report['diagnosis_completed'])
                self.assertFalse((destination/'report.json').exists())
                pending = hf.read(destination/'escalation_action_pending.json')
                admission = hf.read(pending['admission_receipt'])
                self.assertEqual(pending['admission_receipt_hash'], digest(admission))
                self.assertEqual(pending['status'], 'admission_failed')
                self.assertIn(admission['status'], ('rejected', 'insufficient_coverage'))
                self.assertFalse(pending['training_may_continue'])

    def test_first_diagnosis_contains_frozen_escalation_and_seeks_structural_hypotheses(self):
        parent = load('initial_descriptors.json'); task = next(iter(parent))
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); cfg, escalation = setup(root)
            destination = root/'feedback/update_001900'
            evaluation = {'update':1900, 'tasks':[{'task_id':task, 'native_success_rate':0.}]}
            with patch('cadre.framework.feedback_escalation.build_context', return_value=escalation) as build:
                context = hf.prepare_context(cfg, destination, parent, evaluation)
            build.assert_called_once()
            self.assertEqual(context['feedback_escalation'], escalation)
            self.assertEqual(json.loads((destination/'escalation_context.json').read_text()), escalation)
            trajectories = fixture(parent)
            before, episodes = replay(parent, load('reward_config.json'), trajectories, diagnostics_mode='preserve_v1')
            histories = [{'report':evaluation, 'manifest':{'videos':[{'task_id':task,
                'trajectory':'synthetic_fixture', 'path':'synthetic.mp4', 'frames':3}]}}]
            with patch.object(temporal, 'contact_sheet', return_value={'image_path':'synthetic.png'}), \
                    patch.object(temporal.subprocess, 'run') as provider:
                hf.prepare_reviews(cfg, destination, parent, trajectories, before, episodes,
                    histories, [], preview_only=True)
                provider.assert_not_called()
            packet = json.loads((destination/'temporal_reviews/task_000/preview_packet.json').read_text())
            self.assertEqual(packet['feedback_escalation'], escalation)
            prompt, delivered = hf.prompt_context(cfg, 'Synthetic diagnosis', packet)
            self.assertEqual(delivered['feedback_escalation'], escalation)
            for text in ('structural redesign', 'coefficient-only', 'without proving a reward bug',
                         'request the program/expression', 'insufficient_evidence', 'PPO fixed'):
                self.assertIn(text, prompt)

    def test_missing_or_changed_escalation_fails_before_provider(self):
        parent = load('initial_descriptors.json'); task = next(iter(parent))
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); cfg, escalation = setup(root)
            with patch('cadre.framework.feedback_escalation.build_context', return_value=escalation):
                hf.prepare_context(cfg, root/'feedback/update_001900', parent, {'update':1900})
            invalid = copy.deepcopy(cfg); invalid['_feedback_escalation']['active'] = False
            missing = copy.deepcopy(cfg); missing.pop('_feedback_escalation')
            for index, options in enumerate((invalid, missing)):
                with self.subTest(index=index), patch.object(temporal.subprocess, 'run') as provider:
                    with self.assertRaisesRegex(ValueError, 'frozen context'):
                        temporal.call_agent(options, root/str(index), 'Synthetic diagnosis',
                            {'task_id':task}, {'type':'object'}, [], lambda response:None)
                    provider.assert_not_called()

    def test_trial_metric_classification_does_not_claim_physical_resolution(self):
        for outcome in ('no_improvement', 'insufficient_evidence'):
            with self.subTest(outcome=outcome), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary); cfg, _ = setup(root)
                cfg['_agent_diagnosis']['pending_trial'] = {'trial_id':'synthetic-trial',
                    'status':'pending', 'review_after_update':1500}
                baseline = {'course':'lift', 'reset':{'level_index':0},
                    'tasks':[{'success_rates':{'lift':0.}}]}
                previous = {'trial_id':'synthetic-trial', 'descriptor_hash':'synthetic-candidate',
                    'expected_outcomes':[{'phase_expectation':'Synthetic retained ascent prediction'}],
                    'trial_spec':{'baseline_fixed_metrics':baseline, 'fixed_target':'lift',
                        'minimum_effect_delta':.1, 'regression_delta':.1}}
                hf.write(root/'feedback/update_000500/report.json', previous)
                destination = root/'feedback/update_001900'
                histories = [{'report':{'update':1900, 'curriculum':baseline}}]
                assessment = {'qualified':outcome=='no_improvement', 'outcome':outcome,
                    'attribution':'Observational fixed-metric comparison only'}
                with patch('cadre.framework.feedback_escalation.classify_trial_review',
                        return_value=assessment) as classify:
                    result = hf.review_previous(cfg, destination, 1900, histories)
                classify.assert_called_once()
                self.assertEqual(classify.call_args.kwargs['candidate_descriptor_hash'], 'synthetic-candidate')
                self.assertTrue(result['prior_trial_review_completed'])
                review = result['prior_trial_review']
                self.assertEqual(review['outcome'], outcome)
                self.assertEqual(review['physical_prediction_outcome'], 'inconclusive')
                self.assertEqual(review['observable_trial_assessment'], assessment)
                self.assertFalse(review.get('online_learning_validated', False))


if __name__ == '__main__':
    unittest.main()
