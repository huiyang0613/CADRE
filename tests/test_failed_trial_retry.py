"""Failed search must supply experience before a new proposal, without fallback PPO."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'runtime/source'))
from cadre.framework import failed_trial_retry as retry, branch_trials as branches, agent_feedback as hf
from cadre.framework.config import digest
from cadre.framework.feedback import completed_feedback_payload, memory_event_key
from cadre.framework.course_redesign import _history
import test_course_origin


class FailedTrialRetryTests(unittest.TestCase):
    def test_maintenance_bootstrap_propagates_incident_to_regeneration(self):
        from test_multilevel_trials import policy
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            config = root/'config.json'; previous = root/'comparisons/previous/request.json'
            bootstrap = root/'comparisons/maintenance/request.json'
            branches.write(config, {'output': str(root), 'feedback': {'trial_updates': 1000}, 'expected_world_size': 1,
                'agent_runtime': {'multilevel': policy()}})
            branches.write(root/'snapshot.json', {})
            branches.write(previous, {'reward_round': 6})
            branches.write(bootstrap, {'kind': 'retry_failed_comparison', 'config': branches.ref(config),
                'source_snapshot': branches.ref(root/'snapshot.json'), 'previous_request': branches.ref(previous),
                'diagnosis_round': 7, 'maintenance_incident': 'incident-transport-failure'})
            branches.write(root/'status.json', {'pending_comparison': str(bootstrap)})
            with patch.object(retry, 'regenerate') as regenerate:
                self.assertIsNone(branches.execute_once(root))
            regenerate.assert_called_once()
            self.assertEqual(regenerate.call_args.args[2], previous)
            self.assertEqual(regenerate.call_args.kwargs, {'round_number': 7,
                'maintenance_incident': 'incident-transport-failure'})

    def test_method_repair_preserves_old_memory_delivery_and_retrieves_failures(self):
        from unittest.mock import Mock
        from cadre.framework import feedback
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            folder = root/'feedback/update_004400/reward_retries/round_003'
            hf.write(folder/'failed_trial_experience.json', {})
            hf.write(folder/'required_memory_delivery.json', {'old_method_receipt': True})
            cfg = {'output': str(root), '_agent_feedback_round': {'number': 3},
                'agent_runtime': {'feedback_method_attempt': 'fixed', 'memory': {'token_budget': 8000}}}
            experience = {'source_report': {}, 'parent_descriptor_hash': 'same', 'trials': [], 'conclusion_limit': 'Scoped evidence'}
            payload = {'update': 4400, 'artifact_refs': {}}
            retrieved = {'task': {'entries': [{'decision': 'regenerate_rewards'}]}}
            memory = Mock()
            with patch.object(retry, 'ensure_frozen_method', side_effect=['old', 'new']), \
                 patch.object(branches, 'verify_ref', return_value=folder/'report.json'), \
                 patch.object(feedback, 'completed_feedback_payload', side_effect=lambda *_: copy.deepcopy(payload)), \
                 patch.object(feedback, 'indexed_memory', return_value=memory), \
                 patch.object(feedback, 'retrieve_memory_context', return_value=retrieved):
                first = retry.seed_memory(cfg, experience, folder/'failed_trial_experience.json', {})
                cfg['agent_runtime']['feedback_method_attempt'] = 'next_fix'
                second = retry.seed_memory(cfg, experience, folder/'failed_trial_experience.json', {})
            self.assertNotEqual(first, second)
            self.assertEqual(json.loads(first.read_text()), retrieved)
            self.assertEqual(json.loads((folder/'required_memory_delivery.json').read_text()), {'old_method_receipt': True})
            keys = [call.args[0] for call in memory.record.call_args_list]
            self.assertNotEqual(keys[0], keys[1])

    def test_round_namespaces_and_memory_keys_do_not_overwrite_diagnosis(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            original = hf.feedback_round_root({}, root, 700)
            cfg = {'_agent_feedback_round': {'number': 2}, 'agent_runtime': {'feedback_method_attempt': 'v2'}}
            nested = hf.feedback_round_root(cfg, root, 700)
            self.assertEqual(nested, original/'reward_retries/round_002')
            self.assertEqual(hf.feedback_destination(cfg, root, 700), nested/'method_attempts/v2')
            self.assertNotEqual(memory_event_key(cfg, '700:observation'), memory_event_key({}, '700:observation'))
            for number in ('../../escape', True, 1, None):
                with self.assertRaises(ValueError):
                    hf.feedback_round_root({'_agent_feedback_round': {'number': number}}, root, 700)

    def test_nested_completed_report_is_memory_eligible_but_not_arbitrary_path(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); cfg = {'_agent_feedback_round': {'number': 2}}
            folder = hf.feedback_round_root(cfg, root, 700)
            report = {'update': 700, 'feedback_round': {'number': 2}, 'diagnosis_completed': True,
                'status': 'comparison_ready', 'diagnosis_request_id': 'request-2', 'method_hash': 'method'}
            branches.write(folder/'report.json', report)
            value = completed_feedback_payload(root, folder/'report.json')
            self.assertEqual(value['diagnosis_request_id'], 'request-2')
            branches.write(root/'other/report.json', report)
            with self.assertRaisesRegex(ValueError, 'canonical'):
                completed_feedback_payload(root, root/'other/report.json')

    def test_l4_keeps_failed_predictions_and_rates_without_implementations(self):
        entry = {'summary': {'reviewed_trials': [{'level': 4, 'outcome': 'stopped_without_selection',
            'prediction': 'More bilateral contacts', 'failure_reasons': ['No advancement in five evaluations'],
            'primary_rate': .06, 'rates': {'tasks': {'task': {'stable_grasp': .06}}},
            'full_declared_budget_completed': False, 'mechanism': 'OLD_IMPLEMENTATION',
            'changed_paths': ['/definitions/old_helper'], 'candidate_updates': 500}]}, 'cases': []}
        projected = _history({'task': {'entries': [entry]}})
        text = json.dumps(projected)
        self.assertIn('More bilateral contacts', text)
        self.assertIn('No advancement', text)
        self.assertIn('primary_rate', text)
        self.assertNotIn('OLD_IMPLEMENTATION', text)
        self.assertNotIn('old_helper', text)

    def test_memory_record_stays_bounded_as_uncapped_rounds_accumulate(self):
        # Each failed round adds two trials; a complete list would outgrow the memory budget.
        keys = ('level', 'outcome', 'prediction', 'competing_explanation', 'falsification', 'failure_reasons',
            'target', 'candidate_updates', 'declared_max_updates', 'full_declared_budget_completed',
            'primary_rate', 'effect_delta', 'retention_delta', 'rates', 'promoted', 'evidence_design')
        def trials(count):
            return [{**dict.fromkeys(keys), 'level': 3 + k % 2, 'outcome': 'no_improvement',
                     'prediction': f'prediction {k}', 'rates': {'stage': k}, 'primary_rate': k/100,
                     'descriptor_hash': f'{k:064d}'} for k in range(count)]
        for count, earlier in ((2, 0), (10, 8), (60, retry.MEMORY_EARLIER_TRIALS)):
            with self.subTest(count=count):
                record = retry.memory_trials({'trials': trials(count)}, 2)
                rows = record['reviewed_trials']
                self.assertEqual(len(rows), earlier + 2)
                self.assertEqual(record['earlier_trials_omitted'], count - 2 - earlier)
                self.assertEqual([r['prediction'] for r in rows[-2:]], [f'prediction {count-2}', f'prediction {count-1}'])
                self.assertEqual(rows[-1]['rates'], {'stage': count-1})
                for row in rows[:-2]:
                    self.assertEqual(set(row), set(retry.OUTCOME_KEYS))
                if earlier:
                    # The newest earlier trials are kept; implementations never enter memory.
                    self.assertEqual(rows[earlier-1]['primary_rate'], (count-3)/100)
                self.assertNotIn('descriptor_hash', json.dumps(record))
        # Without a latest-round size every trial stays complete.
        self.assertEqual(retry.memory_trials({'trials': trials(2)})['reviewed_trials'], retry.memory_summary(trials(2)))
        # Course redesign still sees the earlier outcomes.
        record = retry.memory_trials({'trials': trials(6)}, 2)
        history = _history({'task': {'entries': [{'summary': record, 'cases': []}]}})
        self.assertIn('"primary_rate": 0.01', json.dumps(history))

    def test_regeneration_context_keeps_identities_of_no_improvement_trials(self):
        # A reviewed no_improvement trial escalates the next round; build_context reads its descriptor hash.
        from cadre.framework import feedback_escalation as escalation
        from cadre.framework.curriculum_spec import DATA_ADAPTER
        method = json.loads((Path(__file__).resolve().parents[1]/'configs/method/cadre_v1.json').read_text())
        summary_keys = ('level', 'outcome', 'prediction', 'competing_explanation', 'falsification',
            'failure_reasons', 'target', 'candidate_updates', 'declared_max_updates',
            'full_declared_budget_completed', 'primary_rate', 'effect_delta', 'retention_delta', 'rates',
            'promoted', 'evidence_design')
        trial = {**dict.fromkeys(summary_keys), 'level': 4, 'outcome': 'no_improvement',
                 'evidence_design': 'matched_control', 'descriptor_hash': 'b'*64, 'parent_descriptor_hash': 'a'*64,
                 'effective_graph_hash': 'c'*64, 'source_escalation_level': 0, 'matched_updates': 300}
        cfg = {'agent_runtime': {'escalation': method['agent_runtime']['escalation']},
               'feedback': {'trial_updates': 1000}, 'curriculum': {},
               '_retry_experience': {'parent_descriptor_hash': 'a'*64, 'trials': retry.retry_trials([trial])}}
        course = {'course': 'full_task', 'course_index': 6, 'target': 'native_success', 'full_task': True,
                  'course_adapter': DATA_ADAPTER, 'reference_descriptor_hash': 'r'*64,
                  'evaluation_protocol_hash': 'e'*64, 'reset': {'id': 'near', 'bank_hash': 'h'*64}}
        with tempfile.TemporaryDirectory() as temp:
            context = escalation.build_context(cfg, Path(temp).resolve(), 900, course)
        self.assertEqual(context['level'], 1)
        self.assertEqual(context['trial_assessments'][-1]['descriptor_hash'], 'b'*64)
        self.assertEqual(context['trial_assessments'][-1]['matched_updates'], 300)

    def test_execute_regenerates_before_returning_a_continuation(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); first = root/'comparisons/first/request.json'; second = root/'comparisons/second/request.json'
            branches.write(root/'config.json', {'output': str(root)})
            branches.write(root/'status.json', {'pending_comparison': str(first)})
            order = []
            def step(*_):
                order.append('compare')
                return None if len(order) == 1 else second.parent/'continuation.pt'
            def regenerate(*args):
                order.append('generate_with_memory')
                self.assertEqual(args[2], first)
                hf.write(root/'status.json', {'pending_comparison': str(second)})
            with patch.object(branches, 'execute_once', side_effect=step), patch.object(retry, 'regenerate', side_effect=regenerate):
                target = branches.execute(root)
            self.assertEqual(order, ['compare', 'generate_with_memory', 'compare'])
            self.assertEqual(target, second.parent/'continuation.pt')
            self.assertEqual(json.loads((root/'status.json').read_text())['completed_comparison'], str(second.parent))

    def test_execute_ends_when_regeneration_exhausts_the_retry_budget(self):
        # The last failed round ends the run in regenerate(); execute must not look for another comparison.
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); first = root/'comparisons/first/request.json'
            branches.write(root/'config.json', {'output': str(root)})
            branches.write(root/'status.json', {'pending_comparison': str(first)})
            def exhausted(*_):
                hf.write(root/'status.json', {'status': 'completed_early_stop', 'pending_comparison': None})
            with patch.object(branches, 'execute_once', return_value=None) as once, \
                    patch.object(retry, 'regenerate', side_effect=exhausted):
                self.assertIsNone(branches.execute(root))
            once.assert_called_once()
            self.assertEqual(json.loads((root/'status.json').read_text())['status'], 'completed_early_stop')

    def test_all_failed_does_not_write_continuation_or_replace_latest(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            from test_multilevel_trials import policy
            cfg = {'output': str(root), 'agent_runtime': {'failed_trial_retry': {'policy_id': retry.POLICY, 'max_rounds': 3},
                                                             'multilevel': policy()},
                'envs_per_task': 512, 'expected_world_size': 1, 'rollout_steps': 24,
                'rsl_rl': {'algorithm': {'gamma': .98, 'lam': .95}}}
            parent = {'update': 700, 'config': cfg, 'descriptors': {'task': 'R0'}, 'descriptor_hash': 'R0'}
            branches.save(root/'parent.pt', parent); (root/'latest.pt').write_bytes(b'unchanged')
            folder = root/'comparisons/first'
            folder.mkdir(parents=True)
            branches.write(folder/'parallel_execution.json', {'fixture': 'run_parallel receipt'})
            request = {'update': 700, 'parent_checkpoint': branches.ref(root/'parent.pt'), 'course_entry_anchor': {'path': 'unused'}}
            report = {'comparison_result': str(root/'feedback/result.json')}
            rows = [{'level': n, 'ppo_updates': 500} for n in (1,2,3,4)]
            with patch.object(branches, 'verify_stronger_tests', return_value={}), \
                 patch.object(branches, 'options', return_value={'tie_tolerance': .05, 'execution': 'parallel_matched_checkpoint_v1'}), \
                 patch.object(branches, 'record_outcome_memory') as memory:
                result = branches.publish_outcome(cfg, request, report, folder, rows, None, 'criteria_not_met')
            self.assertIsNone(result)
            memory.assert_called_once()
            self.assertFalse((folder/'continuation.pt').exists())
            self.assertFalse((folder/'commit.json').exists())
            self.assertEqual((root/'latest.pt').read_bytes(), b'unchanged')
            self.assertTrue((folder/'retry_pending.json').exists())

    def test_retry_budget_ends_training_without_generation(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); cfg, parent = test_course_origin.CourseOriginTests().fixture(root)
            cfg['agent_runtime']['failed_trial_retry'] = {'policy_id': retry.POLICY, 'max_rounds': 3}
            branches.write(root/'request.json', {'reward_round': 3, 'update': parent['update'],
                                                 'parent_checkpoint': branches.ref(root/'latest.pt')})
            with patch.object(retry, 'collect') as collect:
                self.assertIsNone(retry.regenerate(cfg, root/'config.json', root/'request.json'))
                collect.assert_not_called()
            self.assertEqual(json.loads((root/'status.json').read_text())['status'], 'completed_early_stop')
            stop = json.loads((root/'early_stop.json').read_text())
            self.assertEqual(stop['reason'], 'reward_retry_rounds_exhausted')
            saved = torch.load(root/'latest.pt', map_location='cpu', weights_only=False)
            self.assertEqual(saved['curriculum']['early_stop']['reason'], 'reward_retry_rounds_exhausted')

    def uncapped(self, root, updates):
        from test_multilevel_trials import policy
        cfg, parent = test_course_origin.CourseOriginTests().fixture(root)
        cfg['agent_runtime']['multilevel'] = policy()
        cfg['agent_runtime']['failed_trial_retry'] = {'policy_id': retry.POLICY, 'max_rounds': None}
        cfg['updates'] = updates
        branches.write(root/'request.json', {'reward_round': 4, 'update': parent['update'],
                                             'parent_checkpoint': branches.ref(root/'latest.pt')})
        branches.write(root/'result.json', {'selected_level': None, 'rows': [{'level': 3}]})  # The reviewed, unselected round 4.
        keys = ('level', 'outcome', 'prediction', 'competing_explanation', 'falsification', 'failure_reasons',
                'target', 'candidate_updates', 'declared_max_updates', 'full_declared_budget_completed',
                'primary_rate', 'effect_delta', 'retention_delta', 'rates', 'promoted', 'evidence_design')
        trial = {**dict.fromkeys(keys), 'level': 3, 'outcome': 'stopped_without_selection',
                 'descriptor_hash': 'b'*64, 'parent_descriptor_hash': parent['descriptor_hash'],
                 'effective_graph_hash': 'c'*64, 'source_escalation_level': 0, 'matched_updates': 1000,
                 'candidate_end_update': 2100}
        experience = {'parent_descriptor_hash': parent['descriptor_hash'], 'trials': [trial]}
        return cfg, experience

    def test_uncapped_rounds_end_when_no_complete_trial_fits_the_update_budget(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); cfg, experience = self.uncapped(root, updates=3000)
            # Retry clock 2100 (last trial end) leaves 900 < 1000 updates for another trial.
            with patch.object(retry, 'collect', return_value=experience), \
                    patch('cadre.framework.feedback.run_feedback') as feedback:
                self.assertIsNone(retry.regenerate(cfg, root/'config.json', root/'request.json'))
                feedback.assert_not_called()
            self.assertEqual(json.loads((root/'status.json').read_text())['status'], 'completed_early_stop')
            stop = json.loads((root/'early_stop.json').read_text())
            self.assertEqual((stop['reason'], stop['scope']), ('update_budget_exhausted', 'run'))

    def test_uncapped_rounds_continue_past_the_former_round_limit(self):
        class Reached(Exception):
            pass
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); cfg, experience = self.uncapped(root, updates=10000)
            with patch.object(retry, 'collect', return_value=experience), \
                    patch.object(retry, 'seed_memory', return_value='memory') as seed, \
                    patch('cadre.framework.feedback.run_feedback', side_effect=Reached):
                with self.assertRaises(Reached):  # Round 5 reaches a new diagnosis instead of ending the run.
                    retry.regenerate(cfg, root/'config.json', root/'request.json')
            self.assertEqual(seed.call_args.args[4], 1)  # Round 4's single trial is the complete memory record.
            state = json.loads((root/'status.json').read_text())
            self.assertEqual((state['status'], state['feedback_round']), ('diagnosing_with_failed_trial_memory', 5))
            self.assertFalse((root/'early_stop.json').exists())

    def test_next_round_request_drops_branch_carry_overs_of_the_previous_comparison(self):
        previous = {'kind': 'reward_comparison', 'reward_round': 2, 'course_entry_anchor': {'path': 'a'},
                    'maintenance_incident': 'i', 'trial_start_update': 2200,
                    'continued_branches': [{'level': 3, 'branch': 'old/L3'}],
                    'rejected_candidates': [{'level': 4, 'previous_branch': 'old/L4'}]}
        new = retry.next_request(previous, reward_round=3, trial_start_update=3200)
        self.assertEqual(new, {'kind': 'reward_comparison', 'reward_round': 3, 'course_entry_anchor': {'path': 'a'},
                               'maintenance_incident': 'i', 'trial_start_update': 3200})
        self.assertIn('continued_branches', previous)

    def test_retry_clock_preserves_200_weights_and_700_admission_parent(self):
        from test_multilevel_trials import policy
        from cadre.framework import course_origin
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); cfg, parent = test_course_origin.CourseOriginTests().fixture(root)
            cfg['agent_runtime']['multilevel'] = policy()
            request = {'parent_checkpoint': branches.ref(root/'latest.pt'), 'update': 700, 'trial_start_update': 1200,
                       'course_entry_anchor': course_origin.pin_anchor(cfg, parent)}
            folder = root/'comparisons/retry/L3'; proposal = root/'feedback/L3'; reward = {'synthetic/task': 'candidate'}
            candidate = {'level': 3, 'parent_descriptor_hash': parent['descriptor_hash'], 'agent_context': str(proposal/'context.json'),
                         'artifact_dir': str(proposal), 'descriptors': str(proposal/'descriptors.json')}
            branches.write(proposal/'context.json', {'diagnosis_request': {}})
            branches.write(proposal/'descriptors.json', reward)
            branches.write(proposal/'admission_receipt.json', {'status': 'trial_permitted', 'candidate_hash': digest(reward),
                                                            'parent_hash': parent['descriptor_hash']})
            with patch('cadre.framework.agent_feedback.verify_activation') as admission:
                actual = branches.prepare_branch(cfg, request, candidate, folder, 2200)
            self.assertEqual(admission.call_args.args[2], 700)
            saved = torch.load(folder/'start.pt', map_location='cpu', weights_only=False)
            branches.verify_branch(actual, folder/'start.pt', saved)
            self.assertEqual(saved['update'], 1200)
            self.assertEqual(actual['_agent_branch']['diagnosis_evidence_update'], 700)
            self.assertEqual(actual['_agent_branch']['learning_origin_update'], 200)
            self.assertEqual(actual['_agent_branch']['start_update'], 1200)
            self.assertEqual(saved['curriculum']['attempt_no_advancement_count'], 0)

    def test_versioned_scope_gets_finite_recovery_budget_without_losing_history(self):
        from cadre.framework import course_origin
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); cfg, parent = test_course_origin.CourseOriginTests().fixture(root)
            reference = course_origin.pin_anchor(cfg, parent)
            policy = {'policy_id': retry.POLICY, 'first_round': 7, 'max_rounds': 3}
            parent['curriculum']['course_recovery_count'] = 3
            original_identity = branches.learning_identity(parent)
            for number in (7, 8, 9):
                retry.bind_recovery_scope(parent['curriculum'], policy, number)
                self.assertEqual(parent['curriculum']['course_recovery_count'], number-7)
                restored = course_origin.restored(cfg, parent, reference)
                self.assertEqual(restored['curriculum']['course_recovery_count'], number-6)
                self.assertEqual(restored['curriculum']['reward_scope_absolute_round'], number)
                self.assertEqual(branches.learning_identity(restored),
                                 course_origin.load_anchor(cfg, reference, parent)[1]['learning_state_sha256'])
            self.assertEqual(branches.learning_identity(parent), original_identity)
            self.assertEqual(parent['curriculum']['reward_scope_recovery_history'], [{
                'first_round': 1, 'last_absolute_round': 6, 'course_recovery_count': 3,
                'reason': 'explicit_versioned_reward_scope_change'}])
            with self.assertRaisesRegex(ValueError, 'outside'):
                retry.bind_recovery_scope(parent['curriculum'], policy, 10)
            with self.assertRaisesRegex(ValueError, 'outside'):
                retry.bind_recovery_scope(parent['curriculum'], {**policy, 'first_round': 1}, 3)

    def test_same_scope_retry_does_not_reset_spent_recoveries(self):
        state = {'course_recovery_count': 2, 'reward_scope_first_round': 7}
        retry.bind_recovery_scope(state, {'first_round': 7, 'max_rounds': 3}, 8)
        self.assertEqual(state['course_recovery_count'], 2)
        retry.bind_recovery_scope(state, {'first_round': 7, 'max_rounds': 3}, 8)
        self.assertEqual(state['course_recovery_count'], 2)
        self.assertNotIn('reward_scope_recovery_history', state)


if __name__ == '__main__':
    unittest.main()
