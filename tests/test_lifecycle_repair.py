"""Lifecycle fault injection; no simulator, provider or live run access."""
import copy
import fcntl
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tools'))
import auto_repair as repair
import lifecycle_repair as lifecycle
import launch_training as launch


class LifecycleTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.run = Path(self.tmp.name)/'run'; self.run.mkdir()
        launch.write(self.run/'config.json', {'output': str(self.run), 'agent_runtime': {}})
        launch.write(self.run/'status.json', {'status': 'failed', 'last_logged_update': 1700})
        launch.write(self.run/'curriculum/state.json', {'diagnosis_status': 'completed', 'last_review_update': 1700})
        (self.run/'latest.pt').write_bytes(b'saved learning state')

    def comparison(self):
        folder = self.run/'comparisons/round3'; folder.mkdir(parents=True)
        launch.write(folder/'report.json', {'admitted_candidates': []})
        request = {'update': 1700, 'trial_start_update': 2700, 'reward_round': 3,
            'config': lifecycle.ref(self.run/'config.json'),
            'parent_checkpoint': lifecycle.ref(self.run/'latest.pt'),
            'report': lifecycle.ref(folder/'report.json')}
        launch.write(folder/'request.json', request)
        launch.write(folder/'L3/failed_train_rank_0.json', {'traceback': 'Operation cannot reduce/index the environment axis'})
        launch.write(self.run/'status.json', {'status': 'failed', 'last_logged_update': 1700,
            'pending_comparison': str(folder/'request.json')})
        return folder, request

    def test_failed_reseed_comparison_is_repairable(self):
        folder, request = self.comparison()
        launch.write(folder/'request.json', dict(request, kind='reseed_comparison'))
        incident = repair.detect_failure(self.run)
        self.assertEqual(incident['recovery'], 'repair')
        self.assertIsNotNone(incident['checkpoint'])

    def test_completed_diagnosis_does_not_hide_branch_crash(self):
        folder, _ = self.comparison()
        incident = repair.detect_failure(self.run)
        self.assertEqual(incident['resume_mode'], 'comparison')
        self.assertEqual(incident['recovery'], 'repair')
        self.assertTrue(any('environment axis' in e['tail'] for e in incident['evidence']))
        self.assertEqual(lifecycle.verify_boundary(self.run, incident)['output'], str(self.run))
        (folder/'L3/failed_train_rank_0.json').write_text('{}')
        with self.assertRaisesRegex(ValueError, 'changed'):
            lifecycle.verify_boundary(self.run, incident)


    def test_startup_main_evaluation_and_coordinator_errors_are_detected(self):
        for stage in ('startup', 'train', 'evaluate', 'selection', 'continuation'):
            with self.subTest(stage=stage):
                launch.write(self.run/f'failed_{stage}.json', {'traceback': f'{stage} exception'})
                if stage == 'startup':
                    (self.run/'latest.pt').unlink()
                incident = repair.detect_failure(self.run)
                self.assertEqual(incident['resume_mode'], 'fresh' if stage == 'startup' else 'train')
                self.assertTrue(any(stage+' exception' in e['tail'] for e in incident['evidence']))
                (self.run/'latest.pt').write_bytes(b'saved learning state')

    def test_stop_success_and_budget_exhaustion_are_not_errors(self):
        for status in lifecycle.TERMINAL:
            launch.write(self.run/'status.json', {'status': status})
            with self.subTest(status=status):
                self.assertIsNone(repair.detect_failure(self.run))
        launch.write(self.run/'status.json', {'status': 'failed'})
        (self.run/'STOP').touch()
        self.assertIsNone(repair.detect_failure(self.run))

    def test_healthy_or_orphan_worker_lock_prevents_duplicate_repair(self):
        with (self.run/'supervisor.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.assertIsNone(lifecycle.detect(self.run))

    def test_comparison_recovery_keeps_inputs_clocks_and_old_artifacts(self):
        folder, original = self.comparison()
        incident = lifecycle.detect(self.run)
        revision = self.run/'method_revisions/fix'
        launch.write(revision/'config.json', {'fixed': True})
        launch.write(revision/'source_snapshot.json', {'immutable': True})
        new = lifecycle.clone_comparison(self.run, incident, revision)
        got = lifecycle.read(new)
        self.assertNotEqual(new.parent, folder)
        for key in ('update', 'trial_start_update', 'reward_round', 'parent_checkpoint', 'report'):
            self.assertEqual(got[key], original[key])
        self.assertEqual(lifecycle.read(folder/'request.json'), original)
        self.assertEqual(got['config'], lifecycle.ref(revision/'config.json'))
        self.assertEqual(got['maintenance_parent'], lifecycle.ref(folder/'request.json'))

    def test_curriculum_recovery_pins_proposal_and_admission(self):
        folder, request = self.comparison()
        launch.write(folder/'proposal.json', {'candidate': 'physical-course'})
        launch.write(folder/'admission.json', {'status': 'validated'})
        request.update(kind='curriculum_trial', curriculum_round=1,
            curriculum_proposal=lifecycle.ref(folder/'proposal.json'),
            curriculum_admission=lifecycle.ref(folder/'admission.json'))
        launch.write(folder/'request.json', request)
        incident = lifecycle.detect(self.run)
        revision = self.run/'method_revisions/curriculum_fix'
        launch.write(revision/'config.json', {})
        launch.write(revision/'source_snapshot.json', {})
        new = lifecycle.read(lifecycle.clone_comparison(self.run, incident, revision))
        self.assertEqual(new['curriculum_proposal'], request['curriculum_proposal'])
        self.assertEqual(new['curriculum_admission'], request['curriculum_admission'])
        self.assertEqual(new['trial_start_update'], request['trial_start_update'])

    def test_prior_completed_report_is_not_a_recovery_receipt(self):
        folder, _ = self.comparison(); incident = lifecycle.detect(self.run)
        launch.write(self.run/'repairs'/incident['id']/'incident.json', incident)
        result = {'incident': incident['id']}
        launch.write(self.run/'feedback/update_001700/report.json', {'diagnosis_completed': True})
        self.assertFalse(lifecycle.recovered(self.run, result))
        launch.write(folder/'request.json', {'maintenance_incident': incident['id']})
        launch.write(folder/'commit.json', {'committed': True})
        launch.write(self.run/'status.json', {'completed_comparison': str(folder)})
        self.assertTrue(lifecycle.recovered(self.run, result))

    def test_stale_comparison_pointer_cannot_rewind_later_main_training(self):
        folder, _ = self.comparison()
        launch.write(folder/'commit.json', {'update': 1000, 'checkpoint': {'path': 'old', 'sha256': 'old'}})
        incident = lifecycle.detect(self.run)
        self.assertEqual(incident['resume_mode'], 'train')
        self.assertEqual(incident['checkpoint']['path'], str(self.run/'latest.pt'))
        self.assertIsNone(incident['pending_comparison'])

    def test_repair_packet_includes_candidate_and_bounds_duplicate_logs(self):
        folder, _ = self.comparison()
        candidate = self.run/'feedback/candidate.json'
        launch.write(candidate, {'frozen': True})
        launch.write(candidate.parent/'delta.json', [{'stage_id': 'placement', 'new_program': {'outputs': {'score': 'region norm'}}}])
        launch.write(folder/'L3/config.json', {'_agent_branch': {'level': 3, 'candidate': lifecycle.ref(candidate)}})
        incident = lifecycle.detect(self.run)
        incident['evidence'] = [{'path': 'error', 'sha256': 'pinned', 'tail': 'x'*16000}]*6
        source = self.run/'source'
        for name in ('multilevel_feedback', 'temporal_evidence', 'constraint_search'):
            file = source/f'cadre/framework/{name}.py'; file.parent.mkdir(parents=True, exist_ok=True); file.write_text('# source')
        packet = repair.capture_packet(self.run, incident, source, [])
        self.assertEqual(packet['read_only_contracts']['candidate_programs'][0]['program']['outputs']['score'], 'region norm')
        self.assertNotIn('evidence', packet['incident'])
        self.assertLess(len(json.dumps(packet)), 40000)

    def test_runtime_recovery_preserves_completed_decision_and_counters(self):
        import torch
        saved = {'update': 1700, 'config': {}, 'agent': {'x': torch.ones(2)},
            'curriculum': {'diagnosis_status': 'completed', 'last_boundary_completed_update': 1700,
                'pass_streak': 1, 'trial': {'deadline': 2700}, 'evaluation_ledger': ['evaluation']}}
        restored = repair.prepare_checkpoint(saved, {'new_method': True}, {'schema': 'cadre.lifecycle_incident.v1'})
        self.assertEqual(restored['curriculum'], saved['curriculum'])
        self.assertEqual(repair.learning_identity(restored), repair.learning_identity(saved))

    def test_supervisor_exceptions_publish_failure_without_diagnosis(self):
        with patch.object(launch, '_supervise', side_effect=RuntimeError('preflight failure')):
            with self.assertRaisesRegex(RuntimeError, 'preflight failure'):
                launch.supervise(self.run, sys.executable)
        self.assertIn('preflight failure', lifecycle.read(self.run/'supervisor_failure.json')['traceback'])
        self.assertIsNotNone(lifecycle.detect(self.run))

    def test_moved_comparison_pointer_retains_actual_coordinator_error(self):
        folder, _ = self.comparison()
        old = self.run/'comparisons/first/coordinator.log'; old.parent.mkdir()
        old.write_text('FeedbackUnavailableError: Trial must declare all submitted edit paths')
        state = lifecycle.read(self.run/'status.json')
        state['error'] = {'traceback': 'OLD fixed course index error'}
        launch.write(self.run/'status.json', state)
        for explicit in (False, True):
            info = {'command': [sys.executable, '-m', 'cadre.framework.branch_trials']}
            if explicit:
                info['log_path'] = str(old)
            launch.write(self.run/'launch.json', info)
            incident = lifecycle.detect(self.run)
            self.assertEqual(incident['evidence'][0]['path'], str(old))
            self.assertIn('submitted edit paths', incident['error'])
            self.assertNotIn('OLD fixed', incident['error'])

    def test_child_exit_publishes_fresh_failure_and_immutable_log_reference(self):
        log = self.run/'child.log'; log.write_text('NEW provider rejection')
        launch.write(self.run/'status.json', {'status': 'failed', 'error': {'traceback': 'OLD'}})
        path = launch.record_child_failure(self.run, 'comparison', ['coordinator'], log, 1)
        state = lifecycle.read(self.run/'status.json')
        self.assertEqual(state['error']['traceback'], 'NEW provider rejection')
        self.assertEqual(state['error']['log'], lifecycle.ref(log))
        self.assertEqual(state['active_failure'], str(path))
        self.assertEqual(lifecycle.read(path), state['error'])

    def test_completed_failed_comparison_recovers_generation_not_training(self):
        folder, request = self.comparison()
        launch.write(folder/'result.json', {'qualified': True, 'selected_level': None,
            'parent_checkpoint': request['parent_checkpoint'], 'update': request['update']})
        launch.write(folder/'retry_pending.json', {'result': lifecycle.ref(folder/'result.json'),
            'next_action': 'regenerate_with_failed_trial_memory', 'unchanged_reward_training': False})
        incident = lifecycle.detect(self.run)
        revision = self.run/'method_revisions/retry_fix'
        launch.write(revision/'config.json', {}); launch.write(revision/'source_snapshot.json', {})
        recovered = lifecycle.read(lifecycle.clone_comparison(self.run, incident, revision))
        self.assertEqual(recovered['kind'], 'retry_failed_comparison')
        self.assertEqual(recovered['previous_request'], lifecycle.ref(folder/'request.json'))
        self.assertEqual(recovered['reward_round'], request['reward_round'])
        self.assertEqual(recovered['trial_start_update'], request['trial_start_update'])
        self.assertEqual(lifecycle.read(folder/'request.json'), request)

    def regeneration_bootstrap(self):
        folder, request = self.comparison()
        request['kind'] = 'reward_comparison'
        launch.write(folder/'request.json', request)
        launch.write(folder/'result.json', {'qualified': True, 'selected_level': None,
            'parent_checkpoint': request['parent_checkpoint'], 'update': request['update']})
        bootstrap = self.run/'comparisons/retry_bootstrap/request.json'
        launch.write(self.run/'source_snapshot.json', {'frozen': True})
        launch.write(bootstrap, {'kind': 'retry_failed_comparison', 'diagnosis_round': 7,
            'previous_request': lifecycle.ref(folder/'request.json'),
            'config': lifecycle.ref(self.run/'config.json'),
            'source_snapshot': lifecycle.ref(self.run/'source_snapshot.json')})
        launch.write(self.run/'status.json', {'status': 'failed', 'last_logged_update': 7600,
            'pending_comparison': str(bootstrap), 'error': 'reward-generation transport failed'})
        return folder, bootstrap

    def test_regeneration_bootstrap_resolves_verified_parent_and_retries_generation(self):
        folder, bootstrap = self.regeneration_bootstrap()
        incident = repair.detect_failure(self.run)
        self.assertEqual(incident['resume_mode'], 'comparison')
        self.assertEqual(incident['recovery'], 'repair')
        self.assertEqual(incident['checkpoint'], lifecycle.ref(self.run/'latest.pt'))
        pinned = {item['path'] for item in incident['comparison_inputs']}
        self.assertTrue({str(bootstrap), str(folder/'request.json'), str(folder/'result.json')}.issubset(pinned))
        self.assertEqual(incident['comparison_bootstraps'], [lifecycle.ref(bootstrap)])
        revision = self.run/'method_revisions/bootstrap_fix'
        launch.write(revision/'config.json', {'fixed': True})
        launch.write(revision/'source_snapshot.json', {'frozen': True})
        recovered = lifecycle.read(lifecycle.clone_comparison(self.run, incident, revision))
        self.assertEqual(recovered['kind'], 'retry_failed_comparison')
        self.assertEqual(recovered['diagnosis_round'], 7)
        self.assertEqual(recovered['previous_request'], lifecycle.ref(folder/'request.json'))
        self.assertNotIn('parent_checkpoint', recovered)
        self.assertEqual(recovered['config'], lifecycle.ref(revision/'config.json'))

    def test_regeneration_bootstrap_changed_source_blocks_resume(self):
        folder, _ = self.regeneration_bootstrap()
        incident = repair.detect_failure(self.run)
        launch.write(folder/'result.json', {'qualified': True, 'selected_level': 4})
        with self.assertRaisesRegex(ValueError, 'changed'):
            lifecycle.verify_boundary(self.run, incident)

    def test_invalid_bootstrap_is_typed_integrity_incident_without_watchdog_loop(self):
        folder, bootstrap = self.regeneration_bootstrap()
        launch.write(folder/'result.json', {'qualified': False, 'selected_level': None})
        incident = repair.detect_failure(self.run)
        self.assertEqual(incident['kind'], 'comparison_boundary_integrity')
        self.assertEqual(incident['recovery'], 'needs_attention')
        self.assertIsNone(incident['checkpoint'])
        self.assertIn('verified completed unselected', incident['error'])
        service = self.run/'repair_service/frozen'; service.mkdir(parents=True)
        manifest = {'files': {}, 'policy': repair.POLICY}
        launch.write(service/'manifest.json', manifest)
        with patch.object(repair, 'repair_incident') as maintenance:
            repair.serve(self.run, service, once=True)
            repair.serve(self.run, service, once=True)
        maintenance.assert_not_called()
        results = list((self.run/'repairs').glob('*/result.json'))
        self.assertEqual(len(results), 1)
        self.assertEqual(lifecycle.read(self.run/'repair_status.json')['status'], 'needs_attention')

    def test_bootstrap_cannot_override_parent_or_use_unpinned_previous_request(self):
        folder, bootstrap = self.regeneration_bootstrap()
        original = lifecycle.read(bootstrap)
        invalid = [dict(original, parent_checkpoint=lifecycle.ref(self.run/'latest.pt')),
            dict(original, previous_request={'path': str(folder/'request.json'), 'sha256': 'wrong'}),
            dict(original, previous_request=None), dict(original, diagnosis_round=True),
            dict(original, kind='invented_bootstrap')]
        for payload in invalid:
            with self.subTest(payload=payload):
                launch.write(bootstrap, payload)
                incident = repair.detect_failure(self.run)
                self.assertEqual(incident['recovery'], 'needs_attention')

    def test_nested_bootstrap_is_rejected_before_executor_retry(self):
        folder, bootstrap = self.regeneration_bootstrap()
        second = self.run/'comparisons/nested_bootstrap/request.json'
        payload = lifecycle.read(bootstrap)
        payload['previous_request'] = lifecycle.ref(bootstrap)
        launch.write(second, payload)
        with self.assertRaisesRegex(ValueError, 'Nested regeneration bootstraps'):
            lifecycle.comparison_boundary(second, self.run)

    def test_repair_packet_contains_rejected_metadata_and_current_contract(self):
        folder, _ = self.comparison()
        feedback = self.run/'feedback/current'
        submission = feedback/'direct_submission'
        launch.write(submission/'packet.json', {'programs': {'place': {'program_hash': 'correct'}}})
        launch.write(submission/'response.schema.json', {'type': 'object'})
        launch.write(submission/'attempt_00/response.json', {'candidates': [{'level': 2,
            'submission': {'response': {'edits': [{'template_id': 'place', 'parent_program_hash': 'wrong',
                'operations': [{'path': '/outputs/score'}]}]}},
            'trial': {'changed_paths': ['place:/outputs/score']}}]})
        launch.write(submission/'attempt_00/rejected.json', {'error': 'Stale program hash'})
        state = lifecycle.read(self.run/'status.json'); state['active_feedback_dir'] = str(feedback)
        launch.write(self.run/'status.json', state)
        incident = lifecycle.detect(self.run)
        packet = repair.capture_packet(self.run, incident, ROOT/'runtime/source', [])
        contract = packet['read_only_contracts']
        self.assertEqual(contract['reward_submission']['parent_hash_by_template'], {'place': 'correct'})
        row = contract['rejected_reward_metadata'][0]['candidates'][0]
        self.assertEqual(row['edits'][0]['parent_program_hash'], 'wrong')
        self.assertEqual(row['changed_paths'], ['place:/outputs/score'])
        self.assertNotIn('candidate_programs', contract)
        self.assertLessEqual(max(len(v['text']) for v in packet['source_files'].values()), 40000)


if __name__ == '__main__':
    unittest.main()
