"""Fault injection for repair detection, scope, lineage and automatic resume."""
import copy
import json
from pathlib import Path
import sys
import subprocess
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tools'))
sys.path.insert(0, str(ROOT/'runtime/source'))
import auto_repair as repair
import launch_training as launch
from cadre.framework.branch_trials import learning_identity
from cadre.framework.feedback_errors import (FeedbackImplementationError, FeedbackIntegrityError,
    FeedbackPendingActionError, publish_failure_route, record_candidate_incident)


class RepairTests(unittest.TestCase):
    def test_comparison_adapter_cannot_change_parallel_dispatch_or_trial_budgets(self):
        source = ROOT/'runtime/source/cadre/framework/branch_trials.py'
        with tempfile.TemporaryDirectory() as folder:
            adapter = Path(folder)/'branch_trials.py'
            original = source.read_text()
            for name, signature in (('execute', 'def execute(root, config_path=None):'),
                                    ('prepare_branch', 'def prepare_branch(cfg, request, candidate, folder, cap_update):')):
                adapter.write_text(original.replace(signature, signature + '\n    raise RuntimeError("changed schedule")', 1))
                with self.subTest(function=name), self.assertRaisesRegex(ValueError, name):
                    repair.verify_comparison_adapter(source, adapter)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.run = Path(self.tmp.name)/'run'; self.run.mkdir()
        repair.write(self.run/'config.json', {'output': str(self.run)})

    def failure(self):
        repair.write(self.run/'status.json', {'status': 'failed'})
        state = {'diagnosis_status': 'failed',
            'last_review_update': 900, 'diagnosis_request_id': 'request',
            'diagnosis_request': {'attempts': 1},
            'scheduler_events': [{'event': 'diagnosis_failed', 'error': 'Confirmed implementation failure'}]}
        repair.write(self.run/'curriculum/state.json', state)
        (self.run/'latest.pt').write_bytes(b'durable boundary checkpoint')
        publish_failure_route({}, self.run, SimpleNamespace(state=state), 900,
                              FeedbackImplementationError('Confirmed implementation failure'))
        return repair.detect_failure(self.run)

    def test_confirmed_defect_detected_but_user_stop_and_inflight_retry_ignored(self):
        incident = self.failure()
        self.assertEqual(incident['update'], 900)
        self.assertEqual(incident['recovery'], 'repair')
        repair.write(self.run/'status.json', {'status': 'stopped_by_user'})
        self.assertIsNone(repair.detect_failure(self.run))
        repair.write(self.run/'status.json', {'status': 'feedback'})
        state = repair.read(self.run/'curriculum/state.json'); state['diagnosis_status'] = 'running'
        state['diagnosis_request']['attempts'] += 1
        repair.write(self.run/'curriculum/state.json', state)
        repair.write(self.run/'feedback/update_000900/attempt_00/rejected.json', {'error': 'Retryable response'})
        self.assertIsNone(repair.detect_failure(self.run))

    def test_protected_source_checks_and_path_traversal_cannot_be_patched(self):
        source = self.run/'source'; file = source/'cadre/framework/context_transport.py'
        file.parent.mkdir(parents=True)
        text = 'def validate(x):\n    assert x\n\ndef pack(x):\n    return str(x)\n'
        file.write_text(text)
        for edit in [dict(path='../outside.py', old='x', new='y'),
                     dict(path='cadre/framework/context_transport.py', old='assert x', new='assert True')]:
            with self.assertRaises(ValueError): repair.apply_edits(source, [edit], repair.POLICY)
        self.assertEqual(file.read_text(), text)
        delta = repair.apply_edits(source, [dict(path='cadre/framework/context_transport.py',
            old='return str(x)', new='return repr(x)')], repair.POLICY)
        self.assertEqual(len(delta), 1)
        file.unlink(); file.symlink_to(self.run/'config.json')
        with self.assertRaises(ValueError): repair.apply_edits(source, [dict(
            path='cadre/framework/context_transport.py', old='output', new='changed')], repair.POLICY)

    def test_summary_failure_supplies_editable_consumer_and_read_only_producer(self):
        source = self.run/'source'
        consumer = source/'cadre/framework/feedback_summary.py'
        consumer.parent.mkdir(parents=True)
        consumer.write_text('def weights(objective):\n    return list(objective.get("weights"))\n')
        producer = source/'cadre/framework/curriculum.py'
        producer.write_text('def feedback_context():\n    return {"weights": None}\n')
        repair.write(self.run/'status.json', {'error': {'traceback':
            'File "'+str(consumer)+'", line 2, in weights\nTypeError: NoneType is not iterable'}})
        incident = {'feedback_directory': str(self.run/'feedback/update_001900')}
        packet = repair.capture_packet(self.run, incident, source, [])
        self.assertIn('cadre/framework/feedback_summary.py', packet['source_files'])
        self.assertIn('cadre/framework/feedback_summary.py', packet['allowed_paths'])
        contract = packet['read_only_contracts']['curriculum.feedback_context']
        self.assertFalse(contract['editable'])
        self.assertIn('"weights": None', contract['text'])
        self.assertNotIn('cadre/framework/curriculum.py', packet['allowed_paths'])
        # A launcher may record a string instead of a traceback object.
        # In that case the run log still identifies the failing module.
        (self.run/'launcher.log').write_text('File "'+str(consumer)+'", line 2')
        repair.write(self.run/'status.json', {'error': 'worker exited'})
        fallback = repair.capture_packet(self.run, incident, source, [])
        self.assertIn('cadre/framework/feedback_summary.py', fallback['source_files'])
        edits = [{'path': 'cadre/framework/feedback_summary.py',
            'old': 'list(objective.get("weights"))', 'new': 'list(objective.get("weights") or [])'}]
        repair.apply_edits(source, edits, repair.POLICY)
        self.assertIn('or []', consumer.read_text())

    def test_temporal_failure_supplies_read_only_course_context_contract(self):
        source = self.run/'source'
        consumer = source/'cadre/framework/temporal_evidence.py'
        consumer.parent.mkdir(parents=True)
        consumer.write_text('def load_history():\n    return []\n')
        producer = source/'cadre/framework/curriculum.py'
        producer.write_text('def feedback_context():\n    return {"course_index": 3, "schedule_position": 4}\n')
        repair.write(self.run/'status.json', {'error': {'traceback':
            'File "'+str(consumer)+'", line 2, in load_history'}})
        packet = repair.capture_packet(self.run,
            {'feedback_directory': str(self.run/'feedback/update_004400')}, source, [])
        contract = packet['read_only_contracts']['curriculum.feedback_context']
        self.assertIn('"schedule_position": 4', contract['text'])
        self.assertFalse(contract['editable'])
        self.assertNotIn('cadre/framework/curriculum.py', packet['allowed_paths'])

    def test_replacement_startup_cannot_retrigger_the_old_failure(self):
        self.failure()
        repair.write(self.run/'repairs/previous/result.json', {'status': 'resume_launched',
            'update': 900, 'diagnosis_attempt': 1})
        state = repair.read(self.run/'curriculum/state.json')
        state['diagnosis_request'] = {'attempts': 1}
        repair.write(self.run/'curriculum/state.json', state)
        self.assertIsNone(repair.detect_failure(self.run))
        state['diagnosis_request']['attempts'] = 2
        repair.write(self.run/'curriculum/state.json', state)
        publish_failure_route({}, self.run, SimpleNamespace(state=state), 900,
                              FeedbackImplementationError('Confirmed implementation failure'))
        self.assertIsNotNone(repair.detect_failure(self.run))

    def test_deferred_availability_never_invokes_repair_or_stops_worker(self):
        self.failure()
        (self.run/'feedback/update_000900/failure_route.json').unlink()
        repair.write(self.run/'status.json', {'status': 'running', 'feedback_health': 'deferred'})
        repair.write(self.run/'feedback/update_000900/deferred.json', {'kind': 'provider_attempts_exhausted'})
        self.assertIsNone(repair.detect_failure(self.run))

    def test_ready_receipt_follows_checkpoint_and_matches_its_bytes(self):
        self.failure()
        (self.run/'feedback/update_000900/failure_route.json').unlink()
        repair.write(self.run/'status.json', {'status': 'feedback'})
        self.assertIsNone(repair.detect_failure(self.run))
        state = repair.read(self.run/'curriculum/state.json')
        (self.run/'latest.pt').unlink()
        with self.assertRaisesRegex(ValueError, 'checkpoint'):
            publish_failure_route({}, self.run, SimpleNamespace(state=state), 900,
                                  FeedbackImplementationError('Bug'))
        self.assertFalse((self.run/'feedback/update_000900/failure_route.json').exists())
        self.failure()
        (self.run/'latest.pt').write_bytes(b'changed checkpoint')
        incident = repair.detect_failure(self.run)
        self.assertEqual(incident['category'], 'integrity')
        self.assertEqual(incident['recovery'], 'needs_attention')

    def test_pending_profile_action_does_not_trigger_maintenance(self):
        self.failure()
        state = repair.read(self.run/'curriculum/state.json')
        publish_failure_route({}, self.run, SimpleNamespace(state=state), 900,
            FeedbackPendingActionError('Need a versioned sensor interface', action={'kind': 'profile_revision'}))
        self.assertIsNone(repair.detect_failure(self.run))

    def test_committed_decision_finalization_cannot_be_retried_under_new_method_attempt(self):
        self.failure()
        state = repair.read(self.run/'curriculum/state.json')
        for finalized in ('canonical_report', 'completed_scheduler'):
            with self.subTest(finalized=finalized):
                canonical = self.run/'feedback/update_000900/report.json'
                if finalized == 'canonical_report':
                    repair.write(canonical, {'diagnosis_completed': True, 'artifact_dir': 'original_attempt'})
                else:
                    canonical.unlink()
                    state['diagnosis_status'] = 'completed'
                    repair.write(self.run/'curriculum/state.json', state)
                route = publish_failure_route({}, self.run, SimpleNamespace(state=state), 900,
                    FeedbackImplementationError('Memory/trace finalization failed'))
                self.assertEqual(route['recovery'], 'needs_attention')
                self.assertIn('explicit lineage recovery', route['reason'])
                self.assertEqual(repair.detect_failure(self.run)['recovery'], 'needs_attention')

    def test_candidate_defect_is_recorded_independently_before_durable_handoff(self):
        cfg = {'_agent_diagnosis': {'request_id': 'request', 'attempts': 1}}
        error = FeedbackImplementationError('Advertised interface field is unavailable')
        first = record_candidate_incident(cfg, self.run, 900, 'L4', error)
        again = record_candidate_incident(cfg, self.run, 900, 'L4', error)
        self.assertEqual(first, again)
        self.assertEqual(error.incident_id, first['id'])
        self.assertIsNone(repair.detect_failure(self.run))
        self.failure()
        state = repair.read(self.run/'curriculum/state.json')
        publish_failure_route(cfg, self.run, SimpleNamespace(state=state), 900, error)
        repair.write(self.run/'feedback/update_000900/report.json', {'diagnosis_completed': True})
        incident = repair.detect_failure(self.run)
        self.assertEqual(incident['candidate_incident_id'], first['id'])
        self.assertEqual(incident['recovery'], 'repair')

    def test_candidate_attempt_uses_scheduler_metadata_not_stable_prompt_context(self):
        cfg = {'_agent_diagnosis': {'request_id': 'request'}, '_agent_diagnosis_attempt': 3}
        receipt = record_candidate_incident(cfg, self.run, 900, 'L4', FeedbackImplementationError('Interface defect'))
        self.assertEqual(receipt['diagnosis_attempt'], 3)

    def test_integrity_and_malformed_receipts_never_call_repair_agent(self):
        self.failure()
        service = self.run/'repair_service/v1'; service.mkdir(parents=True)
        repair.write(service/'manifest.json', {'files': {}, 'policy': repair.POLICY})
        state = repair.read(self.run/'curriculum/state.json')
        publish_failure_route({}, self.run, SimpleNamespace(state=state), 900,
                              FeedbackIntegrityError('Evidence hash changed'))
        with patch.object(repair, 'repair_incident') as invoke:
            repair.serve(self.run, service, once=True)
            self.assertFalse(invoke.called)
        self.assertEqual(repair.read(self.run/'repair_status.json')['status'], 'needs_attention')
        (self.run/'feedback/update_000900/failure_route.json').write_text('{broken')
        self.assertEqual(repair.detect_failure(self.run)['category'], 'integrity')

    def test_stop_sentinel_blocks_detection_and_resume(self):
        self.failure()
        (self.run/'repair_service').mkdir()
        (self.run/'repair_service/STOP').write_text('User stopped training')
        self.assertIsNone(repair.detect_failure(self.run))
        with patch.object(repair.subprocess, 'Popen') as popen:
            with self.assertRaisesRegex(RuntimeError, 'stopped by user'):
                repair.launch_resume(self.run, self.run/'revision', self.run/'latest.pt')
            self.assertFalse(popen.called)

    def test_boundary_reverified_before_model_and_never_rewinds_new_checkpoint(self):
        import torch
        cfg = {'eval_every': 100}
        repair.write(self.run/'config.json', cfg)
        state = {'diagnosis_status': 'failed', 'diagnosis_request_id': 'request',
            'diagnosis_request': {'attempts': 1}, 'last_review_update': 900,
            'last_boundary_completed_update': 800}
        saved = {'update': 900, 'config': cfg, 'agent': {'w': torch.tensor([1.])},
            'optimizer': {'momentum': torch.tensor([.3])}, 'descriptors': {'R': 0},
            'curriculum': state}
        torch.save(saved, self.run/'latest.pt')
        repair.write(self.run/'status.json', {'status': 'repair_pending'})
        repair.write(self.run/'curriculum/state.json', state)
        publish_failure_route(cfg, self.run, SimpleNamespace(state=state), 900,
                              FeedbackImplementationError('Confirmed implementation defect'))
        incident = repair.detect_failure(self.run)
        self.assertEqual(repair.verify_incident_boundary(self.run, incident), cfg)
        saved['update'] = 1000
        torch.save(saved, self.run/'latest.pt')
        with self.assertRaisesRegex(ValueError, 'changed before repair'):
            repair.verify_incident_boundary(self.run, incident)

    def test_live_learner_lock_is_not_forcefully_interrupted(self):
        import fcntl
        incident = self.failure()
        folder = self.run/'repairs'/incident['id']
        with (self.run/'supervisor.lock').open('a') as held:
            fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with patch.object(repair.time, 'monotonic', side_effect=[0., 0., 46.]), \
                    patch.object(repair.time, 'sleep'), patch.object(repair.os, 'kill') as kill, \
                    patch.object(repair.os, 'killpg') as killpg:
                with self.assertRaisesRegex(RuntimeError, 'will not interrupt a live learner'):
                    repair.stop_for_repair(self.run, incident, folder)
                self.assertFalse(kill.called)
                self.assertFalse(killpg.called)

    def test_launch_failure_after_lock_release_never_enters_another_repair_attempt(self):
        incident = self.failure()
        cfg = {'agent_runtime': {'source_root': str(self.run/'source')}}
        revision = self.run/'revision'; revision.mkdir()
        with patch.object(repair, 'stop_for_repair'), \
                patch.object(repair, 'verify_incident_boundary', return_value=cfg), \
                patch.object(repair, 'capture_packet', return_value={}), \
                patch.object(repair, 'model_call', return_value={'action': 'retry'}) as model, \
                patch.object(repair, 'isolated_checks', return_value=(self.run/'source', [])), \
                patch.object(repair, 'freeze_repair', return_value=(revision, self.run/'latest.pt')), \
                patch.object(repair, 'launch_resume', side_effect=repair.RepairLaunchError('receipt failed', 777)) as resume:
            result = repair.repair_incident(self.run, self.run/'service', incident, repair.POLICY)
        self.assertEqual(model.call_count, 1)
        self.assertEqual(resume.call_count, 1)
        self.assertEqual(result['status'], 'needs_attention')
        self.assertEqual(result['supervisor_pid'], 777)
        self.assertTrue(result['child_may_be_running'])
        self.assertFalse(result['automatic_retry_allowed'])

    def test_launch_receipt_failure_preserves_possible_child_identity(self):
        revision = self.run/'revision'; revision.mkdir()
        with patch.object(repair.subprocess, 'Popen', return_value=SimpleNamespace(pid=777)), \
                patch.object(repair, 'write', side_effect=OSError('receipt unavailable')):
            with self.assertRaises(repair.RepairLaunchError) as caught:
                repair.launch_resume(self.run, revision, self.run/'latest.pt')
        self.assertEqual(caught.exception.supervisor_pid, 777)

    def test_reopen_boundary_preserves_policy_optimizer_counters_and_trial_deadline(self):
        import torch
        cfg = {'eval_every': 100}
        saved = {'update': 900, 'config': cfg, 'agent': {'w': torch.tensor([1.])},
            'optimizer': {'momentum': torch.tensor([.3])}, 'descriptors': {'R': 0},
            'curriculum': {'last_review_update': 900, 'diagnosis_request_id': 'request',
                'last_boundary_completed_update': 900, 'no_promotion_count': 5,
                'pass_streak': 1, 'evaluation_ledger': ['observed900'], 'trial': {'deadline': 1400}}}
        output = repair.prepare_checkpoint(saved, cfg, {'update': 900, 'request_id': 'request'})
        self.assertEqual(learning_identity(saved), learning_identity(output))
        self.assertEqual(repair.learning_identity(saved), learning_identity(saved))
        self.assertEqual(output['curriculum']['last_boundary_completed_update'], 800)
        for key in ('no_promotion_count', 'pass_streak', 'evaluation_ledger', 'trial'):
            self.assertEqual(output['curriculum'][key], saved['curriculum'][key])
        self.assertEqual(saved['curriculum']['last_boundary_completed_update'], 900)
        with self.assertRaises(ValueError): repair.prepare_checkpoint(saved, cfg, {'update': 1000, 'request_id': 'request'})

    def test_fresh_isolated_watchdog_verifies_checkpoint_without_framework_imports(self):
        import torch
        cfg = {'eval_every': 100}
        repair.write(self.run/'config.json', cfg)
        state = {'diagnosis_status': 'failed', 'diagnosis_request_id': 'request',
            'diagnosis_request': {'attempts': 1}, 'last_review_update': 900,
            'last_boundary_completed_update': 800}
        torch.save({'update': 900, 'config': cfg, 'curriculum': state,
            'agent': {'w': torch.tensor([1.])}, 'optimizer': {}, 'descriptors': {}}, self.run/'latest.pt')
        repair.write(self.run/'curriculum/state.json', state)
        repair.write(self.run/'status.json', {'status': 'repair_pending'})
        publish_failure_route(cfg, self.run, SimpleNamespace(state=state), 900,
                              FeedbackImplementationError('Confirmed defect'))
        script = '''
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import auto_repair as repair
run = Path(sys.argv[2])
assert not any(name.startswith('cadre.framework') for name in sys.modules)
incident = repair.detect_failure(run)
repair.verify_incident_boundary(run, incident)
assert not any(name.startswith('cadre.framework') for name in sys.modules)
print('isolated checkpoint verification passed')
'''
        result = subprocess.run([sys.executable, '-I', '-B', '-c', script,
            str(ROOT/'tools'), str(self.run)], cwd=self.run, capture_output=True, text=True, timeout=45)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('isolated checkpoint verification passed', result.stdout)

    def test_committed_comparison_resume_uses_same_repaired_method(self):
        revision = self.run/'method_revisions/repair_v1'
        repair.write(revision/'config.json', {'test': 'repair'})
        checkpoint = self.run/'comparisons/update_000900/continuation.pt'
        checkpoint.parent.mkdir(parents=True); checkpoint.write_bytes(b'policy+optimizer')
        repair.write(checkpoint.parent/'commit.json', {'checkpoint': {'path': str(checkpoint), 'sha256': repair.sha(checkpoint)}})
        repair.write(checkpoint.parent/'request.json', {'config': {'path': str(revision/'config.json'), 'sha256': repair.sha(revision/'config.json')}})
        recovery = {'checkpoint': {'path': str(revision/'parent_checkpoint.pt'), 'sha256': 'unused'}}
        launch.validate_revision_resume(self.run, revision, checkpoint, recovery)
        checkpoint.write_bytes(b'changed')
        with self.assertRaises(ValueError): launch.validate_revision_resume(self.run, revision, checkpoint, recovery)

    def test_supervisor_preserves_classified_terminal_status_and_user_stop_wins(self):
        for status in ('repair_pending', 'needs_action', 'needs_attention'):
            with self.subTest(status=status):
                self.assertEqual(launch.terminal_status(status, 1, False), status)
                self.assertEqual(launch.terminal_status(status, 1, True), 'stopped_by_user')
        self.assertEqual(launch.terminal_status('running', 1, False), 'failed')

    def test_watchdog_invokes_repair_once_and_deduplicates_completed_incident(self):
        incident = self.failure(); service = self.run/'repair_service/v1'; service.mkdir(parents=True)
        repair.write(service/'manifest.json', {'files': {}, 'policy': repair.POLICY})
        def recovered(run, service, item, policy):
            repair.write(run/'repairs'/item['id']/'result.json', {'status': 'needs_attention'})
        with patch.object(repair, 'repair_incident', side_effect=recovered) as invoke:
            repair.serve(self.run, service, once=True)
            repair.serve(self.run, service, once=True)
            self.assertEqual(invoke.call_count, 1)
        self.assertEqual(repair.read(self.run/'repair_service/heartbeat.json')['last_incident'], incident['id'])


if __name__ == '__main__': unittest.main()
