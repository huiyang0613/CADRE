"""CPU-only recovery contracts; synthetic files, no model or simulator calls."""
import copy
import io
import json
from contextlib import redirect_stderr
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

SOURCE = Path(__file__).resolve().parents[1] / "runtime" / "source"
sys.path.insert(0, str(SOURCE))
from cadre.framework import config, feedback, agent_feedback, train


class MethodPathTests(unittest.TestCase):
    def test_revision_metadata_stays_in_same_run(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(config, "ROOT", Path(tmp)):
            run = Path(tmp) / "runs/synthetic"
            target = run / "method_revisions/recovery_v1/method_manifest.json"
            cfg = {"agent_runtime": {"feedback_method_attempt": "recovery_v1",
                                       "method_manifest_path": str(target)}}
            self.assertEqual(config.method_artifact_path(cfg, run, "method_manifest_path", "method_manifest.json"), target)
            self.assertEqual(config.method_artifact_path({}, run, "method_manifest_path", "method_manifest.json"), run / "method_manifest.json")
            for bad in [run / "method_manifest.json", run.parent / "other/method_revisions/recovery_v1/method_manifest.json",
                        run / "method_revisions/other/method_manifest.json", target.parent / "wrong.json"]:
                cfg["agent_runtime"]["method_manifest_path"] = str(bad)
                with self.subTest(path=bad), self.assertRaises(ValueError):
                    config.method_artifact_path(cfg, run, "method_manifest_path", "method_manifest.json")

    def test_revision_symlink_rejected(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(config, "ROOT", Path(tmp)):
            run = Path(tmp) / "runs/synthetic"
            (run / "method_revisions").mkdir(parents=True)
            (run / "method_revisions/recovery_v1").symlink_to(Path(tmp), target_is_directory=True)
            cfg = {"agent_runtime": {"method_manifest_path": str(run / "method_revisions/recovery_v1/method_manifest.json")}}
            with self.assertRaises(ValueError):
                config.method_artifact_path(cfg, run, "method_manifest_path", "method_manifest.json")


class RNGTests(unittest.TestCase):
    def saved(self):
        states = [Mock(name="idle-device-0"), Mock(name="trained-device-1")]
        return {"update": 900, "config": {"device": "cuda:1"}, "torch_rng": Mock(name="cpu-state"), "cuda_rng": states}

    def test_trained_device_stream_restored_to_local_device(self):
        torch, saved = Mock(), self.saved()
        result = train.restore_checkpoint_rng(torch, {"device": "cuda:2"}, saved, 0)
        torch.set_rng_state.assert_called_once_with(saved["torch_rng"].cpu())
        torch.cuda.set_rng_state.assert_called_once_with(saved["cuda_rng"][1].cpu(), device="cuda:2")
        self.assertTrue(result["rank_specific_rng_recovered"])
        self.assertFalse(result["exact_distributed_continuation"])
        self.assertEqual(result["physics_resume"], "fresh_episodes")

    def test_other_rank_and_missing_stream_limits_explicit(self):
        torch, saved = Mock(), self.saved()
        result = train.restore_checkpoint_rng(torch, {"device": "cuda:2"}, saved, 1)
        self.assertTrue(result["local_cuda_rng_restored"])
        self.assertFalse(result["rank_specific_rng_recovered"])
        saved.pop("torch_rng"); saved["cuda_rng"] = []
        result = train.restore_checkpoint_rng(Mock(), {"device": "cuda:2"}, saved, 0)
        self.assertFalse(result["cpu_rng_restored"])
        self.assertFalse(result["local_cuda_rng_restored"])
        self.assertFalse(result["rank_specific_rng_recovered"])


class FeedbackRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.run = Path(self.tmp.name) / "same_run"
        self.base = self.run / "feedback/update_000900"
        self.destination = self.base / "method_attempts/context_budget_v1"
        self.cfg = {"agent_runtime": {"feedback_method_attempt": "context_budget_v1"},
            "_agent_diagnosis": {"request_id": "synthetic-request", "evidence_cutoff_update": 900}}
        self.report = {"update": 900, "diagnosis_completed": True,
            "diagnosis_request_id": "synthetic-request", "evidence_cutoff_update": 900, "status": "no_change"}

    def write(self, filename, value):
        filename.parent.mkdir(parents=True, exist_ok=True)
        filename.write_text(json.dumps(value, indent=4) + "\n")

    def test_completed_report_publishes_atomically_and_idempotently(self):
        with patch.object(feedback, "_run_feedback", return_value=self.report) as invoke, patch.object(agent_feedback, "export_trace"):
            result = feedback.run_feedback(self.cfg, self.run, 900)
            self.assertEqual(result["artifact_dir"], str(self.destination))
            self.assertEqual(config.read(self.base / "report.json"), config.read(self.destination / "report.json"))
            self.assertEqual(feedback.run_feedback(self.cfg, self.run, 900), result)
            invoke.assert_called_once()
            other = copy.deepcopy(self.cfg)
            other["agent_runtime"]["feedback_method_attempt"] = "different_revision"
            with self.assertRaises(ValueError):
                feedback.run_feedback(other, self.run, 900)

    def test_failure_and_incomplete_diagnosis_never_publish_canonical(self):
        with patch.object(feedback, "_run_feedback", side_effect=RuntimeError("synthetic failure")), patch.object(agent_feedback, "export_trace"):
            with self.assertRaises(RuntimeError):
                feedback.run_feedback(self.cfg, self.run, 900)
        self.assertFalse((self.base / "report.json").exists())
        for field, value in [("diagnosis_completed", False), ("diagnosis_request_id", "wrong"),
                             ("evidence_cutoff_update", 800), ("update", 800)]:
            report = {**self.report, field: value}
            with self.subTest(field=field), patch.object(feedback, "_run_feedback", return_value=report), patch.object(agent_feedback, "export_trace"):
                with self.assertRaises(ValueError):
                    feedback.run_feedback(self.cfg, self.run, 900)
            self.assertFalse((self.base / "report.json").exists())

    def test_export_failure_cannot_block_publication_or_rerun_completed_diagnosis(self):
        def fail_view(*args):
            self.assertTrue((self.base/'report.json').is_file())
            raise TypeError('synthetic export failure')
        with patch.object(feedback, '_run_feedback', return_value=self.report) as invoke, \
                patch.object(agent_feedback, '_export_trace', side_effect=fail_view), redirect_stderr(io.StringIO()):
            result = feedback.run_feedback(self.cfg, self.run, 900)
            self.assertEqual(feedback.run_feedback(self.cfg, self.run, 900), result)
            invoke.assert_called_once()
        self.assertEqual(config.read(self.base/'report.json'), config.read(self.destination/'report.json'))
        self.assertEqual(config.read(self.destination/'trace_export_status.json')['status'], 'failed')

    def test_export_failure_does_not_mask_core_or_memory_failure(self):
        self.destination.mkdir(parents=True)
        for source in ('core', 'memory'):
            with self.subTest(source=source), \
                    patch.object(feedback, '_run_feedback', side_effect=ValueError('invalid evidence')
                        if source == 'core' else None, return_value=self.report), \
                    patch.object(feedback, 'complete_memory_round', side_effect=ValueError('required memory corrupt')), \
                    patch.object(agent_feedback, '_export_trace', side_effect=TypeError('display bug')), \
                    redirect_stderr(io.StringIO()):
                with self.assertRaisesRegex(ValueError, 'invalid evidence' if source == 'core' else 'required memory corrupt'):
                    feedback.run_feedback(self.cfg, self.run, 900)
                if source == 'core':
                    self.assertFalse((self.base/'report.json').exists())

    def test_explicit_retrieval_copy_preserves_bytes_and_request(self):
        source = self.base / "retrieval_snapshot.json"
        self.write(source, {"request_id": "synthetic-request", "case_memory": [{"synthetic": True}], "trial_review": None})
        self.write(self.base / "agent_context.json", {"diagnosis_request": {"request_id": "synthetic-request"}})
        before = source.read_bytes()
        feedback.recover_retrieval_snapshot(self.cfg, self.run, 900, self.destination)
        self.assertEqual(before, (self.destination / "retrieval_snapshot.json").read_bytes())
        self.assertEqual(before, source.read_bytes())
        feedback.recover_retrieval_snapshot(self.cfg, self.run, 900, self.destination)
        receipt = config.read(self.destination / "retrieval_recovery.json")
        self.assertEqual(receipt["source"]["sha256"], receipt["destination"]["sha256"])
        self.assertFalse(receipt["automatic_history_discovery"])
        self.cfg["_agent_diagnosis"]["request_id"] = "other-request"
        with self.assertRaises(ValueError):
            feedback.recover_retrieval_snapshot(self.cfg, self.run, 900, self.destination)

    def test_retrieval_never_searches_other_rounds_or_runs(self):
        elsewhere = self.run / "feedback/update_000800/retrieval_snapshot.json"
        self.write(elsewhere, {"request_id": "synthetic-request"})
        feedback.recover_retrieval_snapshot(self.cfg, self.run, 900, self.destination)
        self.assertFalse(self.destination.exists())
        with self.assertRaises(ValueError):
            feedback.recover_retrieval_snapshot(self.cfg, self.run, 900, self.run / "other_destination")

    def test_method_revision_has_distinct_memory_event_keys(self):
        self.assertEqual(feedback.memory_event_key({}, "900:observation"), "900:observation")
        self.assertEqual(feedback.memory_event_key(self.cfg, "900:observation"), "method:context_budget_v1:900:observation")


if __name__ == "__main__":
    unittest.main()
