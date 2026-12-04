"""Synthetic nested-trial provenance; uses the project CPU Python environment."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

SOURCE = Path(__file__).resolve().parents[1] / "runtime" / "source"
sys.path.insert(0, str(SOURCE))
from cadre.framework import constraint_search as search
from cadre.framework.config import digest


class TrialArtifactRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.run = Path(self.tmp.name) / "same_run"
        self.canonical = self.run / "feedback/update_000900/report.json"
        self.artifacts = self.canonical.parent / "method_attempts/context_budget_v1"
        self.descriptors = {"synthetic/task": {"stages": []}}
        self.previous = {"update": 900, "status": "accepted_for_trial", "trial_id": "synthetic-trial",
            "parent_descriptor_hash": "R0", "descriptor_hash": digest(self.descriptors),
            "case_ids": ["case-a"], "artifact_dir": str(self.artifacts)}
        self.write(self.canonical, self.previous)
        self.write(self.artifacts / "report.json", self.previous)
        self.write(self.artifacts / "packet.json", {"learning_history": [{"update": 900,
            "tasks": [{"task_id": "synthetic/task", "native_success_rate": 0., "episode_count": 10}]}]})
        self.write(self.artifacts / "cases.json", {"case-a": {"case_id": "case-a", "task_id": "synthetic/task",
            "stage_id": "stage_01", "template_id": "synthetic-template"}})
        self.write(self.artifacts / "parent_descriptors.json", {"synthetic-parent": True})

    def write(self, filename, value):
        filename.parent.mkdir(parents=True, exist_ok=True)
        filename.write_text(json.dumps(value))

    def test_review_reads_nested_packet_cases_and_parent_but_keeps_canonical_link(self):
        with patch.object(search.protocol, "programs", return_value={"programs": "synthetic"}) as programs:
            result = search.review_trial(self.run, self.run / "feedback/update_001400", 1400,
                self.descriptors, [{"update": 1400, "tasks": [{"task_id": "synthetic/task",
                    "native_success_rate": .4, "episode_count": 10}]}])
        programs.assert_called_once_with({"synthetic-parent": True})
        self.assertEqual(result["source_report"], str(self.canonical))
        self.assertEqual(result["source_artifact_dir"], str(self.artifacts))
        self.assertEqual(result["prior_cases"][0]["case_id"], "case-a")
        self.assertEqual(result["tasks"][0]["last_native_delta"], .4)

    def test_other_round_other_run_and_changed_nested_report_rejected(self):
        for target in [self.run / "feedback/update_000800/method_attempts/context_budget_v1",
                       self.run.parent / "another_run/feedback/update_000900/method_attempts/context_budget_v1"]:
            report = {**self.previous, "artifact_dir": str(target)}
            with self.subTest(target=target), self.assertRaises(ValueError):
                search.trial_artifact_directory(self.run, self.canonical, report)
        self.write(self.artifacts / "report.json", {**self.previous, "trial_id": "changed"})
        with self.assertRaises(ValueError):
            search.trial_artifact_directory(self.run, self.canonical, self.previous)

    def test_same_round_artifacts_without_directory_are_supported(self):
        report = copy.deepcopy(self.previous)
        report.pop("artifact_dir")
        self.assertEqual(search.trial_artifact_directory(self.run, self.canonical, report), self.canonical.parent)


if __name__ == "__main__":
    unittest.main()
