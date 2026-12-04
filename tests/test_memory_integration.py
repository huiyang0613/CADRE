"""Explicit same-run completed feedback import; no model or historical run access."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "runtime/source"))
from cadre.framework import feedback


class CompletedMemoryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.run = Path(self.tmp.name) / "same_run"
        self.canonical = self.run / "feedback/update_000900/report.json"
        self.artifacts = self.canonical.parent / "method_attempts/context_budget_v1"
        self.report = {"update": 900, "diagnosis_completed": True, "diagnosis_request_id": "request900",
            "status": "no_change", "decision": "keep", "method_hash": "parent-method", "trial_id": None,
            "descriptor_hash": "R0", "parent_descriptor_hash": "R0", "case_ids": ["case-a"],
            "artifact_dir": str(self.artifacts)}
        self.case = {"case_id": "case-a", "task_id": "task", "stage_id": "stage_01", "template_id": "template",
            "blocked": False, "evidence_refs": ["900:step20"], "explanation": "Synthetic prior experience"}
        self.revision = {"case_id": "case-a", "decision": "keep", "reason": "Synthetic keep rationale", "future_check": "Compare fixed physical progress"}
        self.write(self.canonical, self.report); self.write(self.artifacts / "report.json", self.report)
        self.write(self.artifacts / "cases.json", {"case-a": self.case})
        self.write(self.artifacts / "direct_submission/response.json", {"summary": "Synthetic outcome", "case_revisions": [self.revision]})
        self.ref = {"path": str(self.canonical), "sha256": hashlib.sha256(self.canonical.read_bytes()).hexdigest(), "registry_hash": "parent-method"}
        self.cfg = {"agent_runtime": {"memory": {"allowed_parent_registry_hashes": ["parent-method"], "compatibility_reports": [self.ref]}}}

    def write(self, filename, value):
        filename.parent.mkdir(parents=True, exist_ok=True); filename.write_text(json.dumps(value))

    def test_explicit_keep_import_retains_full_cases_and_revisions(self):
        issue = {"case_id": "earlier-case", "resolution": "unresolved",
            "criterion_comparison": "Synthetic original criterion remains unmet", "evidence_refs": ["900:step20"]}
        self.write(self.artifacts / "temporal_review.json", {"reviews": [{"task_id": "task",
            "diagnosis": {"prior_issue_reviews": [issue]}}]})
        memory = Mock()
        feedback.import_compatible_feedback(self.cfg, self.run, memory)
        memory.record.assert_called_once()
        key, payload = memory.record.call_args.args
        self.assertEqual(key, "completed_feedback:" + self.ref["sha256"])
        self.assertEqual(payload["kind"], "completed_feedback")
        self.assertEqual(payload["decision"], "keep")
        self.assertEqual(payload["cases"], {"case-a": self.case})
        self.assertEqual(payload["case_revisions"], [self.revision])
        self.assertEqual(payload["prior_issue_reviews"], [{**issue, "task_id": "task"}])
        self.assertIn("temporal_review.json", payload["artifact_refs"])
        self.assertEqual(payload["source_tasks"], ["task"])
        self.assertFalse(payload["online_learning_validated"])

    def assert_reimport(self):
        from cadre.framework.agent_memory import AgentMemory
        payload = feedback.completed_feedback_payload(self.run, self.canonical)
        # Seed a payload without the escalation fields before re-importing it
        # through the adapter. Adding absent keys, even nulls, must collide here.
        stored = {key:value for key, value in payload.items()
                  if key not in {"feedback_escalation", "escalation_plan"}}
        memory = AgentMemory(self.run / "memory", run_root=self.run, registry_hash="new-method",
            allowed_parent_registry_hashes=[self.report["method_hash"]])
        event_key = "completed_feedback:" + self.ref["sha256"]
        event = memory.record(event_key, stored)
        files = {p:p.read_bytes() for p in (self.run / "memory/events").glob("*.json")}
        self.assertEqual(len(files), 1)
        for _ in range(2):
            receipt = feedback.import_compatible_feedback(self.cfg, self.run, memory)
            self.assertEqual(receipt["imports"][0]["event_key"], event_key)
        self.assertEqual(files, {p:p.read_bytes() for p in (self.run / "memory/events").glob("*.json")})
        self.assertEqual(memory.record(event_key, stored), event)
        self.assertEqual(payload, stored)
        return payload

    def test_completed_import_is_idempotent_without_added_null_fields(self):
        self.assert_reimport()

    def test_public_1400_case_fixture_reimports_without_changing_existing_event(self):
        # Reconstruct temporary report artifacts from the captured public case
        # fixture; do not access or modify the original run or its raw events.
        summary = json.loads((ROOT / "tests/fixtures/memory_completed_1400.json").read_text())["v1_summary"]
        self.canonical = self.run / "feedback/update_001400/report.json"
        self.artifacts = self.canonical.parent / "method_attempts/memory_context_v1"
        fields = ("update", "status", "decision", "descriptor_hash", "parent_descriptor_hash",
                  "trial_id", "trial_spec", "trial_status", "trial_review", "activation_status",
                  "admission_status", "prior_trial_review_completed", "online_learning_validated")
        self.report = {key:summary[key] for key in fields}
        self.report.update(diagnosis_completed=True, diagnosis_request_id="fixture-request-1400",
            method_hash=summary["registry_hash"], artifact_dir=str(self.artifacts),
            case_ids=[case["case_id"] for case in summary["cases"]])
        cases = {case["case_id"]:{key:value for key,value in case.items() if key != "revision"}
                 for case in summary["cases"]}
        revisions = [case["revision"] for case in summary["cases"]]
        self.write(self.canonical, self.report); self.write(self.artifacts / "report.json", self.report)
        self.write(self.artifacts / "cases.json", cases)
        self.write(self.artifacts / "direct_submission/response.json",
            {"summary":summary["summary"], "case_revisions":revisions})
        self.write(self.artifacts / "agent_context.json", {"current_course":summary["current_course"]})
        self.write(self.artifacts / "temporal_review.json", {"reviews":[{"task_id":task,
            "diagnosis":{"prior_issue_reviews":[issue for issue in summary["prior_issue_reviews"]
                if issue["task_id"] == task]}} for task in summary["source_tasks"]]})
        self.ref = {"path":str(self.canonical), "sha256":hashlib.sha256(self.canonical.read_bytes()).hexdigest(),
            "registry_hash":summary["registry_hash"]}
        self.cfg["agent_runtime"]["memory"].update(allowed_parent_registry_hashes=[summary["registry_hash"]],
            compatibility_reports=[self.ref])
        payload = self.assert_reimport()
        self.assertEqual(len(payload["cases"]), 4)
        self.assertEqual(payload["cases"], cases)
        self.assertEqual(payload["case_revisions"], revisions)
        self.assertEqual(payload["prior_issue_reviews"], summary["prior_issue_reviews"])

    def test_present_escalation_fields_are_preserved_including_explicit_null(self):
        for value in (None, {"active":True, "level":1}):
            with self.subTest(value=value):
                report = {**self.report, "feedback_escalation":value,
                          "escalation_plan":{"action":"propose_bounded_trial"}}
                self.write(self.canonical, report); self.write(self.artifacts / "report.json", report)
                payload = feedback.completed_feedback_payload(self.run, self.canonical)
                self.assertIn("feedback_escalation", payload)
                self.assertEqual(payload["feedback_escalation"], value)
                self.assertEqual(payload["escalation_plan"], report["escalation_plan"])

    def test_no_automatic_report_discovery(self):
        cfg = copy.deepcopy(self.cfg); cfg["agent_runtime"]["memory"]["compatibility_reports"] = []
        memory = Mock()
        feedback.import_compatible_feedback(cfg, self.run, memory)
        memory.record.assert_not_called()

    def test_wrong_hash_unapproved_method_or_other_run_rejected(self):
        for change in ("hash", "method", "other_run"):
            cfg = copy.deepcopy(self.cfg)
            if change == "hash": cfg["agent_runtime"]["memory"]["compatibility_reports"][0]["sha256"] = "wrong"
            if change == "method": cfg["agent_runtime"]["memory"]["allowed_parent_registry_hashes"] = []
            with self.subTest(change=change), self.assertRaises(ValueError):
                feedback.import_compatible_feedback(cfg, self.run if change != "other_run" else self.run.parent / "other", Mock())

    def test_changed_nested_completed_report_rejected(self):
        self.write(self.artifacts / "report.json", {**self.report, "decision": "edit"})
        with self.assertRaises(ValueError): feedback.import_compatible_feedback(self.cfg, self.run, Mock())

    def test_maintenance_is_executor_owned_and_retry_idempotent(self):
        cfg = copy.deepcopy(self.cfg); cfg["agent_runtime"]["memory"]["maintenance_enabled"] = True
        memory = Mock(); memory.maintain.return_value = {"mode": "synthetic", "raw_events_deleted": 0}
        first = feedback.maintain_memory(cfg, memory, self.artifacts, "before")
        self.assertEqual(first, feedback.maintain_memory(cfg, memory, self.artifacts, "before"))
        memory.maintain.assert_called_once()

    def test_indexed_context_selects_prior_keep_despite_current_evaluation_events(self):
        from cadre.framework.agent_memory import AgentMemory, reference_token_count, validate_context
        memory = AgentMemory(self.run / "memory", run_root=self.run, registry_hash="new-method",
            allowed_parent_registry_hashes=["parent-method"])
        feedback.import_compatible_feedback(self.cfg, self.run, memory)
        for kind in ("observation", "regression"):
            memory.record("1400:" + kind, {"kind": kind, "status": "observed", "source_tasks": ["task"],
                "registry_hash": "new-method", "case_ids": ["template"], "update": 1400})
        contexts = feedback.retrieve_memory_context(memory, {"task": {"stages": []}}, 8000)
        context = contexts["task"]
        validate_context(context)
        self.assertLessEqual(reference_token_count(contexts), 8000)
        self.assertEqual(context["entries"][0]["update"], 900)
        self.assertEqual(context["entries"][0]["decision"], "keep")
        self.assertEqual(context["entries"][0]["cases"][0]["revision"], self.revision)
        self.assertEqual(context["coverage"]["included_rounds"], 1)
        # The case view remains available to criterion-specific validators.
        related = memory.related(["template"], source_tasks=["task"], registry_hash="new-method")
        self.assertTrue(any(x["kind"] == "completed_feedback" for x in related))

    def test_task_context_allocator_uses_one_aggregate_budget(self):
        from cadre.framework.agent_memory import AgentMemory, reference_token_count
        memory = AgentMemory(self.run / "memory", run_root=self.run, registry_hash="new-method")
        contexts = feedback.retrieve_memory_context(memory, {"task-a": {}, "task-b": {}}, 8000)
        self.assertLessEqual(reference_token_count(contexts), 8000)
        self.assertTrue(all(c["budget"]["token_budget"] < 4000 for c in contexts.values()))


if __name__ == "__main__": unittest.main()
