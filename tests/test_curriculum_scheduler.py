"""CPU/stdlib checks for the evaluation-boundary scheduler and recovery state."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

SOURCE = Path(__file__).resolve().parents[1] / "runtime" / "source"
sys.path.insert(0, str(SOURCE))
from cadre.framework import config
from cadre.framework.curriculum import Coordinator, committed_activation_record
from cadre.framework.curriculum_spec import DATA_ADAPTER

# A synthetic three-course data-defined curriculum before full_task.
COURSES = ("reach", "couple", "raise", "full_task")
TARGETS = (*COURSES[:-1], "native_success")


def courses():
    rows = [{"id": name, "horizon": 100, "hold_steps": 3, "prerequisites": [COURSES[i-1]] if i else []}
            for i, name in enumerate(COURSES[:-1])]
    return [*rows, {"id": "full_task", "horizon": 300}]


def configuration(reset=False):
    cfg = {
        "output": "runs/scheduler_test", "tasks": ["synthetic/task"],
        "seed": 42, "horizon": 300, "eval_every": 100, "eval_episodes": 10, "expected_world_size": 1, "envs_per_task": 512, "rollout_steps": 24,
        "rsl_rl": {"algorithm": {"gamma": .98, "lam": .95}},
        "success": {"contract": "synthetic-fixed-evaluator"},
        "feedback": {"enabled": True, "trigger": "curriculum_stall", "stall_evaluations": 5,
                     "trial_updates": 1000},
        "curriculum": {"reference_descriptor_hash": "fixed-reference", "reference_descriptors": "unused",
                       "course_adapter": DATA_ADAPTER, "courses": courses(),
                       "consecutive_evaluations": 2, "min_evaluation_episodes": 10,
                       "promotion_rate": .8, "promotion_trigger": "evaluation",
                       "require_retention_for_promotion": False, "min_course_updates": 0},
    }
    if reset:
        cfg["curriculum"]["reset"] = {"levels": [{"id": name} for name in ("near", "middle", "far", "original")],
                                      "bank_hash": "synthetic-bank", "original_fraction": .3}
    return cfg


def evaluation(coordinator, update, passed=False, reward=None):
    n = 10
    # Task success is reached only in the final course here; earlier courses pass on their own target.
    last = coordinator.state["course_index"] == len(COURSES) - 1
    counts = {key: n if passed and (key != "native_success" or last) else 0 for key in TARGETS}
    physical = {"task_id": "synthetic/task", "episode_count": n, "success_counts": counts,
                "success_rates": {key: value / n for key, value in counts.items()}, "event_counts": {},
                "gripper_switch_fraction": .1, "arm_action_saturation_fraction": .1}
    return {"update": update, "checkpoint": f"checkpoints/update_{update:06d}.pt",
            "descriptor_hash": reward or coordinator.state["last_reward_hash"] or "R0",
            "tasks": [{"task_id": "synthetic/task", "episode_count": n}],
            "curriculum": {**coordinator.summary(), "tasks": [physical]}}


def consume(coordinator, flags, start=100):
    return [coordinator.review(evaluation(coordinator, start + i * 100, passed), start + i * 100)
            for i, passed in enumerate(flags)]


def completion(coordinator, cutoff=None):
    return {"diagnosis_completed": True, "diagnosis_request_id": coordinator.state["diagnosis_request_id"],
            "evidence_cutoff_update": cutoff or coordinator.state["last_review_update"]}


class SchedulerTests(unittest.TestCase):
    def test_documented_sequences(self):
        for flags, action, count in [([True, True], "promote", 0),
                                     ([False, False, False, True, True], "promote", 0),
                                     # A pass at the stall count waits for its confirming evaluation.
                                     ([True, False, True, False, True], "continue", 5),
                                     ([True, False, True, False, True, False], "diagnose", 6),
                                     ([False] * 5, "diagnose", 5)]:
            with self.subTest(flags=flags):
                c = Coordinator(configuration())
                decisions = consume(c, flags)
                self.assertEqual(decisions[-1]["action"], action)
                self.assertEqual(c.state["no_promotion_count"], count)
                self.assertEqual(c.diagnosis_due(), action == "diagnose")

    def test_one_pass_promotes_when_one_consecutive_evaluation_is_configured(self):
        cfg = configuration()
        cfg["curriculum"]["consecutive_evaluations"] = 1
        c = Coordinator(cfg)
        decisions = consume(c, [False, True])
        self.assertEqual(decisions[-1]["action"], "promote")
        self.assertEqual(c.promotion_progress()["required"], 1)

    def test_isolated_pass_counts_and_trend_does_not_gate(self):
        c = Coordinator(configuration())
        for index, successes in enumerate([1, 3, 5, 7, 8], 1):
            report = evaluation(c, index * 100)
            report["curriculum"]["tasks"][0]["success_counts"]["reach"] = successes
            report["curriculum"]["tasks"][0]["success_rates"]["reach"] = successes / 10
            c.review(report, index * 100)
        self.assertFalse(c.diagnosis_due())
        self.assertEqual(c.state["pass_streak"], 1)
        report = evaluation(c, 600)
        report["curriculum"]["tasks"][0]["success_counts"]["reach"] = 7
        report["curriculum"]["tasks"][0]["success_rates"]["reach"] = .7
        c.review(report, 600)
        self.assertTrue(c.diagnosis_due())

    def test_invalid_duplicate_and_no_new_training_do_not_count(self):
        c = Coordinator(configuration())
        report = evaluation(c, 100, True)
        c.review(report, 100)
        self.assertEqual(c.review(report, 100)["action"], "duplicate_evaluation")
        for mutation in [lambda r: r["curriculum"]["tasks"][0].update(episode_count=1),
                         lambda r: r["curriculum"].update(reference_descriptor_hash="other"),
                         lambda r: r.update(descriptor_hash="unrecorded-R1"),
                         lambda r: r["curriculum"]["tasks"][0]["success_rates"].update(reach=float("nan")),
                         lambda r: r.update(checkpoint=report["checkpoint"]),
                         lambda r: r.update(update=99)]:
            bad = evaluation(c, 200)
            mutation(bad)
            self.assertEqual(c.review(bad, 200)["action"], "invalid_evaluation")
            self.assertEqual((c.state["pass_streak"], c.state["no_promotion_count"]), (1, 1))
        altered = copy.deepcopy(report)
        altered["descriptor_hash"] = "different"
        self.assertEqual(c.review(altered, 100)["action"], "invalid_evaluation")
        self.assertEqual(c.review(evaluation(c, 200, True), 200)["action"], "promote")

    def test_failure_retry_and_restart_preserve_window(self):
        cfg = configuration()
        c = Coordinator(cfg)
        consume(c, [False] * 5)
        context = c.begin_diagnosis(500)
        c.fail_diagnosis(context["request_id"], 500, "synthetic transport failure")
        restored = Coordinator(cfg, json.loads(json.dumps(c.state_dict())))
        retry = restored.begin_diagnosis(500)
        self.assertEqual(retry["request_id"], context["request_id"])
        self.assertEqual(restored.state["no_promotion_count"], 5)
        self.assertEqual(restored.state["diagnosis_request"]["attempts"], 2)
        self.assertEqual(retry, context)
        with self.assertRaises(ValueError):
            restored.complete_diagnosis({**completion(restored), "diagnosis_completed": False}, 500)
        self.assertEqual(restored.state["no_promotion_count"], 5)
        self.assertTrue(restored.complete_diagnosis(completion(restored), 500))
        self.assertFalse(restored.complete_diagnosis(completion(restored), 500))
        self.assertEqual(restored.state["no_promotion_count"], 0)

    def test_completed_keep_retains_pass(self):
        c = Coordinator(configuration())
        consume(c, [False] * 5)
        c.begin_diagnosis(500)
        c.review(evaluation(c, 600, True), 600)
        c.complete_diagnosis(completion(c, cutoff=500), 600)
        self.assertEqual(c.state["pass_streak"], 1)
        self.assertEqual(c.review(evaluation(c, 700, True), 700)["action"], "promote")

    def test_cutoff_does_not_erase_later_evaluations(self):
        c = Coordinator(configuration())
        consume(c, [False] * 5)
        c.begin_diagnosis(500)
        consume(c, [False, False], start=600)
        c.complete_diagnosis(completion(c, cutoff=500), 700)
        self.assertEqual(c.state["no_promotion_count"], 2)
        consume(c, [False] * 3, start=800)
        self.assertTrue(c.diagnosis_due())
        self.assertEqual(c.state["diagnosis_request"]["trigger_update"], 1000)

    def test_reward_activation_only_clears_pass(self):
        c = Coordinator(configuration())
        consume(c, [False, True])
        c.reward_activated("R1", 200)
        self.assertEqual((c.state["pass_streak"], c.state["no_promotion_count"]), (0, 2))
        consume(c, [False, False, False], start=300)
        self.assertTrue(c.diagnosis_due())

    def test_pending_trial_diagnoses_without_stacking(self):
        c = Coordinator(configuration())
        consume(c, [False] * 5)
        c.begin_diagnosis(500)
        c.complete_diagnosis(completion(c), 500)
        proposal = {"trial_id": "trial-one", "parent_descriptor_hash": "R0", "descriptor_hash": "R1"}
        c.start_trial(500, proposal, evaluation(c, 500))
        consume(c, [False] * 5, start=600)
        request = c.begin_diagnosis(1000)
        self.assertFalse(request["allow_activation"])
        c.complete_diagnosis(completion(c), 1000)
        self.assertEqual(c.state["trial"]["status"], "pending")
        with self.assertRaises(ValueError):
            c.start_trial(1000, {**proposal, "trial_id": "stacked"}, evaluation(c, 1000))
        consume(c, [False] * 5, start=1100)
        self.assertTrue(c.begin_diagnosis(1500)["allow_activation"])
        c.complete_diagnosis({**completion(c), "prior_trial_review_completed": True,
                             "prior_trial_id": "trial-one"}, 1500)
        self.assertEqual(c.state["trial"]["status"], "reviewed")
        c.start_trial(1500, {**proposal, "trial_id": "trial-two", "descriptor_hash": "R2"}, evaluation(c, 1500))

    def test_stale_request_cannot_complete_after_course_change(self):
        c = Coordinator(configuration())
        consume(c, [False] * 5)
        old_completion = completion(c)
        consume(c, [True, True], start=600)
        self.assertEqual(c.state["diagnosis_status"], "stale")
        self.assertEqual((c.state["pass_streak"], c.state["no_promotion_count"]), (0, 0))
        with self.assertRaises(ValueError):
            c.complete_diagnosis(old_completion, 700)

    def _active_trial(self):
        c = Coordinator(configuration())
        consume(c, [False] * 5)
        c.begin_diagnosis(500)
        c.complete_diagnosis(completion(c), 500)
        c.start_trial(500, {"trial_id": "bounded", "parent_descriptor_hash": "R0", "descriptor_hash": "R1"},
                      evaluation(c, 500))
        return c

    def test_trial_expiry_review_does_not_reset_stall_window(self):
        c = self._active_trial()
        c.state["trial"]["review_after_update"] = 700
        consume(c, [False, False], start=600)
        context = c.begin_diagnosis(700)
        self.assertTrue(context["review_only"])
        self.assertFalse(context["allow_activation"])
        with self.assertRaises(ValueError):
            c.complete_diagnosis(completion(c), 700)
        c.complete_diagnosis({**completion(c), "prior_trial_review_completed": True, "prior_trial_id": "bounded"}, 700)
        self.assertEqual(c.state["no_promotion_count"], 2)
        consume(c, [False] * 3, start=800)
        self.assertEqual(c.state["diagnosis_request"]["kind"], "diagnosis")
        self.assertEqual(c.state["no_promotion_count"], 5)

    def test_promotion_and_final_budget_force_trial_review(self):
        c = self._active_trial()
        decision = consume(c, [True, True], start=600)[-1]
        self.assertEqual(decision["action"], "promote")
        self.assertTrue(decision["diagnosis_due"])
        context = c.begin_diagnosis(700)
        self.assertTrue(context["pending_trial"]["context_changed"])
        self.assertTrue(context["review_only"])
        self.assertFalse(context["allow_activation"])
        c.complete_diagnosis({**completion(c), "prior_trial_review_completed": True, "prior_trial_id": "bounded"}, 700)
        self.assertEqual(c.state["no_promotion_count"], 0)
        final = self._active_trial()
        final.review(evaluation(final, 600), 600, final=True)
        context = final.begin_diagnosis(600, final=True)
        self.assertTrue(context["review_only"])
        self.assertFalse(context["allow_activation"])
        final.complete_diagnosis({**completion(final), "prior_trial_review_completed": True, "prior_trial_id": "bounded"}, 600)
        self.assertEqual(final.state["trial"]["status"], "reviewed")

    def test_reset_progression_mastery_and_final_budget(self):
        c = Coordinator(configuration(reset=True))
        decisions = consume(c, [True] * 14)
        self.assertEqual(sum(d["action"] == "promote" for d in decisions), 3)
        self.assertEqual(sum(d["action"] == "increase_distance" for d in decisions), 3)
        self.assertEqual(decisions[-1]["action"], "mastered")
        self.assertFalse(c.diagnosis_due())
        stalled = Coordinator(configuration())
        consume(stalled, [False] * 5)
        self.assertFalse(stalled.begin_diagnosis(500, final=True)["allow_activation"])

    def test_mastery_still_reviews_pending_trial(self):
        c = Coordinator(configuration(reset=True))
        c.state.update(course_index=3, reset_level=3)
        consume(c, [False] * 5)
        c.begin_diagnosis(500)
        c.complete_diagnosis(completion(c), 500)
        c.start_trial(500, {"trial_id": "final-course", "parent_descriptor_hash": "R0", "descriptor_hash": "R1"},
                      evaluation(c, 500))
        decision = consume(c, [True, True], start=600)[-1]
        self.assertEqual(decision["action"], "mastered")
        self.assertTrue(c.diagnosis_due())
        self.assertTrue(c.begin_diagnosis(700)["review_only"])
        c.complete_diagnosis({**completion(c), "prior_trial_review_completed": True,
                             "prior_trial_id": "final-course"}, 700)
        self.assertFalse(c.diagnosis_due())

    def test_resume_without_schema_and_protocol_change_are_rejected(self):
        cfg = configuration()
        c = Coordinator(cfg)
        saved = c.state_dict()
        saved.pop("scheduler_schema")
        with self.assertRaises(ValueError):
            Coordinator(cfg, saved)
        cfg["eval_episodes"] = 20
        with self.assertRaises(ValueError):
            Coordinator(cfg, c.state_dict())

    def test_evaluation_seed_offset_preserves_protocol_identity(self):
        cfg = configuration()
        c = Coordinator(cfg)
        evaluate_cfg = copy.deepcopy(cfg)
        evaluate_cfg["_agent_training_seed"] = cfg["seed"]
        evaluate_cfg["seed"] += 100000
        restored = Coordinator(evaluate_cfg, c.state_dict())
        self.assertEqual(restored.state["evaluation_protocol_hash"], c.state["evaluation_protocol_hash"])


class OutputPathTests(unittest.TestCase):
    def test_canonical_fresh_output_only(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(config, "ROOT", Path(folder)):
            allowed = Path(folder) / "runs" / "fresh"
            self.assertEqual(config.validate_output_path("runs/fresh"), allowed)
            for name in ("other/runs/old", "runtime/runs/old", "runs", "runs/../outside"):
                with self.assertRaises(ValueError):
                    config.validate_output_path(name)
            allowed.parent.mkdir(parents=True)
            allowed.symlink_to(Path(folder))
            with self.assertRaises(ValueError):
                config.validate_output_path("runs/fresh/child")

    def test_activation_receipt_requires_committed_candidate_checkpoint(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            destination = output / "feedback" / "update_000500"
            destination.mkdir(parents=True)
            descriptors = {"synthetic/task": {"reward": "R1"}}
            candidate_hash = config.digest(descriptors)
            report = {"status": "accepted_for_trial", "descriptor_hash": candidate_hash, "trial_id": "trial"}
            (destination / "report.json").write_text(json.dumps(report))
            saved = {"update": 500, "descriptor_hash": candidate_hash, "descriptors": descriptors,
                "curriculum": {"last_boundary_completed_update": 400,
                               "trial": {"trial_id": "trial", "review_after_update": 1500}}}
            self.assertIsNone(committed_activation_record(configuration(), output, saved))
            saved["curriculum"]["last_boundary_completed_update"] = 500
            receipt = committed_activation_record(configuration(), output, saved)
            self.assertEqual(receipt["status"], "applied")
            self.assertEqual(receipt["checkpoint_descriptor_hash"], candidate_hash)
            saved["descriptor_hash"] = "parent"
            self.assertIsNone(committed_activation_record(configuration(), output, saved))


if __name__ == "__main__":
    unittest.main()
