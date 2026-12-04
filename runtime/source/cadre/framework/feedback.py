"""Isaac evidence transport around the existing finite CADRE revision rules."""
from __future__ import annotations

import argparse
import copy
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import time

from .config import load, path, read, digest, reward_config, native_namespace, backend_name


def write_feedback_json(filename, value):
    """Diagnostics contain NumPy scalars; normalize all feedback artifacts."""
    from cadre.feedback.revisions import _json_scalar
    from cadre.training.records import write_json
    write_json(filename, json.loads(json.dumps(value, default=_json_scalar, allow_nan=False)))


def timed_feedback_phase(destination, phase, function, *args, **kwargs):
    """Keep phase timings even when diagnosis or a provider call fails."""
    filename = Path(destination) / "phase_timings.json"
    timings = read(filename) if filename.exists() else {"phases": []}
    entry = {"phase": phase, "status": "running"}
    timings["phases"].append(entry)
    write_feedback_json(filename, timings)
    started = time.monotonic()
    try:
        result = function(*args, **kwargs)
        entry["status"] = "completed"
        return result
    except Exception as exc:
        entry.update(status="failed", error_type=type(exc).__name__)
        raise
    finally:
        entry["wall_seconds"] = time.monotonic() - started
        write_feedback_json(filename, timings)


class FeedbackSchedule:
    """Counts completed TRAINING episodes globally; checked after a PPO update.

    A parallel batch can overshoot the threshold. One feedback consumes the
    whole observed window, so overshoot cannot trigger repeated stale reviews.
    Evaluation episodes and forced resets at revision boundaries never count.
    """
    def __init__(self, cfg, saved=None):
        self.options = cfg["feedback"]
        self.tasks = list(cfg["tasks"])
        self.total = {task: 0 for task in self.tasks}
        self.since_feedback = dict(self.total)
        self.full_total = dict(self.total)
        self.full_since_feedback = dict(self.total)
        self.last_feedback_update = 0
        self.control_steps = 0
        self.control_steps_at_feedback = 0
        if saved:
            if saved["tasks"] != self.tasks:
                raise ValueError("Feedback counter task order changed")
            self.total = dict(saved["total"])
            self.since_feedback = dict(saved["since_feedback"])
            self.last_feedback_update = saved["last_feedback_update"]
            self.full_total = dict(saved.get("full_length_total", self.full_total))
            self.full_since_feedback = dict(saved.get("full_length_since_feedback", self.full_since_feedback))
            self.control_steps = saved.get("control_steps_per_environment", 0)
            self.control_steps_at_feedback = saved.get("control_steps_at_feedback", 0)
        self.horizon = cfg["horizon"]

    def advance(self, global_completed_counts, control_steps=0, full_completed_counts=None):
        if len(global_completed_counts) != len(self.tasks):
            raise ValueError("Training episode counts must cover every task")
        for task, count in zip(self.tasks, global_completed_counts):
            if type(count) is not int or count < 0:
                raise ValueError("Completed episode counts must be nonnegative integers")
            self.total[task] += count
            self.since_feedback[task] += count
        self.control_steps += control_steps
        if full_completed_counts is not None:
            if len(full_completed_counts) != len(self.tasks) or any(type(c) is not int or c < 0 for c in full_completed_counts):
                raise ValueError("Full-length counts must cover all tasks")
            for task, count, all_count in zip(self.tasks, full_completed_counts, global_completed_counts):
                if count > all_count: raise ValueError("Full-length episodes cannot exceed completed episodes")
                self.full_total[task] += count
                self.full_since_feedback[task] += count
        elif self.options.get("trigger") == "full_episodes_per_task":
            raise ValueError("Full-episode feedback needs measured completed lengths")

    def due(self, update):
        if not self.options["enabled"] or update <= self.last_feedback_update:
            return False
        if self.options.get("trigger") == "curriculum_stall":
            return False  # The curriculum coordinator owns evaluation-boundary requests.
        if self.options.get("trigger", "updates") == "updates":
            return update % self.options["every_updates"] == 0
        if self.options.get("trigger") == "full_horizon_cycles":
            # Fixed-length synchronized episodes: count completed 300-step cycles,
            # never multiply by the number of parallel environments.
            return min(self.since_feedback.values()) >= (self.options["every_full_horizon_cycles"]
                    * self.options["parallel_environments_per_task"])
        if self.options.get("trigger") == "full_episodes_per_task":
            return min(self.full_since_feedback.values()) >= self.options["every_full_episodes_per_task"]
        return min(self.since_feedback.values()) >= self.options["every_episodes_per_task"]

    def mark_feedback(self, update):
        observed = dict(self.full_since_feedback if self.options.get("trigger") == "full_episodes_per_task" else self.since_feedback)
        self.since_feedback = {task: 0 for task in self.tasks}
        self.full_since_feedback = {task: 0 for task in self.tasks}
        self.last_feedback_update = update
        self.control_steps_at_feedback = self.control_steps
        return observed

    def state_dict(self):
        result = {"tasks": self.tasks, "total": dict(self.total),
                  "since_feedback": dict(self.since_feedback), "last_feedback_update": self.last_feedback_update}
        if self.options.get("trigger") == "full_horizon_cycles":
            result.update(control_steps_per_environment=self.control_steps,
                          control_steps_at_feedback=self.control_steps_at_feedback,
                          completed_full_horizon_cycles=min(self.total.values()) // self.options["parallel_environments_per_task"])
        if self.options.get("trigger") == "full_episodes_per_task":
            result.update(full_length_total=dict(self.full_total), full_length_since_feedback=dict(self.full_since_feedback),
                          counted_episode_length=self.horizon, counting_scope="global_parallel_episodes_per_task")
        return result


def freeze_feedback_report(cfg, destination, update, report):
    """Only a completed matching request may become a canonical round result."""
    from .agent_feedback import write
    request = cfg.get("_agent_diagnosis", {})
    if (report.get("diagnosis_completed") is not True
            or report.get("diagnosis_request_id") != request.get("request_id")
            or not request.get("request_id")
            or report.get("update") != update
            or report.get("evidence_cutoff_update") != request.get("evidence_cutoff_update", update)):
        raise ValueError("Incomplete or mismatched diagnosis cannot publish a feedback report")
    report = {**report, "artifact_dir": str(destination)}
    if cfg.get('_agent_feedback_round'):
        report['feedback_round'] = copy.deepcopy(cfg['_agent_feedback_round'])
    write(Path(destination) / "report.json", report, immutable=True)
    return report


def recover_retrieval_snapshot(cfg, output, update, destination):
    """Copy only this explicit same-run request's frozen retrieval, byte for byte."""
    revision = cfg.get("agent_runtime", {}).get("feedback_method_attempt")
    if not revision or cfg.get('_agent_feedback_round'):
        return
    from .agent_feedback import file_ref, write, feedback_destination
    destination = Path(destination)
    if destination != feedback_destination(cfg, output, update):
        raise ValueError("Retrieval recovery destination differs from the explicit method attempt")
    original = path(output) / "feedback" / f"update_{update:06d}"
    source = original / "retrieval_snapshot.json"
    if not source.exists():
        return
    source_ref = file_ref(source)
    context_ref = file_ref(original / "agent_context.json")
    request_id = cfg.get("_agent_diagnosis", {}).get("request_id")
    if (not request_id or read(source).get("request_id") != request_id
            or read(original / "agent_context.json").get("diagnosis_request", {}).get("request_id") != request_id):
        raise ValueError("Recovery retrieval does not belong to the same pending diagnosis")
    target = destination / "retrieval_snapshot.json"
    data = source.read_bytes()
    if hashlib.sha256(data).hexdigest() != source_ref["sha256"]:
        raise ValueError("Recovery retrieval changed while reading")
    if target.exists():
        if file_ref(target)["sha256"] != source_ref["sha256"]:
            raise ValueError("Recovered retrieval snapshot differs from its explicit parent")
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(".json.tmp")
        temporary.write_bytes(data)
        temporary.replace(target)
    write(destination / "retrieval_recovery.json", {
        "scope": "explicit_same_run_method_recovery", "method_revision": revision,
        "request_id": request_id, "source": source_ref, "source_context": context_ref,
        "destination": file_ref(target), "automatic_history_discovery": False}, immutable=True)


def memory_event_key(cfg, key):
    revision = cfg.get("agent_runtime", {}).get("feedback_method_attempt")
    if cfg.get('_agent_feedback_round'):
        key = f"reward_round:{cfg['_agent_feedback_round']['number']}:{key}"
    return f"method:{revision}:{key}" if revision else key


def indexed_memory(cfg, output, method_hash):
    from .agent_memory import AgentMemory, ENGINE_VERSION, SUPPORTED_ENGINES
    options = cfg["agent_runtime"]["memory"]
    engine_version = options.get("projection_version", ENGINE_VERSION)
    if engine_version not in SUPPORTED_ENGINES:
        raise ValueError("Configured memory projection differs from the frozen engine")
    return AgentMemory(path(output) / "memory", run_root=path(output), registry_hash=method_hash,
        allowed_parent_registry_hashes=tuple(options.get("allowed_parent_registry_hashes", ())),
        engine_version=engine_version)


def completed_feedback_payload(output, filename):
    """Keep complete typed outcomes, including keep decisions and their case reasoning."""
    from .agent_feedback import file_ref
    output, filename = path(output), Path(filename)
    ref = file_ref(filename)
    report = read(filename)
    from .agent_feedback import feedback_round_root
    expected = feedback_round_root({'_agent_feedback_round': report.get('feedback_round')}, output, report['update'])/'report.json'
    if (filename != expected or filename.resolve() != filename
            or report.get("diagnosis_completed") is not True):
        raise ValueError("Completed memory requires a canonical completed report in this run")
    artifacts = Path(report.get("artifact_dir", filename.parent))
    if artifacts != filename.parent and not (artifacts.parent.name == "method_attempts" and artifacts.parent.parent == filename.parent):
        raise ValueError("Completed memory artifacts are outside their feedback round")
    refs = {"report": ref}
    def artifact(name, fallback):
        p = artifacts / name
        if not p.exists():
            return fallback
        refs[name] = file_ref(p)
        return read(p)
    if artifacts != filename.parent and artifact("report.json", None) != report:
        raise ValueError("Nested completed report differs from canonical publication")
    cases = artifact("cases.json", {})
    revision = artifact("direct_submission/response.json", {})
    temporal_reviews = artifact("temporal_review.json", {}).get("reviews", [])
    context = artifact("agent_context.json", {})
    templates = sorted({case["template_id"] for case in cases.values() if case.get("template_id")})
    tasks = sorted({case["task_id"] for case in cases.values() if case.get("task_id")})
    payload = {"kind": "completed_feedback", "status": report["status"],
        "update": report["update"], "decision": report.get("decision"),
        "diagnosis_request_id": report["diagnosis_request_id"],
        "case_ids": templates, "diagnosis_case_ids": report.get("case_ids", []),
        "source_tasks": tasks, "registry_hash": report["method_hash"],
        "parent_descriptor_hash": report.get("parent_descriptor_hash"),
        "descriptor_hash": report.get("descriptor_hash"),
        "summary": revision.get("summary"), "cases": cases,
        "case_revisions": revision.get("case_revisions", []),
        "prior_issue_reviews": [{**issue, "task_id": review["task_id"]}
            for review in temporal_reviews for issue in review.get("diagnosis", {}).get("prior_issue_reviews", [])],
        "report_ref": ref, "artifact_refs": refs,
        "current_course": {key: value for key, value in (context.get("current_course") or {}).items()
            if key in {"course", "course_index", "target", "course_started_update", "reference_descriptor_hash",
                       "evaluation_protocol_hash", "reset", "allowed_stage_ids", "target_success_rate"}},
        "trial_id": report.get("trial_id"), "trial_status": report.get("trial_status"),
        "trial_spec": report.get("trial_spec"), "admission_status": report.get("admission_status"),
        "trial_review": report.get("trial_review"),
        "prior_trial_review": report.get("prior_trial_review"),
        "prior_trial_review_completed": report.get("prior_trial_review_completed", False),
        "activation_status": report.get("activation_status"),
        "online_learning_validated": report.get("online_learning_validated", False),
        "chain_links": [{"case_id": template, "report": str(filename),
            "trial_id": report.get("trial_id"), "diagnoses": [case for case in cases.values()
                if case.get("template_id") == template]} for template in templates]}
    # A report hash is also its immutable event key. Optional fields must not
    # change the payload of a report when it is imported again.
    for key in ("feedback_escalation", "escalation_plan"):
        if key in report:
            payload[key] = report[key]
    return payload


def import_compatible_feedback(cfg, output, memory):
    """Import only explicitly pinned completed reports; never discover other runs."""
    from .agent_feedback import file_ref
    options = cfg["agent_runtime"]["memory"]
    allowed = set(options.get("allowed_parent_registry_hashes", ()))
    imported = []
    for selected in options.get("compatibility_reports", []):
        ref = file_ref(selected["path"])
        expected = selected.get("registry_hash", selected.get("method_hash"))
        if ref["sha256"] != selected["sha256"] or expected not in allowed:
            raise ValueError("Explicit compatible feedback hash/method is not allowed")
        for filename, expected_hash in selected.get("artifact_sha256", {}).items():
            if (not Path(filename).is_relative_to(Path(ref["path"]).parent)
                    or file_ref(filename)["sha256"] != expected_hash):
                raise ValueError("Explicit compatible feedback artifact changed")
        payload = completed_feedback_payload(output, Path(ref["path"]))
        if payload["registry_hash"] != expected:
            raise ValueError("Explicit compatible feedback method differs")
        key = "completed_feedback:" + ref["sha256"]
        memory.record(key, payload)
        imported.append({"event_key": key, "report": ref, "registry_hash": expected})
    return {"scope": "explicit_same_run_compatibility_only", "imports": imported,
            "automatic_history_discovery": False}


def maintain_memory(cfg, memory, destination, phase):
    """Executor-owned derived-memory maintenance, independently of agent decisions."""
    from .stage_skills import record
    record(cfg, destination, "memory-maintain")
    if not cfg["agent_runtime"]["memory"].get("maintenance_enabled", False):
        return None
    from .agent_feedback import write
    filename = Path(destination) / f"memory_maintenance_{phase}.json"
    if filename.exists():
        return read(filename)
    receipt = timed_feedback_phase(destination, "memory_maintenance_" + phase, memory.maintain)
    write(filename, receipt, immutable=True)
    return receipt


def complete_memory_round(cfg, output, destination, report):
    if not cfg.get("agent_runtime", {}).get("memory"):
        return
    memory = indexed_memory(cfg, output, report["method_hash"])
    from .agent_feedback import feedback_round_root
    canonical = feedback_round_root(cfg, output, report['update'])/'report.json'
    payload = completed_feedback_payload(output, canonical)
    memory.record("completed_feedback:" + payload["report_ref"]["sha256"], payload)
    maintain_memory(cfg, memory, destination, "after")


def retrieve_memory_context(memory, descriptors, token_budget, *, preferred_token_budget=None):
    """Allocate one independent memory budget across the complete invocation map."""
    from .agent_memory import reference_token_count, MemoryBudgetExceeded
    if not descriptors:
        raise ValueError("Memory retrieval requires explicit task descriptors")
    overhead = reference_token_count({task: {} for task in descriptors}) + 64
    preferred = token_budget if preferred_token_budget is None else preferred_token_budget
    if type(preferred) is not int or not 1 <= preferred <= token_budget:
        raise ValueError("Preferred memory budget must fit the invocation hard limit")
    allocation = (preferred - overhead) // len(descriptors)
    hard_allocation = (token_budget - overhead) // len(descriptors)
    if allocation <= 0:
        raise ValueError("Task map exceeds the independent memory budget")
    try:
        contexts = {task: memory.retrieve_context(task, descriptor, token_budget=allocation,
            latest_required=True) for task, descriptor in descriptors.items()}
    except MemoryBudgetExceeded:
        if preferred == token_budget:
            raise
        contexts = {task: memory.retrieve_context(task, descriptor, token_budget=hard_allocation,
            latest_required=True) for task, descriptor in descriptors.items()}
    if reference_token_count(contexts) > token_budget:
        raise ValueError("Combined task memory exceeds its independent invocation budget")
    return contexts


def run_feedback(cfg, output, update):
    if not cfg.get("agent_runtime"):
        raise ValueError("CADRE feedback runs under its agent runtime")
    from .agent_feedback import export_trace, feedback_destination, feedback_round_root, write
    cfg = copy.deepcopy(cfg)
    destination = feedback_destination(cfg, output, update)
    canonical = feedback_round_root(cfg, output, update)/'report.json'
    if canonical.exists():
        # Never silently rerun a completed round under a different method.
        existing = read(canonical)
        if existing.get("artifact_dir") != str(destination):
            raise ValueError("Canonical feedback already belongs to another method attempt")
        report = freeze_feedback_report(cfg, destination, update, existing)
        try:
            complete_memory_round(cfg, output, destination, report)
        finally:
            export_trace(cfg, destination)
        return report
    cfg["_agent_feedback_dir"] = str(destination)
    try:
        report = freeze_feedback_report(cfg, destination, update, _run_feedback(cfg, output, update))
        write(canonical, report, immutable=True)
        complete_memory_round(cfg, output, destination, report)
        return report
    finally:
        # Derived views run after decision publication and required memory.
        # Their own failure boundary cannot mask a core exception or rerun an
        # already completed model call.
        export_trace(cfg, destination)


def _run_feedback(cfg, output, update):
    # Diagnose the current evidence first; run_search then dispatches
    # direct_submit_v1 without candidate replay or selection.
    return run_program_feedback(cfg, output, update)


def program_feedback_prompt(packet, previous_error=None):
    """Lossless JSON transport; keep the evidence and decision rules unchanged."""
    from cadre.feedback.program import PROMPT
    encode = lambda value: json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    prompt = PROMPT + "\nINPUT:\n" + encode(packet)
    if previous_error is not None:
        prompt += "\nPREVIOUS VALIDATION ERROR (same method, correct your proposal):\n" + encode(previous_error)
    if len(prompt) > 1048576:
        raise ValueError(f"Feedback text has {len(prompt)} characters after lossless compaction; "
                         "provider limit is 1048576. Evidence retained; no proposal was requested.")
    return prompt


def run_physical_probes(cfg, destination, reviews, histories):
    """Optional paired simulator experiments, separate from training/evaluation.

    Each branch starts from the original seed and replays the archived action
    prefix. The executor must verify the observed starting state before acting.
    Failure to reproduce it is recorded as missing evidence, never feasibility.
    """
    import os
    import sys
    import torch
    from .config import ROOT
    options = cfg["feedback"].get("physical_probes", {})
    requests = [request for review in reviews for request in review.get("probe_requests", [])]
    archive = destination / "physical_probe_results.json"
    if archive.exists():
        archived = read(archive)
        if [item["request"] for item in archived] != requests:
            raise ValueError("Archived physical probe requests changed on resume")
        trajectories = {}
        for item in archived:
            if item.get("status") != "paired_local_probe": continue
            for branch in item["branches"].values():
                filename = Path(branch["report_path"]).parent / "trajectory.jsonl.gz"
                if hashlib.sha256(filename.read_bytes()).hexdigest() != branch["trajectory_sha256"]:
                    raise ValueError("Archived physical probe trajectory changed")
                with gzip.open(filename, "rt") as handle:
                    trajectories[str(filename)] = [json.loads(line) for line in handle]
        return archived, trajectories
    results, trajectories = [], {}
    budget = options.get("max_requests_per_round", 0) if options.get("enabled") else 0
    for index, request in enumerate(requests):
        item = {"request": request, "executed": False, "online_learning_validated": False}
        if index >= budget:
            item["status"] = "deferred_budget" if options.get("enabled") else "disabled"
            results.append(item)
            continue
        history = next(h for h in histories if h["report"]["update"] == request["update"])
        video = next(v for v in history["manifest"]["videos"] if v["task_id"] == request["task_id"])
        if not 1 <= len(request["actions"]) <= options["max_steps"]:
            item.update(status="invalid_request", reason="Requested action sequence exceeds the physical probe budget")
            results.append(item)
            continue
        folder = destination / "physical_probes" / f"request_{index:03d}"
        folder.mkdir(parents=True, exist_ok=True)
        request_path = folder / "request.json"
        if request_path.exists() and read(request_path) != request:
            raise ValueError("Physical probe request changed on resume")
        write_feedback_json(request_path, request)
        checkpoint = path(history.get("verified_checkpoint", history["report"]["checkpoint"]))
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        original_cfg = copy.deepcopy(saved["config"])
        original_cfg["seed"] += 100000
        original_cfg["render"]["enabled"] = True
        original_cfg["temporal_evidence"] = {"enabled": False}
        # This config is a description of the original evaluation initialization;
        # execution uses the new observer without altering simulator/control data.
        original_cfg["feedback"]["diagnosis_mode"] = "basic"
        original_cfg["feedback"].pop("evidence_reading", None)
        eval_cfg_path = folder / "source_eval_config.json"
        write_feedback_json(eval_cfg_path, original_cfg)
        branches, branch_trajectories = {}, {}
        for branch in ("baseline", "intervention"):
            branch_root = folder / branch
            branch_root.mkdir(parents=True, exist_ok=True)
            branch_cfg = copy.deepcopy(original_cfg)
            branch_cfg["output"] = str(branch_root)
            branch_cfg["replay"] = {"mode": "probe", "probe": {
                "eval_config": str(eval_cfg_path), "checkpoint": str(checkpoint),
                "evaluation_dir": str(path(video["path"]).parent), "trajectory": video["trajectory"],
                "task_id": request["task_id"], "start_step": request["start_step"],
                "actions": request["actions"], "source_evidence_refs": request.get("source_evidence_refs", []),
                "branch": branch, "position_tolerance_m": options["position_tolerance_m"]}}
            config_file = branch_root / "config.json"
            write_feedback_json(config_file, branch_cfg)
            report_path = branch_root / "probe_report.json"
            if not report_path.exists():
                env = dict(os.environ)
                for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT",
                            "LOCAL_WORLD_SIZE", "TORCHELASTIC_RUN_ID"):
                    env.pop(key, None)
                with (branch_root / "launcher.log").open("a") as log:
                    try:
                        outcome = subprocess.run([sys.executable, "-m", "cadre_libero.replay", "--config",
                            str(config_file), "--mode", "probe"], env=env, cwd=ROOT,
                            stdout=log, stderr=subprocess.STDOUT, timeout=cfg["feedback"]["timeout_seconds"])
                    except subprocess.TimeoutExpired:
                        outcome = None
                if outcome is None or outcome.returncode or not report_path.exists():
                    branches[branch] = {"status": "execution_failed", "executed": False,
                                        "log": str(branch_root / "launcher.log")}
                    continue
            branches[branch] = read(report_path)
            branches[branch]["report_path"] = str(report_path)
            filename = branch_root / "trajectory.jsonl.gz"
            if branches[branch].get("status") == "completed" and filename.exists():
                branches[branch]["trajectory_sha256"] = hashlib.sha256(filename.read_bytes()).hexdigest()
                with gzip.open(filename, "rt") as handle:
                    branch_trajectories[str(filename)] = [json.loads(line) for line in handle]
        paired = all(b.get("status") == "completed" for b in branches.values())
        if paired:
            trajectories.update(branch_trajectories)
        item.update(branches=branches, executed=paired,
                    status="paired_local_probe" if paired
                           else "inconclusive", request_archive=str(request_path),
                    scope="local physical feasibility under observed-state reproduction; not a policy learning test")
        results.append(item)
    write_feedback_json(destination / "physical_probe_results.json", results)
    return results, trajectories


def run_program_feedback(cfg, output, update):
    """Same simulator transport/memory; generic programs replace the finite field API."""
    import torch
    import imageio.v2 as imageio
    import jsonschema
    from .config import ensure_frozen_method
    from cadre.feedback import program as protocol
    from cadre.feedback.memory import MemoryBank
    from cadre.rewards.program import language_spec
    write_json = write_feedback_json
    output = path(output)
    method_hash = ensure_frozen_method(cfg, output)
    from .agent_feedback import feedback_destination
    destination = feedback_destination(cfg, output, update)
    if (destination / "report.json").exists(): return read(destination / "report.json")
    destination.mkdir(parents=True, exist_ok=True)
    saved = torch.load(output / "latest.pt", map_location="cpu", weights_only=False)
    if saved["update"] != update: raise ValueError("Feedback checkpoint update mismatch")
    descriptors, reward = saved["descriptors"], reward_config(cfg)
    evaluation = read(output / "evaluations" / f"update_{update:06d}" / "report.json")
    if evaluation["descriptor_hash"] != digest(descriptors) or evaluation["native_success_namespace"] != native_namespace(cfg):
        raise ValueError("Feedback evaluation objective mismatch")
    if cfg.get("curriculum", {}).get("enabled"):
        from .curriculum import feedback_context
        cfg = copy.deepcopy(cfg)
        cfg["_curriculum_feedback"] = feedback_context(cfg, saved, evaluation)
    if cfg.get("agent_runtime"):
        from .agent_feedback import prepare_context
        prepare_context(cfg, destination, descriptors, evaluation)
    temporal = cfg.get("temporal_evidence", {}).get("enabled", False)
    temporal_history = None
    if temporal:
        from .temporal_evidence import load_history
        temporal_history, trajectories = timed_feedback_phase(destination, "load_history",
            load_history, cfg, output, update, descriptors)
    else:
        trajectories = {}
        for filename in evaluation["trajectories"]:
            with gzip.open(filename, "rt") as handle: rows = [json.loads(line) for line in handle]
            if not rows or any(r["update"] != update or r["task_id"] not in descriptors for r in rows):
                raise ValueError("Trajectory identity mismatch")
            trajectories[filename] = rows
    structured = cfg["feedback"].get("diagnosis_mode") == "structured_v1"
    before, episodes = timed_feedback_phase(destination, "baseline_replay", protocol.replay, descriptors, reward, trajectories,
        diagnostics_mode=cfg.get("constraint_program", {}).get("diagnostics_mode", "basic"))
    catalog = protocol.programs(descriptors)
    class IsaacMemory(MemoryBank):
        def __init__(self, root): self.root = path(root)
        def record(self, key, payload):
            return super().record(memory_event_key(cfg, key), payload)
    managed_memory = bool(cfg.get("agent_runtime", {}).get("memory"))
    memory = indexed_memory(cfg, output, method_hash) if managed_memory else IsaacMemory(output / "memory")
    if managed_memory:
        from .agent_feedback import write as freeze_memory
        imported = timed_feedback_phase(destination, "memory_compatibility_import", import_compatible_feedback, cfg, output, memory)
        freeze_memory(destination / "memory_compatibility_import.json", imported, immutable=True)
        maintain_memory(cfg, memory, destination, "before")
    common = {"case_ids": list(catalog), "source_tasks": list(descriptors), "registry_hash": method_hash,
              "native_success_namespace": native_namespace(cfg)}
    memory.record(memory_event_key(cfg, f"{update}:observation") if managed_memory else f"{update}:observation", {**common, "kind": "observation", "status": "observed",
        "descriptor_hash": digest(descriptors), "evaluation": str(output / "evaluations" / f"update_{update:06d}" / "report.json")})
    history = [r for p in sorted((output / "evaluations").glob("*/report.json"))
               if (r := read(p))['update'] <= update]
    # Report observed outcomes of the previous trial without claiming causality.
    regression = {"update": update, "native_results": evaluation["tasks"], "episode_diagnostics": episodes,
                  "attribution": "on-policy trial outcomes; not an equal-budget causal control"}
    write_json(destination / "regression.json", regression)
    memory.record(memory_event_key(cfg, f"{update}:regression") if managed_memory else f"{update}:regression", {**common, "kind": "regression", "status": "reviewed",
        "regressions": [{"case_id": template, "native_results": [t for t in evaluation["tasks"]
            if t["task_id"] in {loc["task_id"] for loc in item["locations"]}]} for template, item in catalog.items()]})
    temporal_reviews = None
    trial_review = None
    from .stage_skills import record as record_skill
    record_skill(cfg, destination, "memory-retrieve")
    memory_snapshot = destination / "retrieval_snapshot.json"
    recover_retrieval_snapshot(cfg, output, update, destination)
    if cfg.get("agent_runtime") and memory_snapshot.exists():
        snapshot = read(memory_snapshot)
        if snapshot["request_id"] != cfg["_agent_diagnosis"]["request_id"]:
            raise ValueError("Retrieved memory belongs to another diagnosis request")
        case_memory, trial_review = snapshot["case_memory"], snapshot["trial_review"]
        if managed_memory:
            cfg["_agent_memory_context"] = snapshot["agent_memory_context"]
    else:
        case_memory = memory.related(list(catalog), source_tasks=list(descriptors), registry_hash=method_hash)
        if structured:
            from .constraint_search import review_trial
            trial_review = review_trial(output, destination, update, descriptors, temporal_history)
            case_memory.append({"kind": "regression", "status": "current_trial_review", "regressions": trial_review})
        if cfg.get("agent_runtime"):
            from .agent_feedback import write as freeze_memory
            snapshot = {"request_id": cfg["_agent_diagnosis"]["request_id"],
                "case_memory": case_memory, "trial_review": trial_review}
            if managed_memory:
                options = cfg["agent_runtime"]["memory"]
                budget = options.get("token_budget", options.get("text_token_budget", 8000))
                cfg["_agent_memory_context"] = timed_feedback_phase(destination, "memory_retrieval",
                    retrieve_memory_context, memory, descriptors, budget,
                    preferred_token_budget=options.get("preferred_token_budget", budget))
                snapshot["agent_memory_context"] = cfg["_agent_memory_context"]
            freeze_memory(memory_snapshot, snapshot, immutable=True)
    if temporal:
        from .temporal_evidence import prepare_reviews
        prepared = timed_feedback_phase(destination, "task_diagnosis", prepare_reviews, cfg, destination, descriptors,
            trajectories, before, episodes, temporal_history, case_memory)
        if structured:
            temporal_reviews, evidence, visual, coverage = prepared
            write_json(destination / "structured_coverage.json", coverage)
        else:
            evidence, visual, temporal_reviews = prepared
    else:
        # Supply balanced state windows and exact references, not taxonomy-gated cases.
        evidence = {}; task_counts = {}
        for filename, rows in trajectories.items():
            task = rows[0]["task_id"]; task_counts[task] = task_counts.get(task, 0) + 1
            if task_counts[task] > 3: continue
            indices = {1, len(rows)-1, max(1, (len(rows)-1)//4), max(1, (len(rows)-1)//2), max(1, 3*(len(rows)-1)//4)}
            for stage in descriptors[task]["stages"]:
                sid = stage["id"]
                indices.add(max(range(1, len(rows)), key=lambda i: before[rows[i]["evidence_ref"]]["stages"][sid]["score"]))
            for index in sorted(indices):
                row = rows[index]; state = copy.deepcopy(row["state"])
                relevant = {c[k] for s in descriptors[task]["stages"] for c in [s["constraint"]]
                            for k in ("subject", "reference", "interaction_body", "support") if k in c}
                state["bodies"] = {k: v for k, v in state["bodies"].items() if k in relevant}
                for body in state["bodies"].values():
                    corners = torch.as_tensor(body.pop("corners"))
                    body["corners_summary_only"] = {"min": corners.amin(0).tolist(), "max": corners.amax(0).tolist(), "count": len(corners)}
                evidence[row["evidence_ref"]] = {"evidence_ref": row["evidence_ref"], "task_id": task,
                    "control_step": row["control_step"], "native_success": row.get("native_success", False),
                    "action": row.get("action"), "state": state, "measurements": before[row["evidence_ref"]]["stages"]}
        visual = []
        for video in evaluation.get("videos", []):
            reader = imageio.get_reader(video["path"])
            try:
                count = reader.count_frames()
                for frame in sorted({0, count//2, count-1}):
                    target = destination / f"{Path(video['path']).stem}_{frame:04d}.png"
                    if not target.exists(): imageio.imwrite(target, reader.get_data(frame))
                    visual.append({"image_path": str(target), "task_id": video["task_id"], "control_step": frame+1,
                                   "sha256": hashlib.sha256(target.read_bytes()).hexdigest()})
            finally: reader.close()
        if not visual: raise ValueError("Feedback requires rendered observations")
    probe_results = []
    if structured:
        probe_results, probe_trajectories = timed_feedback_phase(destination, "physical_probes",
            run_physical_probes, cfg, destination, temporal_reviews, temporal_history)
        if probe_trajectories:
            from .temporal_evidence import exact_evidence, contact_sheet
            probe_records, probe_episodes = protocol.replay(descriptors, reward, probe_trajectories,
                                                          diagnostics_mode="preserve_v1")
            trajectories.update(probe_trajectories)
            before.update(probe_records)
            episodes.extend(probe_episodes)
            for filename, rows in probe_trajectories.items():
                probe = read(Path(filename).parent / "config.json")["replay"]["probe"]
                for row in rows[1:]:
                    if row["control_step"] >= probe["start_step"]:
                        item = exact_evidence(row, probe_records[row["evidence_ref"]], descriptors[row["task_id"]])
                        item["probe"] = {"request_archive": str(Path(filename).parent.parent / "request.json"),
                            "branch": probe["branch"], "source_start_step": probe["start_step"],
                            "source_update": row["update"], "source_task_id": row["task_id"]}
                        evidence[row["evidence_ref"]] = item
                video = {"path": str(Path(filename).parent / "video.mp4"),
                         "task_id": rows[0]["task_id"], "first_control_step": 0, "frames": len(rows)}
                visual.append({"update": rows[0]["update"], "probe_branch": probe["branch"],
                    **contact_sheet(video, list(range(probe["start_step"], rows[-1]["control_step"] + 1)),
                                    Path(filename).parent / "probe_window.png", cfg["temporal_evidence"]["tile_size"])})
    def shape_schema(value):
        if isinstance(value, dict): return {str(k): shape_schema(v) for k,v in value.items()}
        if isinstance(value, list):
            try:
                t = torch.as_tensor(value); return {"shape_without_batch": list(t.shape), "dtype": str(t.dtype)}
            except (ValueError, TypeError): return "pair names"
        return type(value).__name__
    descriptor_view = {task: {k: d[k] for k in ("task_id", "instruction", "stages", "final_constraints")}
                       for task,d in descriptors.items()}
    packet = {"protocol": protocol.PROTOCOL, "method_hash": method_hash, "language": language_spec(),
              "programs": catalog, "descriptors": descriptor_view,
              "state_schema_example": shape_schema(next(iter(trajectories.values()))[0]["state"]),
              "state_notes": "All numerical state arrays have a leading environment axis at runtime. corners_summary_only is a packet summary, not an executable field; actual state.bodies.*.corners is available. Finger body positions/rotations (when present) are measured link origins, NOT fingertip surface points; do not invent a pad offset. state.robot holds the arm and finger joint positions and velocities; a static robot has every arm joint speed near zero. state.action holds the policy command that produced each state (language.action states where it may be read). Forces (when present) are net filtered forces in world axes. Schema is authoritative about which measurements exist.",
              "independent_success": evaluation.get("native_success_contracts", {}),
              "physical_evidence": list(evidence.values()), "visual_observations": visual,
              "episode_diagnostics": episodes,
              "learning_history": [{"update": r["update"], "tasks": r["tasks"]} for r in history[-4:]],
              "case_memory": case_memory}
    if temporal:
        packet["temporal_reviews"] = temporal_reviews
        packet["evidence_window"] = {
            "updates": [h["report"]["update"] for h in temporal_history],
            "manifest_hashes": [digest(h["manifest"]) for h in temporal_history],
            "trajectory_count": len(trajectories),
            "note": "Task-local diagnosis inspected every checkpoint timeline and requested synchronized windows; "
                    "combine diagnoses across shared templates. Do not treat overview frames as full video viewing."}
        if cfg["feedback"].get("evidence_reading", {}).get("mode") == "bounded_v1":
            packet["evidence_window"].update(reading_protocol="bounded_v1",
                note="All checkpoint summaries were supplied. Only archived continuous windows and explicit "
                     "section reads in task coverage were inspected; full timelines/programs were not supplied by default. "
                     "Full selected-window records are retained here for revision and validation.")
        elif cfg["feedback"].get("evidence_reading", {}).get("mode") == "five_episode_direct_v1":
            packet["evidence_window"].update(reading_protocol="five_episode_direct_v1",
                note="Diagnosis received all recorded RGB frames and every step of the declared key-field "
                     "timelines from five checkpoints, one episode per task per checkpoint. "
                     "Omitted numerical fields and full expression traces were not read.")
        # Detailed episode diagnostics remain in diagnosis.json and task review packets.
        # Repeating all 600 episodes would crowd out the grounded physical evidence.
        packet["episode_diagnostics"] = {"archive": str(destination / "diagnosis.json"), "count": len(episodes)}
        packet["learning_history"] = [{"update": h["report"]["update"], "tasks": h["report"]["tasks"]}
                                      for h in temporal_history]
    if cfg.get("agent_runtime"):
        packet["evidence_window"]["reading_protocol"] = "agent_bounded_context_v1"
        packet["evidence_window"]["note"] = "Available compatible current-run checkpoints are summarized within a fixed context budget. Exact inspected windows, fields and image coverage are recorded in task coverage artifacts; unselected timeline rows and numerical fields were not read by the model."
    if structured:
        packet["physical_probe_results"] = probe_results
        packet["prior_trial_review"] = trial_review
    if cfg.get("_curriculum_feedback"):
        packet["curriculum_context"] = cfg["_curriculum_feedback"]
    packet["evaluation_hash"] = digest(temporal_history) if temporal else digest(evaluation)
    if (destination / "packet.json").exists():
        prior_packet = read(destination / "packet.json")
        if any(prior_packet.get(k) != packet[k] for k in ("method_hash", "programs", "descriptors", "evaluation_hash")):
            raise ValueError("Interrupted program feedback input changed; preserve it and use a new version")
        packet = prior_packet
        evidence = {row["evidence_ref"]: row for row in packet["physical_evidence"]}
        visual = packet["visual_observations"]
    write_json(destination / "packet.json", packet)
    write_json(destination / "diagnosis.json", {"method": "agent_diagnosis_from_physical_program_replay", "episodes": episodes})
    write_json(destination / "parent_descriptors.json", descriptors)
    if structured:
        from .constraint_search import run_search, finalize_trial_review
        trial_review = finalize_trial_review(trial_review, temporal_reviews, destination)
        packet["prior_trial_review"] = trial_review
        write_json(destination / "packet.json", packet)
        report = timed_feedback_phase(destination, "revision", run_search, cfg, destination, descriptors, reward, trajectories, before,
                            packet, evidence, visual)
        if cfg.get("agent_runtime"):
            from .agent_feedback import finish_round
            report = finish_round(cfg, destination, report, descriptors, reward, trajectories, temporal_history, packet)
        elif cfg.get("_curriculum_feedback") and report["status"] == "accepted_for_trial":
            from .curriculum import validate_revision, check_execution
            candidate = read(report["descriptors"])
            try:
                validate_revision(descriptors, candidate, cfg["_curriculum_feedback"])
                check = timed_feedback_phase(destination, "curriculum_execution_check",
                    check_execution, cfg, candidate, trajectories)
                report["curriculum_execution_check"] = check
                report["execution_checked"] = True
                report["attribution"] = ("One course-local revision with executable prefix-credit checks on one recorded episode. "
                    "No candidate selection or online learning validation; subsequent fixed-reference evaluations measure progress.")
            except (ValueError, KeyError, RuntimeError) as exc:
                report.update(status="rejected_curriculum_validation", curriculum_validation_error=str(exc))
            report["curriculum_context"] = cfg["_curriculum_feedback"]
        report.update(update=update, protocol=protocol.PROTOCOL, method_hash=method_hash,
            parent_descriptor_hash=digest(descriptors), reward_hash=digest(reward),
            reward_code_changed=False, native_success_changed=False,
            online_learning_validated=False, feedback_schedule=saved.get("feedback_schedule"),
            evidence_window=packet.get("evidence_window"), trial_review=trial_review)
        kinds = (("proposal",) if report.get("validation_mode") == "direct_submit_v1"
                 else ("proposal", "offline_validation"))
        for kind in kinds:
            key = memory_event_key(cfg, f"{update}:structured:{kind}") if managed_memory else f"{update}:structured:{kind}"
            memory.record(key, {**common, "kind": kind, "status": report["status"],
                "validation_mode": report.get("validation_mode", "replay_gated_v1"),
                "offline_checks_are_advisory": report.get("validation_mode") == "advisory_v1",
                "revision_trace": report.get("revision_trace"),
                "chain_links": [{"case_id": template, "report": str(destination / "report.json"),
                    "trial_id": report.get("trial_id"), "candidates": report.get("candidates"),
                    "diagnoses": [case for review in temporal_reviews
                        for case in review["diagnosis"]["cases"] if case["template_id"] == template]}
                    for template in catalog]})
        key = memory_event_key(cfg, f"{update}:structured:regression") if managed_memory else f"{update}:structured:regression"
        memory.record(key, {**common, "kind": "regression",
            "status": "reviewed", "regressions": [{"case_id": template, "trial_review": trial_review}
                for template in catalog]})
        ensure_frozen_method(cfg, output)
        if not cfg.get("agent_runtime"):
            write_json(destination / "report.json", report)
        return report
    proposal_schema = protocol.response_schema()
    if temporal:
        edit_schema = proposal_schema["properties"]["edits"]["items"]["properties"]
        reference_schema = {"type": "string", "enum": sorted(evidence)}
        edit_schema["evidence_refs"]["items"] = reference_schema
        edit_schema["checks"]["items"]["properties"]["evidence_ref"] = reference_schema
    write_json(destination / "response.schema.json", proposal_schema)
    last_error = None; report = None
    for attempt in range(cfg["feedback"].get("max_proposal_attempts", 3)):
        folder = destination / "attempts" / f"{attempt:02d}"
        folder.mkdir(parents=True, exist_ok=True)
        response_file = folder / "response.json"
        attempt_prompt = program_feedback_prompt(packet, last_error)
        (folder / "prompt.txt").write_text(attempt_prompt)
        if not response_file.exists():
            from . import agent_transport as transport
            images = [item["image_path"] for item in visual]
            command = transport.command(cfg["feedback"], schema=destination / "response.schema.json",
                                        response=response_file, workdir=folder, images=images)
            result = subprocess.run(command, input=transport.stdin(cfg["feedback"], attempt_prompt, images), text=True,
                                    capture_output=True, timeout=cfg["feedback"]["timeout_seconds"],
                                    **transport.process_options(cfg["feedback"], folder))
            (folder / "stdout.jsonl").write_text(result.stdout); (folder / "stderr.log").write_text(result.stderr)
            if result.returncode: raise RuntimeError("Program feedback provider failed; checkpoint and original constraints retained")
            transport.collect_response(cfg["feedback"], result.stdout, response_file)
        try:
            from . import agent_transport as transport
            if any(transport.tool_event(event) for event in transport.events((folder / "stdout.jsonl").read_text())):
                raise ValueError("Provider accessed evidence outside the frozen packet")
            response = read(response_file)
            revised, deltas = protocol.apply_response(response, descriptors, evidence)
            if deltas:
                after, candidate_episodes = protocol.replay(revised, reward, trajectories)
                validation = protocol.validate_revision(response, before, after, descriptors)
                write_json(folder / "candidate_descriptors.json", revised)
                write_json(folder / "candidate_diagnostics.json", candidate_episodes)
            else:
                validation = {"passed": True, "scope": "no_change", "online_learning_validated": False}
            write_json(folder / "validation.json", validation)
            if not validation["passed"]: raise ValueError(json.dumps(validation["errors"]))
            write_json(destination / "response.json", response)
            write_json(destination / "delta.json", deltas)
            write_json(destination / "validation.json", validation)
            write_json(destination / "candidate_descriptors.json", revised)
            report = {"update": update, "status": "accepted_for_trial" if deltas else "no_change",
                      "protocol": protocol.PROTOCOL, "method_hash": method_hash, "attempt": attempt,
                      "descriptors": str(destination / "candidate_descriptors.json"),
                      "parent_descriptor_hash": digest(descriptors), "descriptor_hash": digest(revised),
                      "reward_hash": digest(reward), "reward_code_changed": False, "native_success_changed": False,
                      "online_learning_validated": False, "feedback_schedule": saved.get("feedback_schedule"),
                      "evidence_window": packet.get("evidence_window")}
            break
        except (ValueError, KeyError, IndexError, TypeError, RuntimeError, jsonschema.ValidationError) as exc:
            last_error = {"attempt": attempt, "error_type": type(exc).__name__, "error": str(exc),
                          "proposal": response if 'response' in locals() else None}
            write_json(folder / "rejected.json", last_error)
    if report is None:
        report = {"update": update, "status": "rejected", "method_hash": method_hash, "reason": last_error,
                  "parent_descriptor_hash": digest(descriptors), "descriptor_hash": digest(descriptors),
                  "online_learning_validated": False}
    ensure_frozen_method(cfg, output)
    for kind in ("proposal", "offline_validation"):
        memory.record(f"{update}:{kind}", {**common, "kind": kind, "status": report["status"],
            "chain_links": [{"case_id": template, "report": str(destination / "report.json"),
                "summary": response.get("summary", "") if 'response' in locals() else "", "reason": last_error,
                "hypotheses": [e for e in response.get("edits", []) if e["template_id"] == template] if 'response' in locals() else []}
                            for template in catalog]})
    write_json(destination / "report.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--update", type=int, required=True)
    args = parser.parse_args()
    print(json.dumps(run_feedback(load(args.config), args.run, args.update), indent=2))
