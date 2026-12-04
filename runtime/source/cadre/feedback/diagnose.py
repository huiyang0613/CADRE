"""Deterministic evidence triage, not an autonomous causal diagnosis agent."""

from __future__ import annotations

from collections import defaultdict
import copy
import json
from pathlib import Path


EPISODE_FIELDS = {
    "task_id", "update", "episode_id", "world", "init_index", "return", "steps", "native_success",
    "native_final_success", "native_max_streak", "reward_goal_confirmed",
    "stage_complete", "max_stage_scores", "physical_failure", "reward_version",
}


def _check_scope(value, excluded):
    """Reject a nested target-task reference rather than silently leaking it."""
    if isinstance(value, dict):
        for key, item in value.items():
            _check_scope(key, excluded)
            _check_scope(item, excluded)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _check_scope(item, excluded)
    elif isinstance(value, str) and any(task in value for task in excluded):
        raise ValueError("Transfer-task data cannot enter feedback context")


def _source_rows(path, selected, excluded, *, episode=False):
    if not path.is_file():
        return []
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("task_id") not in selected:
                continue
            _check_scope(record, excluded)
            if episode:
                record = {key: item for key, item in record.items() if key in EPISODE_FIELDS}
            rows.append({**record, "evidence_ref": f"{path.name}:{line_number}"})
    return rows


def evidence_packet(run_dir, feedback_task_ids, *, catalog=None, transfer_task_ids=()):
    """Extract explicit source tasks from mixed logs, without modifying any log.

    Only rows carrying a selected task_id are admitted. Unknown rows, aggregate
    training logs, evaluation summaries and checkpoint contents are excluded.
    """
    selected = tuple(feedback_task_ids)
    if not selected or len(selected) != len(set(selected)):
        raise ValueError("Feedback task IDs must be explicit, nonempty and unique")
    excluded = tuple(transfer_task_ids)
    if set(selected) & set(excluded):
        raise ValueError("Feedback and transfer tasks overlap")
    if catalog is not None:
        excluded = tuple(set(excluded) | (set(catalog.tasks) - set(selected)))
    run_dir = Path(run_dir).resolve()
    episodes = _source_rows(run_dir / "episodes.jsonl", set(selected), excluded, episode=True)
    streams = {}
    for name in ("steps", "states", "snapshots", "evidence"):
        rows = _source_rows(run_dir / f"{name}.jsonl", set(selected), excluded)
        if rows:
            streams[name] = rows
    descriptors = {}
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
    frozen_files = manifest.get("descriptor_files", {})
    for task in selected:
        if task in frozen_files:
            descriptor_path = Path(frozen_files[task])
            if not descriptor_path.is_absolute():
                descriptor_path = run_dir / descriptor_path
            descriptors[task] = json.loads(descriptor_path.read_text(encoding="utf-8"))
        elif catalog is not None:
            spec = catalog.tasks[task]
            descriptors[task] = copy.deepcopy(spec.descriptor)
        if task in descriptors and task in manifest.get("descriptors", {}):
            from ..tasks import content_hash

            if content_hash(descriptors[task]) != manifest["descriptors"][task]:
                raise ValueError("Source descriptor differs from the frozen run; supply its recorded descriptor file")
    packet = {
        "schema_version": "cadre.feedback_evidence.v1",
        "feedback_task_ids": list(selected),
        "episodes": episodes,
        "streams": streams,
        "descriptors": descriptors,
        "evidence_scope": "source_tasks_only",
    }
    if "reward_config" in manifest:
        packet["reward_config"] = manifest["reward_config"]
        packet["reward_hash"] = manifest.get("reward_hash")
        version = manifest["reward_config"]["version"]
        if any(row.get("reward_version") != version for row in episodes):
            raise ValueError("Source evidence reward version differs from the frozen run")
    _check_scope(packet, excluded)
    return packet


def _relations(descriptor):
    return sorted({stage["constraint"]["operator"] for stage in descriptor.get("stages", [])})


def diagnose(packet, *, repeated_min=2, stable_steps=3):
    """Flag observable disagreements and ambiguities; never modify rewards."""
    if packet.get("schema_version") != "cadre.feedback_evidence.v1":
        raise ValueError("Unsupported evidence packet")
    selected = set(packet["feedback_task_ids"])
    if any(row.get("task_id") not in selected for row in packet["episodes"]):
        raise ValueError("Evidence packet contains a task outside feedback scope")
    if repeated_min < 1 or stable_steps < 1:
        raise ValueError("Triage repetition and stability counts must be positive")
    grouped = defaultdict(list)
    for row in packet["episodes"]:
        grouped[row["task_id"]].append(row)
    descriptor_relations = {task: _relations(descriptor) for task, descriptor in packet.get("descriptors", {}).items()}
    relation_tasks = defaultdict(list)
    for task, relations in descriptor_relations.items():
        for relation in relations:
            relation_tasks[relation].append(task)
    findings, summaries = [], []
    for task in packet["feedback_task_ids"]:
        episodes = grouped[task]
        cases = {
            "reward_goal_without_native_success": [r for r in episodes if r.get("reward_goal_confirmed") and r.get("native_success") is False],
            "native_stable_without_reward_goal": [r for r in episodes if r.get("native_max_streak", 0) >= stable_steps and not r.get("reward_goal_confirmed")],
            "physical_failure": [r for r in episodes if r.get("physical_failure")],
            "no_observed_progress": [r for r in episodes if not r.get("native_success") and not any(r.get("stage_complete", []))],
        }
        summaries.append({"task_id": task, "episodes": len(episodes), "reward_versions": sorted({r["reward_version"] for r in episodes if "reward_version" in r}), "case_counts": {name: len(rows) for name, rows in cases.items()}})
        for case, rows in cases.items():
            if not rows:
                continue
            repeated = len(rows) >= repeated_min
            if case == "physical_failure":
                scope = "observation_or_controller"
                alternatives = ["controller instability", "invalid physical observation", "simulator or reset failure"]
            elif case == "no_observed_progress":
                scope = "insufficient_evidence"
                alternatives = ["insufficient exploration", "task interference or policy capacity", "observation or controller error", "reward deficiency"]
            else:
                scope = "shared_constraint" if repeated else "insufficient_evidence"
                alternatives = ["object binding or coordinate error", "native predicate differs from stricter physical completion rules", "temporal stability or release evidence differs", "shared reward operator error"]
            relations = descriptor_relations.get(task, [])
            findings.append({
                "task_id": task, "case": case, "scope": scope,
                "repeated": repeated, "count": len(rows),
                "evidence": [r["evidence_ref"] for r in rows],
                "candidate_relations": relations,
                "shared_source_scope": {relation: sorted(relation_tasks[relation]) for relation in relations},
                "alternative_explanations": alternatives,
                "causal_diagnosis": "unresolved",
                "automatic_change": False,
                "required_validation": ["inspect per-step physical evidence and bindings", "check independent predicate semantics", "offline consistency and equal-budget forked PPO evaluation"],
            })
    return {
        "schema_version": "cadre.feedback_triage.v1",
        "method": "deterministic_triage",
        "feedback_task_ids": packet["feedback_task_ids"],
        "task_summaries": summaries,
        "shared_relation_scope": {relation: sorted(tasks) for relation, tasks in relation_tasks.items()},
        "findings": findings,
        "limitations": ["Observable disagreement is not causal evidence.", "This implementation does not invoke an LLM or automatically propose code changes.", "Transfer-task results are excluded from diagnosis."],
    }


def physical_state(record):
    """Restore the portable full-state recorder format for offline predicates.

    No physics is integrated here: this only re-evaluates recorded evidence.
    """
    import numpy as np

    state = copy.deepcopy(record)
    required = {"bodies", "sites", "gripper", "joints", "finger_contacts", "contacts", "support_contacts"}
    if not required <= set(state):
        raise ValueError("Full physical state is required for constraint replay")
    for group in ("bodies", "sites"):
        for fields in state[group].values():
            for key, value in fields.items():
                if isinstance(value, list):
                    fields[key] = np.asarray(value, dtype=float)
    for group in ("gripper", "robot", "action"):
        for key, value in state.get(group, {}).items():
            if isinstance(value, list):
                state[group][key] = np.asarray(value, dtype=float)
    for group in ("contacts", "support_contacts"):
        pairs = state[group]
        if isinstance(pairs, list):
            state[group] = {tuple(row["pair"]) for row in pairs if row["contact"]} if pairs and isinstance(pairs[0], dict) else {tuple(row) for row in pairs}
    return state


def replay_constraint_trajectory(descriptor, reward, rows):
    """Execute the same frozen predicates and phase history on saved states."""
    from ..rewards.reward import RewardSession

    if len(rows) < 2 or rows[0].get("control_step", rows[0].get("step")) != 0:
        raise ValueError("Constraint replay needs the initial state and subsequent control steps")
    session = RewardSession(descriptor, reward)
    session.reset(physical_state(rows[0]["state"]))
    results, previous = [], 0
    for row in rows[1:]:
        step = row.get("control_step", row.get("step"))
        if type(step) is not int or step != previous + 1:
            raise ValueError("Full constraint evidence must contain every consecutive control step")
        _, info = session.step(physical_state(row["state"]))
        results.append({"evidence_ref": row["evidence_ref"], "control_step": step,
                        "constraints": info["constraints"],
                        "completed_stages": info["completed_stages"],
                        "instant_goal_satisfied": info["instant_goal_satisfied"]})
        previous = step
    return results


def balanced_source_evidence(rows, limit=50):
    """Round-robin tasks, initial states, stages and separated event times."""
    import itertools
    grouped = defaultdict(lambda: defaultdict(list))
    for row in rows:
        grouped[row["task_id"]][row.get("independent_initial", row["trajectory"])].append(row)
    task_rows = []
    def spread(values):
        stages = defaultdict(list)
        for row in values:
            stages[row.get("stage_id", "")].append(row)
        ordered = []
        for stage_rows in stages.values():
            stage_rows.sort(key=lambda row: (row.get("update", 0), row.get("control_step", 0)))
            peak = max(range(len(stage_rows)), key=lambda i: (bool(stage_rows[i].get("complete")),
                       stage_rows[i].get("score", 0), stage_rows[i].get("control_step", 0)))
            indices = [peak, len(stage_rows) - 1, 0, len(stage_rows) // 2]
            indices.extend(range(len(stage_rows) - 1, -1, -1))
            seen, selected = set(), []
            for index in indices:
                if index not in seen:
                    selected.append(stage_rows[index]); seen.add(index)
            ordered.append(selected)
        return [row for group in itertools.zip_longest(*ordered) for row in group if row is not None]
    for initial_groups in grouped.values():
        # Preserve task balance while exposing the strongest contradiction in
        # each independent initial state before redundant low-score frames.
        initial_rows = sorted(initial_groups.values(), key=lambda values: max(
            (bool(row.get("complete")), row.get("score", 0)) for row in values), reverse=True)
        task_rows.append([row for values in itertools.zip_longest(*(spread(values) for values in initial_rows))
                          for row in values if row is not None])
    return [row for values in itertools.zip_longest(*task_rows)
            for row in values if row is not None][:limit]


def phase_order_witnesses(descriptor, reward, rows):
    """Conservative physical prerequisite witnesses, independent of a candidate.

    Absence of any simultaneous object contact and sufficient lift proves that
    a grasp prerequisite has not occurred. A stronger stable contact/lift and
    relative-pose witness establishes acquisition. Borderline acquisitions and
    unsupported prerequisite operators remain unknown. Neither the proposed
    flag nor replayed dependency_satisfied enters this oracle.
    """
    import numpy as np

    stages = {stage["id"]: stage for stage in descriptor["stages"]}
    states = [physical_state(row["state"]) for row in rows]
    histories, result = {}, {}
    for sid, stage in stages.items():
        c = stage["constraint"]
        if c["operator"] != "grasp_lift":
            continue
        corners = np.asarray(states[0]["bodies"][c["subject"]]["corners"])
        histories[sid] = {"initial_bottom": float(corners[:, 2].min()),
                          "initial_height": float(np.ptp(corners[:, 2])),
                          "possible_acquisition": False, "confirmed_acquisition": False,
                          "stable": 0, "open_seen": False, "previous_relative": None,
                          "previous_contact": False}
    for index, (row, state) in enumerate(zip(rows, states)):
        labels = {}
        for sid, history in histories.items():
            c = stages[sid]["constraint"]; contract = c.get("phase_contract", {})
            body = state["bodies"][c["subject"]]
            fingers = state["finger_contacts"][c["subject"]]
            touched = bool(fingers["left"] or fingers["right"])
            aperture = float(state["gripper"]["aperture_fraction"])
            lift = float(np.asarray(body["corners"])[:, 2].min()) - history["initial_bottom"]
            threshold = max(contract.get("lift_min_m", .01),
                            contract.get("lift_fraction", .25) * history["initial_height"])
            relative = np.asarray(body["rotation"]).T @ (np.asarray(state["gripper"]["position"]) - np.asarray(body["position"]))
            drift = (float(np.linalg.norm(relative - history["previous_relative"]))
                     if history["previous_relative"] is not None else 0.)
            history["previous_relative"] = relative
            # A previous acquisition is a historical fact, not evidence that
            # a new touch after a drop has reacquired the object. Require a
            # fresh opening observation after loss before confirming another
            # sustained closed grasp; borderline recovery remains unknown.
            if history["previous_contact"] and not touched:
                history["open_seen"] = False
            history["previous_contact"] = touched
            history["open_seen"] |= aperture >= contract.get("open_min_fraction", .8)
            possible = touched and lift >= threshold
            history["possible_acquisition"] |= possible
            strict = (possible and aperture < min(.7, contract.get("close_max_fraction", .75))
                      and drift <= min(.002, contract.get("relative_motion_tolerance_m", .015))
                      and (history["open_seen"] or not contract.get("require_open_before_close", True)))
            history["stable"] = history["stable"] + 1 if strict else 0
            # Include the original stage-confirmation dwell; allow ambiguous
            # acquisition/release boundaries to remain unlabelled.
            required = int(contract.get("stable_grasp_steps", 3)) + int(reward["stable_steps"]) - 1
            history["confirmed_acquisition"] |= history["stable"] >= required
            label = False if not history["possible_acquisition"] else None
            if history["stable"] >= required:
                label = True
            # Once a physical acquisition was confirmed, released states are
            # deliberately unknown here. Frozen terminal geometry is checked
            # separately, and replay must preserve an already valid goal.
            labels[sid] = {"satisfied": label, "contact": touched, "lift_m": lift,
                           "required_lift_m": threshold, "stable_contact_lift_steps": history["stable"],
                           "possible_acquisition_seen": history["possible_acquisition"],
                           "confirmed_acquisition_seen": history["confirmed_acquisition"]}
        if index == 0:
            continue
        for sid, stage in stages.items():
            dependencies = stage.get("depends_on", [])
            if not dependencies:
                continue
            witnesses = {dep: labels.get(dep, {"satisfied": None, "reason": "unsupported prerequisite operator"})
                         for dep in dependencies}
            values = [value["satisfied"] for value in witnesses.values()]
            satisfied = False if any(value is False for value in values) else (True if all(value is True for value in values) else None)
            result[(row["evidence_ref"], sid)] = {"dependencies_satisfied": satisfied,
                "dependencies": witnesses, "rule": "frozen_graph_raw_contact_lift_history.v2"}
    return result


def diagnose_phase_trajectories(descriptors, reward, trajectories, *, min_evidence=3):
    """Group physical interaction evidence by shared template, with uncertainty.

    Failed episodes alone never establish that a constraint is defective.
    Full-state replay detects observable predicate disagreements and records
    alternative explanations rather than assigning unsupported causality.
    """
    groups, replayed, errors = defaultdict(list), {}, []
    for identity, rows in trajectories.items():
        task = rows[0]["task_id"]
        from ..tasks import content_hash
        initial_id = rows[0].get("init_index")
        if initial_id is None:
            initial_id = content_hash(rows[0]["state"])
        independent_initial = f"{task}|{initial_id}"
        try:
            replay = replay_constraint_trajectory(descriptors[task], reward, rows)
        except (ValueError, KeyError, TypeError, RuntimeError) as error:
            errors.append({"trajectory": identity, "reason": str(error), "scope": "observation_or_replay"})
            continue
        replayed[identity] = replay
        stage_map = {stage["id"]: stage["constraint"] for stage in descriptors[task]["stages"]}
        order = phase_order_witnesses(descriptors[task], reward, rows)
        recorded = {row["evidence_ref"]: row for row in rows}
        for measured in replay:
            for stage_id, result in measured["constraints"].items():
                constraint = stage_map[stage_id]
                contract = constraint.get("phase_contract")
                if not contract:
                    continue
                details = result.get("details", {})
                kinds = []
                if details.get("premature_closure") and not details.get("completion_retained", False):
                    kinds.append("premature_closure_during_approach")
                if details.get("lost_hold") and not details.get("completion_retained", False):
                    kinds.append("holding_relation_lost")
                raw_complete = details.get("raw_complete", result["complete"])
                if raw_complete and details.get("hold_valid") is False and constraint["operator"] == "grasp_lift":
                    kinds.append("grasp_complete_without_current_hold")
                if result["complete"] and details.get("footprint_error_m", 0) > contract.get("footprint_tolerance_m", float("inf")):
                    kinds.append("placement_complete_outside_footprint")
                witness = order.get((measured["evidence_ref"], stage_id))
                if witness and witness["dependencies_satisfied"] is False and result["score"] > 1e-6:
                    kinds.append("stage_credit_without_physical_prerequisite")
                raw = recorded[measured["evidence_ref"]]
                if result["score"] >= .5 and raw.get("native_success") is False:
                    kinds.append("high_stage_score_without_native_success")
                if raw.get("native_success") is True and measured.get("instant_goal_satisfied") is False:
                    kinds.append("native_success_without_final_constraint")
                if measured.get("instant_goal_satisfied") and raw.get("native_success") is False:
                    kinds.append("final_constraint_without_native_success")
                for kind in kinds:
                    groups[(contract["template_id"], kind)].append({
                        "task_id": task, "trajectory": identity, "stage_id": stage_id,
                        "independent_initial": independent_initial,
                        "evidence_ref": measured["evidence_ref"], "control_step": measured["control_step"],
                        "update": raw.get("update", 0), "episode_fraction": measured["control_step"] / max(1, len(rows) - 1),
                        "score": result["score"], "complete": result["complete"], "details": details,
                        "phase_order_witness": witness,
                    })
    findings = []
    for (template, kind), rows in groups.items():
        episodes = sorted({row["independent_initial"] for row in rows})
        contradiction = kind in {"grasp_complete_without_current_hold", "placement_complete_outside_footprint",
                                 "stage_credit_without_physical_prerequisite"}
        findings.append({"template_id": template, "case": kind, "observations": len(rows),
                         "independent_episodes": len(episodes), "source_tasks": sorted({row["task_id"] for row in rows}),
                         "repeated": len(episodes) >= min_evidence,
                         "observable_predicate_contradiction": contradiction,
                         "causal_diagnosis": "unresolved",
                         "alternatives": ["policy has not learned the existing condition", "insufficient exploration",
                                          "physical measurement or binding error", "constraint condition is underspecified"],
                         "evidence": balanced_source_evidence(rows, 50), "automatic_change": False})
    return {"schema_version": "cadre.phase_diagnosis.v1", "method": "executable_state_replay",
            "findings": findings, "replay_errors": errors, "replayed_trajectories": len(replayed),
            "limitations": ["Fixed-trajectory re-evaluation does not measure learning improvement.",
                            "No counterfactual simulator intervention is performed by this workflow."]}, replayed
