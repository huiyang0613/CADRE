"""One task-local diagnosis of five complete recorded key-field/RGB timelines."""
from __future__ import annotations

import time
from pathlib import Path

import imageio.v2 as imageio
from PIL import Image, ImageDraw

from . import temporal_evidence as temporal
from .bounded_evidence import summarize, measure_request
from .config import digest


PROMPT = """Diagnose the earliest blocked EXISTING stage/event from exactly five
checkpoint recordings. Every recorded control step is supplied in the numerical
key-field timelines and consecutive video frame sheets, in chronological order.
Values in timelines are rounded to four decimals; constraints and initial geometry
are exact. Missing fields are unknown. Never claim omitted observations were read.
The final action component is positive=close, negative=open; measured aperture
can differ from the command. Link origins are not fingertip surface contacts.
Contact/hold flags alone do not prove load-bearing grasp; tipping is not lifting.
Separate the single recorded episode from each checkpoint's independent evaluation
sample count. An unattempted downstream stage is not evidence of faulty constraints.

Cover every stage. Separate physical observation, constraint judgment, hypothesis
and competing explanations. If behavior did not learn to close, say so; do not
invent a geometry defect. Constraints are editable ONLY inside existing events:
geometric relationships and additional judgment rules. Task/subtask types, event
types/order, dependencies, PPO, reward weights and native success remain fixed.
Do not replace grasping with pushing or loosen success just to relabel failures.
No old diagnosis, intervention or causal learning experiment is supplied.

Use the structured schema. case_id starts with task_id/stage_id/; template_id must
match that stage. blocked_condition.source is base or program, pointer is a real
JSON pointer into base_diagnostics or the effective program. Empty pointer means
unresolved localization. Base diagnostics use the /details/... prefix. Cite small
contiguous intervals within the five complete supplied timelines. Each interval
must include every evidence_ref in step order; the case references are their union.
The trajectory gives its evidence_ref_prefix: append the control_step integer.
Review every checkpoint in training_trend. additional_windows, physical_probes and
prior_issue_reviews MUST be empty: this is one diagnosis with no selection agent,
additional read rounds or physical probes. State remaining uncertainty. Answer in
Chinese, concise and concrete. Do not use tools.
"""

DEFINITION_PROMPT = PROMPT.replace(
    "geometric relationships and additional judgment rules.",
    "all internal definitions: geometry, predicates, temporal memory, thresholds,\n"
    "and continuous satisfaction/score expressions. Old predicates need not remain.").replace(
    "No old diagnosis, intervention or causal learning experiment is supplied.",
    "prior_trial_review contains the last trial's physical expectations and observed\n"
    "outcomes when available; it is historical context, not a causal experiment.").replace(
    "additional_windows, physical_probes and\nprior_issue_reviews MUST be empty",
    "additional_windows and physical_probes MUST be empty") + """
Use event_contracts and current_evaluator_source to relate observations to the
ACTUAL existing events and definitions. Locate the preceding event, the blocked
transition and the following event. Distinguish absent prerequisites, ineffective
geometry/continuous guidance and a policy that has not learned the behavior.
The goal is improved interaction, not merely detection of incorrect success labels.
An evidence-supported definition trial need not prove the old predicate is wrong.
Name a concrete possible definition change with expected physical transitions and
falsification; say which alternatives remain uncertain. Do not prescribe numbers
without evidence. Compare prior_trial_review predictions against current physical
events and native outcomes. Changing the score formula cannot itself prove gain.
Existing stage/event identities and order remain fixed. Timeline program event
diagnostics, when present, are current predicates; evaluator fields keep their own logic.
For every prior_issues entry, provide exactly one prior_issue_reviews entry with
its original case_id. Compare that old physical criterion with CURRENT supplied
evidence and mark resolved, unresolved or insufficient_evidence. A newly blocked
later event must not erase improvement at the earlier event. Empty prior_issues
requires empty prior_issue_reviews. These are observations, not causal proof.
"""


def frame_sheets(video, update, folder, tile=192, chunk_size=32):
    """Decode sequentially once, preserving every saved frame and its step label."""
    result, chunk, numbers = [], [], []
    decoder = imageio.get_reader(video["path"])
    decoded = 0
    try:
        for index, frame in enumerate(decoder):
            decoded += 1
            chunk.append(frame)
            numbers.append(video["first_control_step"] + index)
            if len(chunk) < chunk_size and decoded < video["frames"]:
                continue
            sheet = Image.new("RGB", (4 * tile, ((len(chunk) + 3) // 4) * (tile + 22) + 24))
            draw = ImageDraw.Draw(sheet)
            draw.text((3, 3), f"update={update}; consecutive recorded frames", fill="white")
            for i, (rgb, step) in enumerate(zip(chunk, numbers)):
                x, y = i % 4 * tile, 24 + i // 4 * (tile + 22)
                sheet.paste(Image.fromarray(rgb).resize((tile, tile)), (x, y))
                draw.text((x + 3, y + tile + 3), f"step={step}", fill="white")
            target = folder / f"video_{update:06d}_{numbers[0]:04d}_{numbers[-1]:04d}.png"
            sheet.save(target)
            result.append({"update": update, "task_id": video["task_id"],
                "control_steps": numbers, "image_path": str(target),
                "sha256": temporal.file_hash(target), "video": video["path"]})
            chunk, numbers = [], []
    finally:
        decoder.close()
    if decoded != video["frames"] or sum(len(s["control_steps"]) for s in result) != decoded:
        raise ValueError("Video frame count changed during diagnosis preparation")
    return result


def key_timeline(rows, before, descriptor, *, event_definitions=False):
    subjects = sorted({s["constraint"]["subject"] for s in descriptor["stages"]})
    fields = ("phase_index", "dependency_satisfied", "hold_valid", "alignment_error_m",
              "enclosure_valid", "closure_gate", "closure_travel_m", "bilateral_contact",
              "stable_grasp_steps_observed", "relative_motion_error_m", "lift_gate", "lift_m",
              "required_lift_m", "geometry_valid", "support_contact", "release_gate")
    if event_definitions:
        fields += ("approach_reward", "closure_reward", "hold_reward", "lift_reward",
                   "position_reward", "release_reward", "settling_reward")
    columns = ["control_step", "native_success", "action_7d_relative_OSC", "gripper.position", "gripper.aperture_fraction"]
    finger_fields = ("left_finger_body_position", "right_finger_body_position") if event_definitions else ()
    columns += ["gripper." + k for k in finger_fields]
    # Largest arm joint speed (rad/s): near 0 when the robot is static.
    robot = "robot" in rows[1]["state"]
    columns += ["robot.arm_joint_speed_max"] if robot else []
    columns += [f"body.{body}.{key}" for body in subjects for key in ("position", "rotation", "left_contact", "right_contact")]
    diagnostic_fields = {}
    program_fields = {}
    for stage in descriptor["stages"]:
        sid = stage["id"]
        sample = before[rows[1]["evidence_ref"]]["stages"][sid].get("base_diagnostics", {})
        sample = sample.get("details", sample)
        diagnostic_fields[sid] = [k for k in fields[3:] if k in sample]
        columns += [f"{sid}.{key}" for key in ("score", "complete", *fields[:3])]
        columns += [f"{sid}.base.details.{key}" for key in diagnostic_fields[sid]]
        current = before[rows[1]["evidence_ref"]]["stages"][sid].get("program_diagnostics", {}).get("diagnostics", {})
        program_fields[sid] = sorted(k for k in current if k.startswith("event_")) if event_definitions else []
        columns += [f"{sid}.program.diagnostics.{key}" for key in program_fields[sid]]

    def rounded(value):
        if isinstance(value, dict): return {k: rounded(v) for k, v in value.items()}
        if isinstance(value, list): return [rounded(v) for v in value]
        return round(value, 4) if type(value) is float else value

    timeline = []
    prefix = rows[1]["evidence_ref"].rsplit(":", 1)[0] + ":"
    for row in rows[1:]:
        if row["evidence_ref"] != prefix + str(row["control_step"]):
            raise ValueError("Unexpected trajectory evidence reference format")
        state = row["state"]
        gripper = state["gripper"]
        values = [row["control_step"], row.get("native_success"), row.get("action"),
                  gripper.get("position"), gripper.get("aperture_fraction")]
        values += [gripper.get(k) for k in finger_fields]
        if robot:
            values.append(max(map(abs, state["robot"]["arm_joint_velocity"])))
        for body in subjects:
            physical = state["bodies"][body]
            contacts = state.get("finger_contacts", {}).get(body, {})
            values += [physical.get("position"), physical.get("rotation"), contacts.get("left"), contacts.get("right")]
        for stage in descriptor["stages"]:
            m = before[row["evidence_ref"]]["stages"][stage["id"]]
            base = m.get("base_diagnostics", {})
            base = base.get("details", base)
            gates = m.get("diagnostics", {})
            values += [m["score"], m["complete"], *[gates.get(k) for k in fields[:3]],
                       *[base.get(k) for k in diagnostic_fields[stage["id"]]]]
            current = m.get("program_diagnostics", {}).get("diagnostics", {})
            values += [current.get(k) for k in program_fields[stage["id"]]]
        timeline.append(rounded(values))
    return {"columns": columns, "rows": timeline, "rounding_decimals": 4,
            "evidence_ref_prefix": prefix}


def prepare_reviews(cfg, destination, descriptors, trajectories, before, episodes, histories, memory):
    if len(histories) != 5:
        raise ValueError("Five-episode diagnosis requires exactly five verified checkpoints")
    reviews, evidence, visual, coverages = [], {}, [], []
    event_definitions = cfg["feedback"].get("revision_scope") == "fixed_event_definitions_v2"
    prompt = DEFINITION_PROMPT if event_definitions else PROMPT
    for index, (task, descriptor) in enumerate(descriptors.items()):
        started = time.monotonic()
        folder = Path(destination) / "temporal_reviews" / f"task_{index:03d}"
        folder.mkdir(parents=True, exist_ok=True)
        videos = {h["report"]["update"]: next(v for v in h["manifest"]["videos"] if v["task_id"] == task)
                  for h in histories}
        checkpoints, sheets, task_evidence, windows = [], [], {}, []
        for h in histories:
            update = h["report"]["update"]
            video = videos[update]
            rows = trajectories[video["trajectory"]]
            evaluation = next(t for t in h["report"]["tasks"] if t["task_id"] == task)
            checkpoints.append({"update": update, "summary": summarize(rows, before, descriptor, evaluation),
                "trajectory": key_timeline(rows, before, descriptor, event_definitions=event_definitions),
                "initial_state": temporal.exact_evidence(rows[0], {"stages": {}}, descriptor)["state"],
                "stage_opportunities": temporal.stage_opportunities(rows, before, descriptor),
                "evaluation_results": evaluation})
            sheets.extend(frame_sheets(video, update, folder))
            windows.append({"update": update, "control_steps": [r["control_step"] for r in rows[1:]]})
            for row in rows[1:]:
                task_evidence[row["evidence_ref"]] = temporal.exact_evidence(row, before[row["evidence_ref"]], descriptor)
        packet = {"reading_protocol": "five_episode_direct_v1", "diagnosis_mode": "structured_v1",
            "task_id": task, "instruction": descriptor.get("instruction", ""),
            "task_types": descriptor.get("task_types", []), "stages": descriptor["stages"],
            "checkpoint_updates": sorted(videos), "checkpoints": checkpoints,
            "visual_observations": sheets, "prior_issues": [],
            "independent_success": histories[-1]["report"].get("native_success_contracts", {}).get(task),
            "scope": "Five full key-field trajectories and every recorded RGB frame. No old diagnoses or expression trees per step."}
        if event_definitions:
            from .event_definition_revision import event_contracts, evaluator_source
            packet.update(event_contracts=event_contracts({task: descriptor}),
                current_evaluator_source=evaluator_source(),
                prior_trial_review=[m["regressions"] for m in memory if m.get("status") == "current_trial_review"],
                scope="Five full key-field/RGB timelines, current event definitions and last trial outcomes.")
            packet["prior_issues"] = [c for trial in packet["prior_trial_review"]
                                      for c in trial.get("prior_cases", []) if c.get("task_id") == task]
        prior_issues = packet["prior_issues"]
        schema = temporal.structured_diagnosis_schema(prior_issue_ids=[c["case_id"] for c in prior_issues])
        for key in ("additional_windows", "physical_probes"):
            schema["properties"][key]["maxItems"] = 0

        def validate(response):
            temporal.validate_structured_diagnosis(response, descriptor, videos, trajectories,
                task_evidence, windows, cfg["temporal_evidence"], {}, prior_issues)
            if response["additional_windows"] or response["physical_probes"]:
                raise ValueError("Five-episode diagnosis has no additional read/probe rounds")

        metrics = {**measure_request(prompt + "\nINPUT:\n" + temporal.encode_candidate_packet(packet), schema),
            "image_count": len(sheets), "trajectory_steps_supplied": len(task_evidence),
            "saved_frames_supplied": sum(len(s["control_steps"]) for s in sheets),
            "preparation_seconds": time.monotonic() - started}
        temporal.write(folder / "metrics.json", metrics)
        called = time.monotonic()
        try:
            response = temporal.call_agent(cfg, folder / "diagnosis", prompt, packet, schema,
                                           [s["image_path"] for s in sheets], validate)
        finally:
            metrics.update(diagnosis_seconds=time.monotonic() - called, total_seconds=time.monotonic() - started)
            temporal.write(folder / "metrics.json", metrics)
        coverage = {"task_id": task, "reading_protocol": "five_episode_direct_v1",
            "checkpoint_updates": sorted(videos), "trend_checkpoint_updates": sorted(videos),
            "numeric_timeline_steps": len(task_evidence), "exact_window_frames": metrics["saved_frames_supplied"],
            "unique_exact_states": len(task_evidence), "windows": windows,
            "stage_opportunities": [{"update": c["update"], "stages": c["stage_opportunities"]} for c in checkpoints],
            "all_saved_frames_supplied": True, "physical_probes_executed": 0,
            "evidence_requests": [], "omitted_numeric_fields": "Fields outside the declared key timeline columns"}
        review = {"task_id": task, "diagnosis": response, "coverage": coverage,
                  "probe_requests": [], "evidence_requests": []}
        temporal.write(folder / "coverage.json", coverage)
        temporal.write(folder / "structured_review.json", review)
        reviews.append(review); coverages.append(coverage); evidence.update(task_evidence); visual.extend(sheets)
    temporal.write(Path(destination) / "temporal_review.json", {"diagnosis_mode": "structured_v1",
        "reviews": reviews, "archive_hashes": [digest(h["manifest"]) for h in histories]})
    return reviews, evidence, visual, coverages
