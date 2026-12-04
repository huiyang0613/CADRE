"""Temporal evidence transport; constraint programs and their validator are reused.

Every evaluation keeps all physical trajectories and one continuous RGB replay
per task. Task-local agents first inspect the learning timeline, then request a
contiguous synchronized window at EVERY checkpoint. A shared-program proposal
uses those grounded diagnoses. No fabricated historical states or checkpoint
substitution, and no claim that sampled images equal watching a complete video.
"""
from __future__ import annotations

import copy
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import time

from . import agent_transport
from .config import path, read, digest, native_namespace
from cadre.feedback.stage_interface import template_id


SELECT_PROMPT = """Select evidence for diagnosis, do not revise constraints yet.
You receive the same task at successive policy checkpoints: full per-step numeric
timelines for the RGB episode, summaries of recorded trajectories, independent
success outcomes from all evaluation attempts, and evenly spaced
RGB overviews. Compare learning over time, locate the earliest stalled or wrongly
scored stage, and choose ONE contiguous window at EACH checkpoint for detailed
inspection. Prioritize gripper opening/closure, contact, relative motion, stage
transitions, success/score contradictions. Do not infer that a native success
necessarily involved grasping. start_step is a control step, not a video index.
The selection is your hypothesis, not a diagnosis. Return only the supplied schema.
Do not use tools. The next pass will supply exact synchronized states and every
RGB frame in each selected window. Other episodes have state but no RGB; do not
pretend to have visually inspected them. Rounded timeline values are for selection
only; exact selected measurements will follow.
"""

DIAGNOSE_PROMPT = """Diagnose this task across all supplied training checkpoints.
You now have exact physical states, action vectors, interpreter measurements and
EVERY RGB frame in each requested contiguous window, plus earlier learning
timelines and episode summaries. Every stage must receive a disposition; separate
measured observation, alternative causes, and a proposed constraint hypothesis.
Reference only exact evidence_ref entries in physical_evidence, never invent
sensors, contact normals, fingertip offsets or unobserved events. Images outside
the inspected windows/overviews have been archived but are NOT claimed viewed.
Native outcomes are fixed and distinct from phase completion. Recommend changes
to shared templates, not object-specific fixes. No changes to PPO, native success,
the observation API, global reward sum or interpreter. Include a regression
criterion for subsequent training, without claiming offline evidence proves a
learning improvement. Diagnose all stages even if only the first is blocked.
Return the supplied JSON schema, no tools. The shared revision agent will combine
this task with other tasks using the same constraint templates.
"""

EVIDENCE_ENCODING_NOTE = """physical_evidence may use dictionary_columns.v1. Its columns
are exact nested dictionary key paths. With varying_columns present, each row[j]
belongs to columns[varying_columns[j]]. constant_columns maps column-index strings
to exact values shared by every row; column_aliases maps a column-index string to
an earlier column index with exactly identical values in every row. Expand these
constants/aliases, then assign each column value at its key path to recover the
original observation. Without varying_columns, row[i] directly matches columns[i].
Vector/list values remain intact. The reserved
{__cadre_absent_field__:true} marker means the field is absent, not false or zero.
An empty key path represents an empty root dictionary. Every original value,
control step and diagnostic is retained; this is a lossless transport encoding.
"""

STRUCTURED_DIAGNOSE_PROMPT = """Diagnose physical/constraint consistency and learning
development for this task. Every checkpoint's complete numerical timeline is
included below, in temporal order, together with exact synchronized continuous
state/RGB windows. Evaluate the direction of learning over ALL checkpoint_updates;
one deterministic recorded episode at each checkpoint is a longitudinal sample,
not a population success estimate. Independent evaluation outcomes have their
own sample counts. A single failed attempt cannot establish physical infeasibility.

Cover every stage with at least one case. A blocked condition being false does
not establish an incorrect constraint: inspect prerequisites, action opportunity,
physical outcomes and alternative upstream/learning causes. Separate physical
observation, evaluator judgment, hypothesis and uncertainty. classification is
diagnostic only and never selects an allowed edit taxonomy. Use constraint_mismatch
only when measured physical evidence supports an inconsistency; use unresolved
when the distinguishing evidence is missing. Do not equate task native success
with a prescribed grasp or any intermediate phase.

For every entry in prior_issues, provide exactly one prior_issue_reviews entry by
its original case_id. Judge that specific physical issue and blocked condition
against current continuous evidence, using resolution resolved, unresolved, or
insufficient_evidence. A different remaining blockage in the same stage does not
make an earlier issue unresolved: closure can improve while lifting still stalls.
criterion_comparison must explain the old physical/constraint criterion and what
the current evidence says about it. Cite only currently supplied evidence_refs.
Empty prior_issues requires an empty review list. Treat these judgments as
observational; an unexecuted or deferred physical probe supplies no new evidence.

stage_opportunities reports actual recorded dependency gates, with unknown counts
where the evaluator did not expose a gate. A downstream stage whose gate never
opened is not itself established as the root cause. Inspect its upstream dependencies.
Do not infer opportunities or gate counts from score/complete alone.

case_id must start with task_id/stage_id/. template_id must be the stage's shared
template. blocked_condition.source is program or base. A program pointer is a
JSON pointer into that stage's effective program (identity_program if absent);
a base pointer is into that stage's base_diagnostics on a cited state (fallback:
diagnostics for old recordings). Use program_diagnostics.expression_trace, whose
JSON-pointer keys hold values actually computed by the interpreter, to substantiate
claims about evaluated expressions. Program pointers must resolve to real program
paths; do not invent the value of an untraced expression or infer an internal false
condition just from a low output score. A missing value remains unobserved. Legacy
base_diagnostics are also evaluator outputs, not independent physical ground truth:
compare both diagnostic families against the original measured state and actions.
The empty pointer denotes the whole evaluator when finer localization is unresolved.
Report the observed and expected meanings.
Every evidence_window must describe a contiguous interval already supplied in
selected_windows, with ALL its exact evidence_ref values in step order. The case's
evidence_refs is the union of those intervals. Do not invent observations, sensors,
fingertip offsets, or uninspected events. base_diagnostics and program_diagnostics
remain separate measurements of the physical evidence.

If necessary, request additional_windows by checkpoint/update and start/end
control steps. These are reads from existing archived trajectories/videos, not
new experiments. Only the announced bounded rounds/windows can be supplied; list
remaining uncertainty if the budget is exhausted. A physical_probes request is
a proposed simulator intervention with explicit bounded actions, a prediction and
required observations. start_step is the state AFTER that archived control step;
the first intervention action takes place at start_step + 1. Actions use the CADRE
7D relative OSC convention; the final component is +1=close and -1=open. Do not
invent a different coordinate frame or action scale. No physical probe has been
executed by this review; requests are pending execution (or unavailable if disabled),
never evidence. A separate executor must verify state reproduction before reporting
paired baseline/intervention results. Do not claim to observe those results here.
The execution budget is shared across tasks; a valid request may be deferred when
other tasks use that budget. A deferred request supplies no physical evidence.
The starting step must be inside a continuous window cited by at least one case.
If it has not been inspected, request that additional window first and propose the
physical intervention in the subsequent diagnosis round.

Recommend shared-template hypotheses and subsequent online regression criteria.
Offline observations do not prove improved learning. PPO, native success, the
observation API, reward aggregation and interpreter are fixed. Answer the supplied
JSON schema using only the supplied packet, without tools.
""" + EVIDENCE_ENCODING_NOTE


def write(filename, value):
    from .feedback import write_feedback_json
    write_feedback_json(filename, value)


def file_hash(filename):
    h = hashlib.sha256()
    with open(filename, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""): h.update(block)
    return h.hexdigest()


def load_rows(filename):
    with gzip.open(filename, "rt") as stream:
        return [json.loads(line) for line in stream]


def expected_updates(cfg, update):
    options = cfg["temporal_evidence"]
    start = update - options["window_updates"]
    if start < 0 or update % options["every_updates"]:
        raise ValueError("Feedback must cover a complete temporal window")
    return list(range(start + options["every_updates"], update + 1, options["every_updates"]))


def archive_manifest(root, report, cfg):
    """Require complete trajectories and one-to-one video/step correspondence."""
    import imageio.v2 as imageio
    items, by_task, representative = [], {}, {}
    for filename in report["trajectories"]:
        rows = load_rows(filename)
        task = rows[0]["task_id"]
        steps = [r["control_step"] for r in rows]
        if steps != list(range(len(rows))) or len(rows) < 2:
            raise ValueError("Trajectory must retain initial state and every control step")
        if not (rows[-1].get("terminated") or rows[-1].get("truncated")):
            raise ValueError("Incomplete evaluation episode")
        if any(r["task_id"] != task or r["update"] != report["update"] for r in rows):
            raise ValueError("Mixed trajectory identity")
        prefix = f"update_{report['update']:06d}/{Path(filename).name}:"
        if any(r["evidence_ref"] != prefix + str(r["control_step"]) for r in rows):
            raise ValueError("Evidence IDs must include checkpoint, episode and control step")
        item = {"path": filename, "sha256": file_hash(filename), "task_id": task,
                "control_steps": len(rows) - 1, "initial_state_saved": True}
        items.append(item); by_task[task] = by_task.get(task, 0) + 1
        if Path(filename).name.endswith("episode_000.jsonl.gz"): representative[task] = item
    recorded_count = cfg.get("temporal_evidence", {}).get("recorded_episodes_per_task", cfg["eval_episodes"])
    if cfg.get('evaluation_recording', {}).get('all_cohorts'):
        # A final test runs no reset cohorts (see train.evaluate).
        cohorts = cfg.get('curriculum', {}).get('reset') and cfg.get('evaluation_pool') != 'test'
        recorded_count = cfg['eval_episodes'] * (2 if cohorts else 1)
    if by_task != {t: recorded_count for t in cfg["tasks"]}:
        raise ValueError("Recording does not cover the configured episodes for each task")
    videos = []
    for video in report["videos"]:
        reader = imageio.get_reader(video["path"])
        try: count = reader.count_frames()
        finally: reader.close()
        trajectory = representative[video["task_id"]]
        if video["first_control_step"] != 1 or count != trajectory["control_steps"]:
            raise ValueError("Video frames do not align with physical control steps")
        videos.append({**video, "sha256": file_hash(video["path"]), "frames": count,
                       "trajectory": trajectory["path"], "frame_stride": 1})
    if sorted(v["task_id"] for v in videos) != sorted(cfg["tasks"]):
        raise ValueError("Missing or duplicate task RGB replay")
    value = {"schema": "cadre.temporal_evidence.v1", "update": report["update"],
             "descriptor_hash": report["descriptor_hash"], "native_success_namespace": native_namespace(cfg),
             "checkpoint_sha256": file_hash(report["checkpoint"]),
             "report_hash": digest(report), "trajectories": items, "videos": videos,
             "policy_sampling": "deterministic", "video_episode_index": 0,
             "recorded_episodes_per_task": recorded_count,
             "evaluated_episodes_per_task": cfg["eval_episodes"],
             "initial_state_rgb_saved": False,
             "note": "Full episode until native termination/failure or horizon; no frame subsampling. "
                     "RGB belongs to fixed episode 0. Recording count is independent of success-rate evaluation sample count."}
    if report.get("evaluation_cohorts"):
        value["evaluation_cohorts"] = report["evaluation_cohorts"]
        value["evaluated_episodes_per_task_total"] = report["evaluation_cohorts"]["total_episodes_per_task"]
    write(root / "evidence_manifest.json", value)
    return value


def load_history(cfg, output, update, descriptors):
    """Fail on missing history, changed artifacts/objectives or reused evidence IDs."""
    from .placement_strategy import evidence_hashes, evidence_updates
    compatible_rewards = evidence_hashes(cfg, descriptors)
    histories, trajectories, refs = [], {}, set()
    if cfg.get("agent_runtime"):
        every = cfg["temporal_evidence"]["every_updates"]
        if update % every:
            raise ValueError("CADRE feedback requires an evaluation boundary")
        indexes = list(range(max(every, update-cfg["temporal_evidence"]["window_updates"]+every), update+1, every))
        indexes = sorted(set(indexes) | set(evidence_updates(cfg, descriptors, update)))
    else:
        indexes = expected_updates(cfg, update)
    skipped = []
    if cfg.get("agent_runtime"):
        if cfg["temporal_evidence"].get("history_sources"):
            raise ValueError("CADRE cannot inherit evidence from another run")
        current = cfg.get("_curriculum_feedback", {})
        # Reward interfaces use a canonical course_index (full_task = 3).
        # Evaluation records use the actual position in the versioned schedule.
        position = current.get("schedule_position", current.get("course_index"))
        courses = cfg.get("curriculum", {}).get("courses")
        if current and courses and (type(position) is not int or not 0 <= position < len(courses)
                or courses[position]["id"] != current.get("course")):
            from .feedback_errors import FeedbackImplementationError
            raise FeedbackImplementationError(
                "Feedback course context disagrees with the configured schedule: "
                f"course={current.get('course')}, schedule_position={position}",
                kind="feedback_course_context")
        selected = []
        for index in indexes:
            filename = path(output) / "evaluations" / f"update_{index:06d}" / "report.json"
            if not filename.exists():
                skipped.append({"update": index, "reason": "missing_report"})
                continue
            record = read(filename)
            course = record.get("curriculum", {})
            if record.get("descriptor_hash") not in compatible_rewards:
                skipped.append({"update": index, "reason": "different_reward"})
                continue
            if current and (course.get("course_index") != position or
                    course.get("course") != current.get("course") or
                    course.get("reset", {}).get("level_index") != (current.get("reset") or {}).get("level_index")):
                skipped.append({"update": index, "reason": "different_course_or_reset",
                    "expected_schedule_position": position, "actual_course_index": course.get("course_index"),
                    "expected_course": current.get("course"), "actual_course": course.get("course")})
                continue
            selected.append(index)
        if update not in selected or read(path(output) / 'evaluations' / f'update_{update:06d}' / 'report.json').get('descriptor_hash') != digest(descriptors):
            write(Path(cfg["_agent_feedback_dir"]) / "history_coverage.json",
                  {"selected_updates": selected, "excluded": skipped, "trigger_update": update,
                   "trigger_compatible": False})
            raise ValueError("Triggering evaluation is unavailable or incompatible")
        indexes = selected[-5:]
        # Every run is a fresh lineage: no evaluation history is inherited.
        write(Path(cfg["_agent_feedback_dir"]) / "history_coverage.json",
              {"selected_updates": indexes, "excluded": skipped, "inherited_history": False,
               "explicitly_imported_updates": [], "fork_receipt": None})
    for index in indexes:
        source_run = path(output)
        root = source_run / "evaluations" / f"update_{index:06d}"
        if not (root / "report.json").exists():
            sources = [path(s["run"]) for s in cfg["temporal_evidence"].get("history_sources", [])
                       if index <= s["through_update"]
                       and (path(s["run"]) / "evaluations" / f"update_{index:06d}" / "report.json").exists()]
            if len(sources) > 1: raise ValueError("Ambiguous inherited evaluation source")
            if sources:
                source_run = sources[0]; root = source_run / "evaluations" / f"update_{index:06d}"
        report = read(root / "report.json")
        manifest = read(root / "evidence_manifest.json")
        if report["update"] != index or manifest["report_hash"] != digest(report):
            raise ValueError("Temporal report provenance changed")
        if report["descriptor_hash"] not in compatible_rewards or report["native_success_namespace"] != native_namespace(cfg):
            raise ValueError("Temporal window mixes constraint versions or native success definitions")
        checkpoint = path(report["checkpoint"])
        # A report may name the mutable latest.pt. Only use the byte-identical
        # checkpoint archived at that update; never substitute a later policy.
        if checkpoint.name == "latest.pt":
            checkpoint = source_run / "checkpoints" / f"update_{index:06d}.pt"
        if manifest["checkpoint_sha256"] != file_hash(checkpoint):
            raise ValueError("Historical policy checkpoint changed")
        for item in [*manifest["trajectories"], *manifest["videos"]]:
            if file_hash(item["path"]) != item["sha256"]: raise ValueError("Temporal artifact changed")
        recorded_count = cfg["temporal_evidence"].get("recorded_episodes_per_task", cfg["eval_episodes"])
        selected = [item for item in manifest["trajectories"]
                    if int(Path(item["path"]).name.split("_episode_")[-1].split(".")[0]) < recorded_count]
        if any(sum(item["task_id"] == task for item in selected) != recorded_count for task in descriptors):
            raise ValueError("Historical recording does not cover the requested task episodes")
        for item in selected:
            rows = load_rows(item["path"])
            for row in rows:
                ref = row["evidence_ref"]
                if ref in refs: raise ValueError("Duplicate temporal evidence reference")
                refs.add(ref)
            trajectories[item["path"]] = rows
        histories.append({"report": report, "manifest": manifest,
                          "strategy_revision_replay": report['descriptor_hash'] != digest(descriptors),
                          "source_run": str(source_run), "verified_checkpoint": str(checkpoint),
                          "selected_trajectory_paths": [item["path"] for item in selected]})
    return histories, trajectories


def object_schema(properties):
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}


def selection_schema():
    return object_schema({"reason": {"type": "string"}, "windows": {"type": "array", "items": object_schema({
        "update": {"type": "integer"}, "start_step": {"type": "integer"}, "reason": {"type": "string"}})}})


def diagnosis_schema(evidence_refs=None):
    string = {"type": "string"}
    reference = {"type": "string", "enum": sorted(evidence_refs)} if evidence_refs else string
    return object_schema({"summary": string, "stages": {"type": "array", "items": object_schema({
        "stage_id": string, "blocked": {"type": "boolean"}, "observation": string,
        "evidence_refs": {"type": "array", "items": reference, "minItems": 1, "maxItems": 4},
        "alternative_causes": string, "constraint_hypothesis": string, "expected_online_effect": string})},
        "unavailable_measurements": {"type": "array", "items": string}})


def structured_diagnosis_schema(evidence_refs=None, prior_issue_ids=None):
    string = {"type": "string"}
    references = {"type": "array", "items": {"type": "string", "enum": sorted(evidence_refs)}
                  if evidence_refs else string, "minItems": 1}
    interval = {"update": {"type": "integer"}, "start_step": {"type": "integer"},
                "end_step": {"type": "integer"}}
    case = object_schema({"case_id": string, "stage_id": string, "template_id": string,
        "blocked": {"type": "boolean"},
        "classification": {"type": "string", "enum": ["physical_infeasible", "constraint_mismatch",
                                                        "policy_learning", "unresolved"]},
        "evidence_refs": references,
        "evidence_windows": {"type": "array", "minItems": 1,
                             "items": object_schema({**interval, "evidence_refs": references})},
        "blocked_condition": object_schema({"source": {"type": "string", "enum": ["program", "base"]},
                                             "pointer": string, "observed": string, "expected": string}),
        "physical_observation": string, "hypothesis": string, "alternative_causes": string,
        "expected_online_effect": string})
    prior_issue_ids = list(prior_issue_ids or [])
    prior_id = {"type": "string", "enum": prior_issue_ids} if prior_issue_ids else string
    return object_schema({"summary": string,
        "training_trend": object_schema({"checkpoint_updates": {"type": "array", "items": {"type": "integer"}},
            "direction": {"type": "string", "enum": ["improving", "plateau", "regressing", "mixed", "uncertain"]},
            "evidence": string, "uncertainty": string}),
        "cases": {"type": "array", "minItems": 1, "items": case},
        "prior_issue_reviews": {"type": "array", "minItems": len(prior_issue_ids), "maxItems": len(prior_issue_ids),
            "items": object_schema({"case_id": prior_id,
                "resolution": {"type": "string", "enum": ["resolved", "unresolved", "insufficient_evidence"]},
                "evidence_refs": references, "criterion_comparison": string})},
        "additional_windows": {"type": "array", "items": object_schema({**interval, "reason": string})},
        "physical_probes": {"type": "array", "items": object_schema({"update": {"type": "integer"},
            "start_step": {"type": "integer"}, "action_description": string, "reason": string,
            "actions": {"type": "array", "minItems": 1, "maxItems": 30,
                        "items": {"type": "array", "minItems": 7, "maxItems": 7,
                                  "items": {"type": "number", "minimum": -1, "maximum": 1}}},
            "prediction": string,
            "required_observations": {"type": "array", "items": string, "minItems": 1}})},
        "unavailable_measurements": {"type": "array", "items": string}})


def pack_evidence(records):
    """Lossless column encoding removes repeated dictionary keys, not observations."""
    def flatten(value, prefix=()):
        if isinstance(value, dict) and value:
            for key, item in value.items():
                yield from flatten(item, (*prefix, key))
        else:
            yield prefix, value
    if any(not isinstance(record, dict) for record in records):
        raise ValueError("Evidence records must be dictionaries")
    flattened = [dict(flatten(record)) for record in records]
    columns = sorted(set().union(*(set(row) for row in flattened)))
    absent = {"__cadre_absent_field__": True}
    constants, aliases, varying, observed = {}, {}, [], {}
    for index, column in enumerate(columns):
        values = [row.get(column, absent) for row in flattened]
        signatures = tuple(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
                           for value in values)
        if signatures in observed:
            aliases[str(index)] = observed[signatures]
        else:
            observed[signatures] = index
            if len(set(signatures)) == 1:
                constants[str(index)] = values[0]
            else:
                varying.append(index)
    return {"encoding": "dictionary_columns.v1", "lossless": True,
            "columns": [list(p) for p in columns],
            "constant_columns": constants, "column_aliases": aliases, "varying_columns": varying,
            "rows": [[row.get(columns[index], absent) for index in varying] for row in flattened]}


def unpack_evidence(encoded):
    """Audit helper; executable replay always uses complete original archives."""
    if isinstance(encoded, list):
        return encoded
    if encoded.get("encoding") != "dictionary_columns.v1":
        raise ValueError("Unknown evidence encoding")
    records = []
    for row in encoded["rows"]:
        indices = encoded.get("varying_columns", list(range(len(encoded["columns"]))))
        if len(row) != len(indices):
            raise ValueError("Column observation width mismatch")
        values = [{"__cadre_absent_field__": True} for _ in encoded["columns"]]
        for index, value in encoded.get("constant_columns", {}).items():
            values[int(index)] = value
        for index, value in zip(indices, row):
            values[index] = value
        for index, source in sorted(encoded.get("column_aliases", {}).items(), key=lambda entry: int(entry[0])):
            if not 0 <= source < int(index) < len(values):
                raise ValueError("Column aliases must refer to earlier real columns")
            values[int(index)] = values[source]
        result = {}
        for keys, value in zip(encoded["columns"], values):
            if value == {"__cadre_absent_field__": True}:
                continue
            if not keys:
                if value != {}:
                    raise ValueError("Empty evidence key path must represent an empty root dictionary")
                result = {}
                continue
            parent = result
            for key in keys[:-1]:
                parent = parent.setdefault(key, {})
            parent[keys[-1]] = value
        records.append(result)
    return records


_SHARED_REF = "__cadre_shared_value__"


def unpack_shared_values(envelope):
    """Restore losslessly interned JSON values; never evaluate generated code."""
    if envelope.get("encoding") != "shared_values.v1":
        raise ValueError("Unknown shared-value encoding")
    values, cache, pending = envelope["values"], {}, set()

    def restore(value):
        if isinstance(value, dict):
            if _SHARED_REF in value:
                index = value[_SHARED_REF]
                if (len(value) != 1 or type(index) is not int
                        or not 0 <= index < len(values) or index in pending):
                    raise ValueError("Invalid or cyclic shared-value reference")
                if index not in cache:
                    pending.add(index)
                    cache[index] = restore(values[index])
                    pending.remove(index)
                return copy.deepcopy(cache[index])
            return {key: restore(item) for key, item in value.items()}
        if isinstance(value, list):
            return [restore(item) for item in value]
        return value

    return restore(envelope["packet"])


_TABLE_KEY = "__cadre_table__"


def pack_tables(packet):
    """Lossless readable columns for uniform JSON rows; never round observations."""
    import itertools
    import math
    import os
    dump = lambda value: json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)

    def scalar_options(values):
        runs = [[len(list(group)), json.loads(value)]
                for value, group in itertools.groupby(values, key=dump)]
        options = [{"values": values}, {"runs": runs}]
        if len(runs) == 1:
            options.append({"constant": values[0]})
        if len(values) > 1 and all(type(v) is int for v in values):
            stride = values[1]-values[0]
            if all(v == values[0]+i*stride for i, v in enumerate(values)):
                options.append({"arithmetic": [values[0], stride]})
        if all(type(v) is str for v in values):
            prefix = os.path.commonprefix(values)
            if prefix:
                options.append({"prefix": prefix, "suffixes": [v[len(prefix):] for v in values]})
        return options

    def column(values):
        options = scalar_options(values)
        if all(type(v) is float and math.isfinite(v) and abs(v) <= 1e300 for v in values):
            integers = ["-0" if v == 0 and math.copysign(1, v) < 0 else round(v*10000) for v in values]
            # Four-decimal timeline values already exist in the source. This is
            # only an exact unit representation, never additional quantization.
            if dump([float(v)/10000 for v in integers]) == dump(values):
                options.extend({"decimal_scale": 10000, **item} for item in scalar_options(integers))
        return min(options, key=lambda value: len(dump(value)))

    def shape(value, leaves):
        if isinstance(value, dict) and value:
            return {key: shape(item, leaves) for key, item in value.items()}
        if isinstance(value, list) and value:
            return [shape(item, leaves) for item in value]
        leaves.append(value)
        return {"column": len(leaves)-1}

    def visit(value):
        if isinstance(value, dict):
            if _TABLE_KEY in value:
                raise ValueError("Reserved packed table marker in source packet")
            return {key: visit(item) for key, item in value.items()}
        if not isinstance(value, list):
            return value
        if len(value) >= 4 and all(isinstance(item, (dict, list)) for item in value):
            rows = []; layout = None
            for row in value:
                leaves = []; current = shape(row, leaves)
                if layout is not None and current != layout:
                    break  # Missing/null, nesting and array lengths stay distinct.
                layout = current; rows.append(leaves)
            else:
                columns, signatures = [], {}
                for cells in zip(*rows):
                    signature = dump(cells)
                    if signature in signatures:
                        columns.append({"alias": signatures[signature]})
                    else:
                        signatures[signature] = len(columns)
                        columns.append(column(list(cells)))
                packed = {_TABLE_KEY: {"row_count": len(rows), "layout": layout, "columns": columns}}
                if len(dump(packed)) < len(dump(value)):
                    return packed
        return [visit(item) for item in value]

    return visit(packet)


def unpack_tables(packet):
    """Exact transport audit; does not execute expressions or model output."""
    def visit(value):
        if isinstance(value, list):
            return [visit(item) for item in value]
        if not isinstance(value, dict):
            return value
        if _TABLE_KEY not in value:
            return {key: visit(item) for key, item in value.items()}
        if set(value) != {_TABLE_KEY}:
            raise ValueError("Invalid packed table envelope")
        table = value[_TABLE_KEY]; n = table["row_count"]; columns = []
        if type(n) is not int or n < 0:
            raise ValueError("Invalid row count")
        for specification in table["columns"]:
            if "alias" in specification:
                index = specification["alias"]
                if type(index) is not int or not 0 <= index < len(columns):
                    raise ValueError("Invalid table alias")
                cells = copy.deepcopy(columns[index])
            elif "constant" in specification:
                cells = [copy.deepcopy(specification["constant"]) for _ in range(n)]
            elif "values" in specification:
                cells = specification["values"]
            elif "runs" in specification:
                cells = []
                for count, item in specification["runs"]:
                    if type(count) is not int or count < 1 or len(cells)+count > n:
                        raise ValueError("Invalid table run")
                    cells.extend(copy.deepcopy(item) for _ in range(count))
            elif "arithmetic" in specification:
                start, stride = specification["arithmetic"]
                cells = [start+i*stride for i in range(n)]
            elif "prefix" in specification:
                cells = [specification["prefix"]+suffix for suffix in specification["suffixes"]]
            else:
                raise ValueError("Unknown table column")
            if len(cells) != n:
                raise ValueError("Table column length mismatch")
            if "decimal_scale" in specification:
                cells = [float(item)/specification["decimal_scale"] for item in cells]
            columns.append(cells)
        def restore(layout, row):
            if isinstance(layout, dict):
                if set(layout) == {"column"} and type(layout["column"]) is int:
                    return copy.deepcopy(columns[layout["column"]][row])
                return {key: restore(item, row) for key, item in layout.items()}
            return [restore(item, row) for item in layout]
        return [restore(table["layout"], row) for row in range(n)]
    return visit(packet)


TABLE_ENCODING_NOTE = """Lossless transport: __cadre_table__ replaces a uniform row array.
layout reproduces each original row; each {column:N} leaf reads columns[N] at that row.
constant repeats for row_count; values lists all rows; runs contains [count,value] consecutive runs;
arithmetic=[start,stride] gives start+row_index*stride; prefix+suffixes reconstructs exact strings;
alias reuses an earlier column. decimal_scale=10000 divides every encoded value by10000 as a float
('-0' preserves negative zero); this introduces no rounding. Arrays, booleans, nulls and absent keys
remain distinct. All supplied rows are retained. No time-delta decoding or opaque compression is used.
"""


def table_transport(packet):
    packed = pack_tables(packet)
    if digest(unpack_tables(packed)) != digest(packet):
        raise ValueError("CADRE transport round-trip changed source observations")
    return encode_candidate_packet({"transport_encoding": "cadre_tables.v1", "instructions": TABLE_ENCODING_NOTE,
                                    "packet": packed}, force=True)


def encode_candidate_packet(packet, *, force=False):
    """Intern repeated JSON subtrees without removing any evidence or history.

    Small requests keep their plain representation. The full packet
    remains the archived source of truth; this encoding is only for transport.
    """
    def dump(value):
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)

    raw = dump(packet)
    if len(raw) <= 850000 and not force:
        return raw
    from collections import Counter
    counts = Counter()

    def count(value):
        signature = dump(value)
        if len(signature) >= 128:
            counts[signature] += 1
        if isinstance(value, dict):
            if _SHARED_REF in value:
                raise ValueError("Reserved shared-value marker in source packet")
            for item in value.values():
                count(item)
        elif isinstance(value, list):
            for item in value:
                count(item)

    count(packet)
    indices, values = {}, []

    def encode(value, reference=True):
        signature = dump(value)
        if reference and counts[signature] > 1:
            if signature not in indices:
                indices[signature] = len(values)
                values.append(None)
                values[indices[signature]] = encode(value, reference=False)
            return {_SHARED_REF: indices[signature]}
        if isinstance(value, dict):
            return {key: encode(item) for key, item in value.items()}
        if isinstance(value, list):
            return [encode(item) for item in value]
        return value

    root = encode(packet)
    envelope = {"encoding": "shared_values.v1", "lossless": True,
        "instructions": "Read packet as the original input. Recursively replace each object "
            "{\"__cadre_shared_value__\":N} with values[N]; values may themselves contain references. "
            "This dictionary only shares identical JSON values. No states, conditions, numbers, "
            "time windows or histories are dropped. Emit original full evidence IDs in responses, "
            "never reference objects.",
        "values": values, "packet": root}
    if unpack_shared_values(envelope) != packet:
        raise ValueError("Shared-value transport did not preserve the complete input")
    packed = dump(envelope)
    return packed if len(packed) < len(raw) else raw


def reuse_archived_review(folder, prompt, packet, schema, images, validator):
    """Reuse a completed call only when its full evidence and prompt still match.

    Recovery may relocate generated images and links to immutable reports. Image
    bytes and resolved artifact targets, not their new display paths, define
    equality. This is a cache check, not candidate reward/learning validation.
    """
    import jsonschema
    pointer = folder / "cache_source.json"
    if not pointer.exists():
        return None
    source = path(read(pointer)["folder"])
    previous = read(source / "packet.json")
    old_schema = read(source / "response.schema.json")
    old_images = [v["image_path"] for v in previous.get("visual_observations", [])
                  + previous.get("selected_windows", [])]
    old_text = (source / "attempt_00" / "prompt.txt").read_text()
    if digest({"text": old_text, "images": [file_hash(f) for f in old_images],
               "schema": old_schema}) != read(source / "request_identity.json")["sha256"]:
        raise ValueError("Archived review request identity changed")
    old_prompt, encoded = old_text.split("\nINPUT:\n", 1)
    original = json.loads(encoded)
    if isinstance(original, dict) and original.get("encoding") == "shared_values.v1":
        original = unpack_shared_values(original)
    if isinstance(original.get("physical_evidence"), dict):
        original["physical_evidence"] = unpack_evidence(original["physical_evidence"])
        original.pop("evidence_encoding", None)
    if digest(original) != digest(previous):
        raise ValueError("Archived review packet differs from the transmitted evidence")

    def canonical(value, key=None):
        if isinstance(value, dict):
            return {k: canonical(v, k) for k, v in value.items()}
        if isinstance(value, list):
            return [canonical(v) for v in value]
        if isinstance(value, str):
            if key == "image_path":
                return {"image_sha256": file_hash(value)}
            if value.startswith("/") and len(value) < 4096 and Path(value).exists():
                return str(Path(value).resolve())
        return value

    if (old_prompt != prompt or old_schema != schema
            or [file_hash(f) for f in old_images] != [file_hash(f) for f in images]
            or digest(canonical(previous)) != digest(canonical(packet))):
        write(folder / "cache_reuse.json", {"status": "not_reused", "source": str(source),
                                           "reason": "Prompt, schema, images or evidence changed"})
        return None
    response = read(source / "response.json")
    attempts = [p.parent for p in source.glob("attempt_*/response.json")
                if digest(read(p)) == digest(response) and not (p.parent / "rejected.json").exists()
                and not (p.parent / "transport_error.json").exists()]
    if not attempts:
        raise ValueError("Archived response has no accepted provider attempt")
    for line in (attempts[-1] / "stdout.jsonl").read_text().splitlines():
        event = json.loads(line)
        if agent_transport.tool_event(event):
            raise ValueError("Archived diagnosis used tools outside the supplied evidence")
    jsonschema.validate(response, schema)
    validator(response)
    write(folder / "response.json", response)
    write(folder / "cache_reuse.json", {"status": "reused", "source": str(source),
        "source_request_sha256": read(source / "request_identity.json")["sha256"],
        "source_response_sha256": file_hash(source / "response.json"),
        "complete_evidence_and_prompt_matched": True})
    return response


def measure_agent_request(cfg, prompt, packet, schema):
    """Reference-token accounting includes rules/context and response schema."""
    from .agent_feedback import prompt_context
    from .bounded_evidence import measure_request
    prompt, packet = prompt_context(cfg, prompt, packet)
    if cfg.get("_curriculum_feedback"):
        packet = {**packet, "curriculum_context": cfg["_curriculum_feedback"]}
    if isinstance(packet.get("physical_evidence"), list):
        packet = {**packet, "physical_evidence": pack_evidence(packet["physical_evidence"]),
                  "evidence_encoding": EVIDENCE_ENCODING_NOTE}
    request = prompt+"\nINPUT:\n"+table_transport(packet)
    return measure_request(request, schema)


CONTINUATION_HEADER = ("\n\nREAD ROUND {round} UPDATE:\nThe INPUT above is unchanged from earlier rounds. "
    "This update applies to it: `appended` entries extend the lists with the same names; `replaced` entries "
    "supersede the members with the same names. Images for newly supplied windows precede this update.\nINPUT UPDATE:\n")


def continuation_request(continuation, round_index, encoded):
    return continuation["request"] + CONTINUATION_HEADER.format(round=round_index) + encoded


def call_agent(cfg, folder, prompt, packet, schema, images, validator, *, input_profile=None,
               continuation=None, provider_cwd=None):
    """Bounded, restartable calls; evidence requests are data, never shell commands.

    ``continuation`` (an earlier call's request_state.json plus ``round``) appends
    ``packet`` as an update to that exact request, so the earlier request stays a
    cacheable provider prefix. ``provider_cwd`` fixes the Claude process directory
    across such calls; Codex keeps its per-attempt sandbox directory.
    """
    import jsonschema
    from .feedback_errors import FeedbackUnavailableError, FeedbackCapacityError
    isolated = input_profile == 'isolated_course_redesign_v1'
    if input_profile is not None and not isolated:
        raise ValueError('Unknown model input profile')
    if continuation is not None and (isolated or not cfg.get("agent_runtime")):
        raise ValueError('Request continuation is defined for agent evidence reads only')
    if continuation is not None:
        pass  # Rules, course and escalation context are already in the continued request.
    elif isolated:
        from .course_redesign import transport_context
        packet = transport_context(cfg, packet)
    elif cfg.get("agent_runtime"):
        from .agent_feedback import prompt_context
        prompt, packet = prompt_context(cfg, prompt, packet)
    if cfg.get("_curriculum_feedback") and not isolated and continuation is None:
        packet = {**packet, "curriculum_context": cfg["_curriculum_feedback"]}
    folder.mkdir(parents=True, exist_ok=True)
    from .stage_skills import record as record_skill
    skill_bundle = record_skill(cfg, folder, "course-reward-redesign" if isolated else cfg.get("_agent_stage", "rl-diagnose"), execution="model_input")
    if cfg.get('agent_runtime') and continuation is None:
        from .course_evidence import fit_request
        packet = fit_request(cfg, folder, prompt, packet, schema)
    transported = packet
    if (cfg.get("feedback", {}).get("diagnosis_mode") == "structured_v1"
            and isinstance(packet.get("physical_evidence"), list)):
        transported = {**packet, "physical_evidence": pack_evidence(packet["physical_evidence"]),
                       "evidence_encoding": EVIDENCE_ENCODING_NOTE}
    encoded = table_transport(transported) if cfg.get("agent_runtime") else encode_candidate_packet(transported)
    new_images = list(images)
    if continuation is not None:
        request = continuation_request(continuation, continuation["round"], encoded)
        images = [*continuation["images"], *new_images]
        segments = [*continuation["segments"], [new_images, request[len(continuation["request"]):]]]
        rules = continuation["rules"]
    else:
        request = prompt + "\nINPUT:\n" + encoded
        segments = [[new_images, request]]
        rules = None
    bounded = packet.get("reading_protocol") == "bounded_v1"
    if bounded:
        from .bounded_evidence import measure_request
        budget = cfg["feedback"]["evidence_reading"]["text_token_budget"]
        measurement = measure_request(request, schema)
        write(folder / "input_metrics.json", {**measurement, "text_token_budget": budget,
            "image_count": len(images), "image_tokens_included": False})
        if measurement["text_tokens"] > budget:
            raise FeedbackCapacityError("Bounded evidence request exceeds text token budget")
    write(folder / "packet.json", packet); write(folder / "response.schema.json", schema)
    if cfg.get("agent_runtime"):
        from .bounded_evidence import measure_request
        from .agent_feedback import write as freeze_transport, context_limits
        from PIL import Image
        limits = context_limits(cfg)
        budget = limits["text_token_budget"]
        reserve = limits["image_token_reserve"]
        output_reserve = limits["output_token_reserve"]
        from .agent_feedback import MAX_TEXT_BUDGET
        if type(budget) is not int or not 16000 <= budget <= MAX_TEXT_BUDGET:
            raise ValueError("Invalid agent text token budget")
        if len(images) > 24:
            raise ValueError("CADRE image-count budget exceeded")
        image_records = []
        for filename in images:
            with Image.open(filename) as picture:
                width, height = picture.size
            image_records.append({"path": str(filename), "sha256": file_hash(filename),
                                  "width": width, "height": height})
        measurement = measure_request(request, schema)
        metrics = {**measurement, "text_token_budget": budget,
            "transport_encoding": "cadre_tables.v1 + shared_values.v1 when useful",
            "source_packet_hash": digest(packet), "transport_hash": digest(json.loads(encoded)),
            "image_count": len(images), "images": image_records,
            "image_tokens": None, "image_token_reserve": reserve,
            "output_token_reserve": output_reserve,
            "planned_context_allocation": budget+reserve+output_reserve,
            "allocation_note": "Image/output reserves are planning allocations, not measured provider usage. Text uses reference o200k_base including schema; provider framing and image tokens are unknown.",
            "coverage": packet.get("coverage", packet.get("evidence_window")),
            "memory_delivery": packet.get("memory_delivery"),
            "round_trip_verified": True, "delivered_rows_dropped": False}
        if (folder/'evidence_selection.json').exists():
            metrics['evidence_selection'] = {"path": str(folder/'evidence_selection.json'),
                "sha256": file_hash(folder/'evidence_selection.json'),
                "scope": "Budgeted source selection precedes lossless transport; omitted evidence is indexed, not deleted."}
        freeze_transport(folder/"transported_packet.json", json.loads(encoded), immutable=True)
        write(folder/"input_metrics.json", metrics)
        if measurement["text_tokens"] > budget:
            write(folder/"input_limit_error.json", {"kind":"text_token_limit", **metrics})
            raise FeedbackCapacityError("CADRE request exceeds declared text budget; no observations silently removed")
    if len(request) > 1048576:
        write(folder / "input_limit_error.json", {"kind": "input_limit", "characters": len(request),
                                                  "limit": 1048576, "evidence_dropped": False})
        raise FeedbackCapacityError(f"Temporal evidence packet exceeds provider limit ({len(request)} characters); nothing was dropped")
    fingerprint = digest({"text": request, "images": [file_hash(f) for f in images], "schema": schema})
    identity = folder / "request_identity.json"
    if identity.exists() and read(identity)["sha256"] != fingerprint:
        raise ValueError("Interrupted temporal review input changed")
    write(identity, {"sha256": fingerprint})
    if cfg.get("agent_runtime"):
        from .agent_feedback import write as write_context, file_ref
        write_context(folder / "request_context.json", {
            "request_hash": fingerprint, "context_hash": cfg["_agent_context"]["context_hash"],
            "rules": rules or {k: {f: v[f] for f in ("path", "sha256")} for k, v in
                (packet["rules"] if isolated else packet["agent_context"]["rules"]).items()},
            "active_stage": skill_bundle["stage"] if skill_bundle else None,
            "images": [file_ref(f) for f in images], "schema_hash": digest(schema),
            "requested_model": cfg["feedback"]["model"], "resolved_model": None,
            "provider": cfg["feedback"]["provider"], "packet_hash": digest(packet),
            "memory_delivery": packet.get("memory_delivery"),
            "context_files": [file_ref(Path(cfg["_agent_feedback_dir"])/name)
                for name in ("agent_context.json", "retrieval_snapshot.json", "history_coverage.json")
                if (Path(cfg["_agent_feedback_dir"])/name).is_file()]}, immutable=True)
    if cfg.get("agent_runtime"):
        context = read(folder / "request_context.json")
        write(folder / "request_state.json", {"request": request, "images": [str(f) for f in images],
            "segments": [[[str(f) for f in part], text] for part, text in segments], "rules": context["rules"]})
    # A continued request is defined by its predecessor's exact text; it is not
    # reconstructed from an archived packet.
    archived = None if continuation is not None else reuse_archived_review(folder, prompt, packet, schema, images, validator)
    if archived is not None:
        return archived
    errors = []
    transport_errors = []
    for attempt in range(cfg["feedback"].get("max_proposal_attempts", 3)):
        target = folder / f"attempt_{attempt:02d}"; target.mkdir(exist_ok=True)
        response_file = target / "response.json"
        transport_failure = target / "transport_error.json"
        if transport_failure.exists():
            transport_errors.append(read(transport_failure))
            continue
        suffix = "\nVALIDATION ERRORS:\n" + json.dumps(errors) if errors else ""
        text = request + suffix
        attempt_segments = [*segments[:-1], [segments[-1][0], segments[-1][1] + suffix]]
        if (bounded or cfg.get("agent_runtime")) and measure_request(text, schema)["text_tokens"] > budget:
            write(target / "budget_error.json", {"kind": "validation_retry_budget",
                **measure_request(text, schema), "text_token_budget": budget})
            raise FeedbackCapacityError("Bounded evidence validation retry exceeds text token budget")
        if len(text) > 1048576:
            raise FeedbackCapacityError("Provider retry exceeds input limit; full evidence and errors retained")
        (target / "prompt.txt").write_text(text)
        if not response_file.exists():
            started = time.monotonic()
            from datetime import datetime, timezone
            started_at = datetime.now(timezone.utc).isoformat()
            options = cfg["feedback"]
            command = agent_transport.command(options, schema=folder / "response.schema.json",
                                              response=response_file, workdir=target, images=images)
            try:
                while True:
                    result = subprocess.run(command, input=agent_transport.stdin(options, text, images, attempt_segments),
                                            text=True, capture_output=True, timeout=options["timeout_seconds"],
                                            **agent_transport.process_options(options, provider_cwd or target))
                    limit = agent_transport.usage_limit(agent_transport.events(result.stdout)) if result.returncode else None
                    if limit is None:
                        break
                    # A refused usage window processed nothing: wait for it, then send the same request.
                    wait_for_usage_window(cfg, target, limit, attempt)
            except subprocess.TimeoutExpired as exc:
                # Keep partial provider output and retry the identical evidence.
                # A transport timeout is not a diagnosis/revision rejection and
                # must not be appended to the model's validation-error prompt.
                def decoded(value):
                    return value.decode("utf-8", errors="replace") if isinstance(value, bytes) else (value or "")
                (target / "stdout.jsonl").write_text(decoded(exc.stdout))
                (target / "stderr.log").write_text(decoded(exc.stderr))
                failure = {"kind": "timeout", "timeout_seconds": cfg["feedback"]["timeout_seconds"],
                           "request_sha256": fingerprint, "attempt": attempt,
                           "response_accepted": False}
                write(transport_failure, failure)
                write(target / "timing.json", {"wall_seconds": time.monotonic() - started,
                    "status": "timeout", "image_count": len(images), "started_at": started_at,
                    "ended_at": datetime.now(timezone.utc).isoformat()})
                transport_errors.append(failure)
                continue
            (target / "stdout.jsonl").write_text(result.stdout); (target / "stderr.log").write_text(result.stderr)
            usage = []
            for line in result.stdout.splitlines():
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                reported = agent_transport.usage(event)
                if reported is not None:
                    usage.append(reported)
            write(target / "timing.json", {"wall_seconds": time.monotonic() - started,
                "status": "returned", "returncode": result.returncode,
                "image_count": len(images), "provider_usage": usage, "started_at": started_at,
                "ended_at": datetime.now(timezone.utc).isoformat()})
            if result.returncode:
                failure = {'kind': 'provider_exit', 'returncode': result.returncode,
                    'request_sha256': fingerprint, 'attempt': attempt, 'response_accepted': False}
                write(transport_failure, failure)
                transport_errors.append(failure)
                continue
            agent_transport.collect_response(options, result.stdout, response_file)
        if not response_file.exists():
            failure = {'kind': 'missing_provider_response', 'request_sha256': fingerprint,
                       'attempt': attempt, 'response_accepted': False}
            write(transport_failure, failure)
            transport_errors.append(failure)
            continue
        try:
            for line in (target / "stdout.jsonl").read_text().splitlines():
                event = json.loads(line)
                if agent_transport.tool_event(event):
                    raise ValueError("Diagnosis must use only supplied temporal evidence")
            response = read(response_file); jsonschema.validate(response, schema); validator(response)
            write(folder / "response.json", response)
            return response
        except (ValueError, KeyError, TypeError, jsonschema.ValidationError) as exc:
            errors.append(str(exc)); write(target / "rejected.json", {"error": str(exc)})
    from .feedback_errors import FeedbackUnavailableError
    if transport_errors:
        raise FeedbackUnavailableError(f"Temporal provider attempts exhausted; transport failures: {transport_errors}; "
                           f"response validation errors: {errors}", kind='provider_attempts_exhausted')
    raise FeedbackUnavailableError(f"Temporal diagnosis did not pass coverage/provenance validation: {errors}",
                                   kind='response_validation_exhausted')


def wait_for_usage_window(cfg, target, limit, attempt):
    """Sleep until a refused provider usage window reopens; record the wait apart from training time."""
    from datetime import datetime, timezone
    from .feedback_errors import FeedbackUnavailableError
    log = Path(target) / "usage_limit_waits.json"
    waits = read(log) if log.exists() else []
    cap = float(cfg["feedback"].get("max_usage_limit_wait_seconds", 12 * 3600))
    resets = limit.get("resets_at")
    wait = max(0., float(resets) - time.time()) + 60. if resets else 300.
    if sum(w["waited_seconds"] for w in waits) + wait > cap:
        raise FeedbackUnavailableError(f"Provider usage window stays closed beyond {cap:.0f} s: {limit}", kind="usage_limit")
    started = datetime.now(timezone.utc).isoformat()
    print(f"  Provider usage limit ({limit.get('window')}); waiting {wait:.0f} s for it to reset", flush=True)
    time.sleep(wait)
    waits.append({"attempt": attempt, "window": limit.get("window"), "resets_at": resets, "started_at": started,
                  "ended_at": datetime.now(timezone.utc).isoformat(), "waited_seconds": wait, "windows": limit.get("windows")})
    write(log, waits)


def contact_sheet(video, steps, target, tile_size):
    """Lossless PNG storyboard of decoded RGB, labeled by actual control step."""
    import imageio.v2 as imageio
    from PIL import Image, ImageDraw
    steps = sorted(set(steps)); columns = 4
    sheet = Image.new("RGB", (columns * tile_size, ((len(steps) + columns - 1)//columns) * (tile_size + 22)))
    draw = ImageDraw.Draw(sheet); reader = imageio.get_reader(video["path"])
    try:
        for i, step in enumerate(steps):
            frame = step - video["first_control_step"]
            if not 0 <= frame < video["frames"]: raise ValueError("RGB window outside episode")
            rgb = Image.fromarray(reader.get_data(frame)).resize((tile_size, tile_size))
            x, y = i % columns * tile_size, i // columns * (tile_size + 22)
            sheet.paste(rgb, (x, y)); draw.text((x+3, y+tile_size+3), f"control_step={step}", fill="white")
    finally: reader.close()
    sheet.save(target)
    return {"image_path": str(target), "task_id": video["task_id"], "video": video["path"],
            "control_steps": steps, "sha256": file_hash(target)}


def exact_evidence(row, measurement, descriptor):
    """Remove unrelated geometry only; full state remains in its immutable archive."""
    state = copy.deepcopy(row["state"])
    relevant = {s["constraint"][k] for s in descriptor["stages"]
                for k in ("subject", "reference", "interaction_body", "support") if k in s["constraint"]}
    state["bodies"] = {k: v for k, v in state["bodies"].items() if k in relevant}
    state["sites"] = {k: v for k, v in state.get("sites", {}).items() if k in relevant}
    state["finger_contacts"] = {k: v for k, v in state.get("finger_contacts", {}).items() if k in relevant}
    # Corners are large repeated metadata. Keep their exact min/max for reading;
    # the executable interpreter and offline verification still use every corner.
    for body in state["bodies"].values():
        corners = body.pop("corners", [])
        if corners:
            body["corners_summary_only"] = {"min": [min(v) for v in zip(*corners)],
                "max": [max(v) for v in zip(*corners)], "count": len(corners)}
    result = {"evidence_ref": row["evidence_ref"], "task_id": row["task_id"], "update": row["update"],
            "control_step": row["control_step"], "native_success": row.get("native_success", False),
            "action": row.get("action"), "state": state, "measurements": measurement["stages"]}
    # Enriched replay records carry these diagnostic families; a record without
    # either keeps its plain form.
    for name in ("base_diagnostics", "program_diagnostics"):
        values = {sid: value[name] for sid, value in measurement["stages"].items() if name in value}
        if values:
            result[name] = values
    return result


def timeline(rows, before, descriptor):
    """Every control step, not a temporal average; exact values remain queryable."""
    subjects = sorted({s["constraint"]["subject"] for s in descriptor["stages"] if "subject" in s["constraint"]})
    stages = [s["id"] for s in descriptor["stages"]]
    joints = sorted(rows[0]["state"].get("joints", {}))
    result = []
    for row in rows[1:]:
        state = row["state"]; gripper = state["gripper"]
        values = [row["control_step"], bool(row.get("native_success")), gripper.get("aperture_fraction")]
        values += list(gripper.get("position", [None]*3))
        for name in subjects:
            body = state["bodies"].get(name, {})
            values += list(body.get("position", [None]*3))
            contact = state.get("finger_contacts", {}).get(name, {})
            values += [contact.get("left"), contact.get("right")]
        values += [state["joints"][name] for name in joints]
        for sid in stages:
            st = before[row["evidence_ref"]]["stages"][sid]
            values += [st["score"], st["complete"], st["valid"], st["diagnostics"].get("phase_index")]
        result.append([round(v, 4) if type(v) is float else v for v in values])
    return {"columns": ["control_step", "native_success", "aperture_fraction", "gripper.x", "gripper.y", "gripper.z"]
            + [f"{name}.{field}" for name in subjects for field in ("x", "y", "z", "left_contact", "right_contact")]
            + [f"joint.{name}" for name in joints]
            + [f"{sid}.{field}" for sid in stages for field in ("score", "complete", "valid", "phase_index")],
            "rows": result, "rounding_decimals": 4}


def validate_selection(response, videos):
    windows = response["windows"]
    if sorted(w["update"] for w in windows) != sorted(videos):
        raise ValueError("Select exactly one window for EVERY checkpoint")
    for window in windows:
        if not 1 <= window["start_step"] <= videos[window["update"]]["frames"]:
            raise ValueError("Requested window starts outside the episode")


def episode_summary(episode):
    return {"trajectory": episode["trajectory"], "steps": episode["steps"], "native_success": episode["native_success"],
            "stages": {sid: {"max_score": st["max_score"], "complete_once": st["complete_once"],
                "max_phase": st["max_phase"], "mean_score": st["score_sum"]/max(1, episode["steps"]),
                "final_score": st["final"]["score"], "final_complete": st["final"]["complete"]}
                       for sid, st in episode["stages"].items()}}


def stage_opportunities(rows, before, descriptor):
    """Count observed runtime gates, never reconstruct them from completion."""
    result = {}
    for stage in descriptor["stages"]:
        sid = stage["id"]
        dependencies = stage["constraint"].get("program", {}).get("dependencies", stage.get("depends_on", []))
        observed, available, blocked = 0, [], []
        for row in rows[1:]:
            gate = before[row["evidence_ref"]]["stages"][sid].get("diagnostics", {}).get("dependency_satisfied")
            if type(gate) is bool:
                observed += 1
                (available if gate else blocked).append(row["control_step"])
        total = len(rows) - 1
        result[sid] = {"dependencies": list(dependencies), "total_steps": total,
            "gate_source": "diagnostics.dependency_satisfied",
            "gate_observed_steps": observed, "gate_open_steps": len(available),
            "gate_closed_steps": len(blocked), "gate_unknown_steps": total - observed,
            "first_gate_open_step": available[0] if available else None,
            "gate_never_open_in_fully_observed_trajectory": observed == total and total > 0 and not available,
            "interpretation": "Measured dependency gate availability, not proof that the policy attempted the stage "
                              "or that the physical action was feasible. Missing gates remain unknown."}
    return result


def compact_task_memory(memory, task, descriptor):
    """Project archived history to task-relevant conclusions without recursive payloads.

    This does not prune archives or the current ten-checkpoint evidence. Historical
    states, program trees and repeated window references remain in their source
    artifacts; prior diagnoses, expected outcomes and observed resolutions stay
    directly visible to the diagnosis agent.
    """
    templates = {template_id(s) for s in descriptor["stages"]}
    results, emitted, visited = [], set(), set()

    def pick(value, fields):
        if not isinstance(value, dict):
            return {}
        # Only scalar conclusions are copied. Unknown nested payloads never enter
        # the historical summary merely because a wrapper contains them.
        return {key: value[key] for key in fields if key in value
                and isinstance(value[key], (str, int, float, bool, type(None)))}

    def matches(value, *, shared=False, links=None):
        if not isinstance(value, dict):
            return False
        if value.get("task_id") is not None:
            return value["task_id"] == task
        if "source_tasks" in value:
            return task in value["source_tasks"]
        cid = value.get("case_id", "")
        if links and links.get(cid) is not None:
            return links[cid] == task
        if isinstance(cid, str) and cid.startswith(task + "/"):
            return True
        if isinstance(cid, str) and "/" in cid:
            return False
        return shared and (cid in templates or value.get("template_id") in templates)

    def condition(value):
        return pick(value, ("source", "pointer", "observed", "expected"))

    def problem(value):
        result = pick(value, ("case_id", "task_id", "stage_id", "template_id", "blocked", "classification",
            "physical_observation", "observation", "hypothesis", "constraint_hypothesis", "alternative_causes",
            "expected_online_effect", "status", "resolution", "localization"))
        if isinstance(value.get("blocked_condition"), dict):
            result["blocked_condition"] = condition(value["blocked_condition"])
        return result

    def expected(value):
        return pick(value, ("case_id", "phase_expectation", "native_expectation", "direction", "falsification"))

    def artifacts(value):
        return {key: value[key] for key in ("source_report", "report", "archive", "path", "response",
                                            "validation", "cases_archive") if isinstance(value.get(key), str)}

    def points(values):
        return [pick(p, ("update", "episode_count", "success_count", "native_success_rate", "mean_return", "mean_length"))
                for p in values if isinstance(p, dict)] if isinstance(values, list) else []

    def trend(value):
        return pick(value, ("points", "direction", "first", "last", "mean", "ols_slope_per_update",
                            "evidence", "uncertainty"))

    def emit(value):
        if not value:
            return
        fingerprint = digest(value)
        if fingerprint not in emitted:
            emitted.add(fingerprint)
            results.append(value)

    # Only known historical containers are traversed. Program/candidate/state
    # objects are never visited, and nested trial reviews are flattened, not copied.
    queue = [(value, {}) for value in memory if isinstance(value, dict)]
    index = 0
    while index < len(queue):
        value, inherited = queue[index]
        index += 1
        if id(value) in visited:
            continue
        visited.add(id(value))
        if value.get("source_tasks") and task not in value["source_tasks"]:
            continue
        metadata = {**inherited, **pick(value, ("kind", "status", "update", "trial_id"))}
        for name in ("trial_review", "prior_trial_review"):
            if isinstance(value.get(name), dict):
                queue.append((value[name], {}))
        for name in ("chain_links", "regressions"):
            nested = value.get(name)
            if isinstance(nested, dict):
                queue.append((nested, metadata))
            elif isinstance(nested, list):
                queue.extend((entry, metadata) for entry in nested if isinstance(entry, dict))

        is_trial = any(key in value for key in ("prior_cases", "case_outcomes", "selected_at_update", "phase_outcomes"))
        if is_trial:
            links = {c["case_id"]: c.get("task_id") for c in value.get("case_links", [])
                     if isinstance(c, dict) and "case_id" in c}
            for c in value.get("prior_cases", []):
                if isinstance(c, dict) and c.get("task_id") is not None:
                    links[c.get("case_id")] = c["task_id"]
            prior = [problem(c) for c in value.get("prior_cases", []) if matches(c, links=links)]
            expectations = [expected(c) for c in value.get("expected_outcomes", []) if matches(c, links=links)]
            outcomes = []
            for c in value.get("case_outcomes", []):
                if not matches(c, links=links):
                    continue
                item = pick(c, ("case_id", "task_id", "stage_id", "template_id", "resolution", "judgment_source"))
                item["prior_condition"] = condition(c.get("prior_condition"))
                item["current_conditions"] = [condition(x) for x in c.get("current_conditions", [])]
                item["interpretations"] = [pick(x, ("physical_observation", "hypothesis", "alternative_causes"))
                                           for x in c.get("interpretations", [])]
                outcomes.append(item)
            blockages = [pick(c, ("task_id", "stage_id", "resolution", "attribution"))
                         for c in value.get("new_blockages", []) if matches(c)]
            native = []
            for row in value.get("tasks", []):
                if matches(row):
                    native.append({"task_id": task, "baseline": points(row.get("baseline", [])),
                        "post": points(row.get("post", [])), "baseline_trend": trend(row.get("baseline_trend")),
                        "post_trend": trend(row.get("post_trend")), **pick(row, ("last_native_delta",))})
            if prior or expectations or outcomes or blockages or native:
                emit({"kind": "trial_outcome", **pick(value, ("status", "update", "trial_id", "selected_at_update",
                      "resolution", "phase_outcomes", "online_learning_validated", "attribution", "reward_comparability")),
                    "task_id": task, "previous_problems": prior, "expected_outcomes": expectations,
                    "case_links": [pick(c, ("case_id", "task_id", "stage_id", "template_id"))
                                   for c in value.get("case_links", []) if matches(c, links=links)],
                    "case_outcomes": outcomes, "new_blockages": blockages, "native_history": native,
                    "artifact_links": artifacts(value)})
            continue

        diagnoses = [problem(c) for c in value.get("diagnoses", []) if matches(c)]
        native = [pick(row, ("task_id", "episode_count", "native_success_rate", "mean_return", "mean_length"))
                  for row in value.get("native_results", []) if matches(row)]
        hypotheses = [pick(row, ("template_id", "hypothesis", "alternatives", "expected_online_effect"))
                      for row in value.get("hypotheses", []) if row.get("template_id") in templates]
        if diagnoses or native or (matches(value, shared=True) and (hypotheses or artifacts(value))):
            emit({**metadata, **pick(value, ("case_id", "template_id", "trial_id", "summary", "reason")),
                "previous_problems": diagnoses, "native_results": native, "shared_template_hypotheses": hypotheses,
                "artifact_links": artifacts(value)})
    return {"schema": "cadre.task_memory_summary.v1", "task_id": task, "events": results,
        "scope": "Relevant prior problem statements, expected/observed outcomes, full recorded native trend points "
                 "and artifact links. Historical states/programs/window references remain archived; current "
                 "checkpoint evidence is supplied separately without truncation."}


def prior_issues_for_task(task_memory):
    """Present the latest trial's selected issue criteria, not all stage diagnoses."""
    trials = [entry for entry in task_memory["events"] if entry.get("kind") == "trial_outcome"]
    if not trials:
        return []
    trial = max(trials, key=lambda entry: (entry.get("update", -1), entry.get("selected_at_update", -1)))
    problems = {p["case_id"]: p for p in trial["previous_problems"] if "case_id" in p}
    expectations = {p["case_id"]: p for p in trial["expected_outcomes"] if "case_id" in p}
    links = trial.get("case_links") or [{"case_id": cid} for cid in expectations]
    return [{**link, **problems.get(link["case_id"], {}),
             "expected_outcome": expectations.get(link["case_id"]),
             "trial_id": trial.get("trial_id"), "trial_status": trial.get("status"),
             "selected_at_update": trial.get("selected_at_update"),
             "prior_criterion_available": bool(problems.get(link["case_id"], {}).get("blocked_condition")),
             "artifact_links": trial["artifact_links"]} for link in links]


def prepare_reviews(cfg, destination, descriptors, trajectories, before, episodes, histories, memory):
    """Task reviews feed one shared-template proposal, with auditable coverage."""
    from . import no_diagnosis
    if no_diagnosis.enabled(cfg):
        return no_diagnosis.prepare_reviews(cfg, destination, descriptors, trajectories, before, episodes, histories, memory)
    if cfg.get("agent_runtime"):
        from .agent_feedback import prepare_reviews as prepare_agent_reviews
        return prepare_agent_reviews(cfg, destination, descriptors, trajectories, before, episodes, histories, memory)
    if cfg.get("feedback", {}).get("evidence_reading", {}).get("mode") == "five_episode_direct_v1":
        from .five_episode_evidence import prepare_reviews as prepare_five
        return prepare_five(cfg, destination, descriptors, trajectories, before, episodes, histories, memory)
    if cfg.get("feedback", {}).get("evidence_reading", {}).get("mode") == "bounded_v1":
        from .bounded_evidence import prepare_bounded_reviews
        return prepare_bounded_reviews(cfg, destination, descriptors, trajectories, before,
                                       episodes, histories, memory)
    if cfg.get("feedback", {}).get("diagnosis_mode") == "structured_v1":
        return prepare_structured_reviews(cfg, destination, descriptors, trajectories, before,
                                          episodes, histories, memory)
    options = cfg["temporal_evidence"]
    all_evidence, reviews, visuals = {}, [], []
    for task_index, (task, descriptor) in enumerate(descriptors.items()):
        folder = destination / "temporal_reviews" / f"task_{task_index:03d}"; folder.mkdir(parents=True, exist_ok=True)
        videos = {h["report"]["update"]: next(v for v in h["manifest"]["videos"] if v["task_id"] == task) for h in histories}
        checkpoints, overview = [], []
        for update, video in videos.items():
            rows = trajectories[video["trajectory"]]
            steps = sorted({1 + round(i * (video["frames"] - 1)/max(1, options["overview_frames"]-1))
                            for i in range(options["overview_frames"])})
            view = contact_sheet(video, steps, folder / f"overview_{update:06d}.png", options["tile_size"])
            overview.append({"update": update, **view})
            checkpoints.append({"update": update, "trajectory": video["trajectory"],
                "full_step_timeline": timeline(rows, before, descriptor),
                "evaluation_results": next(t for h in histories if h["report"]["update"] == update
                                           for t in h["report"].get("tasks", []) if t["task_id"] == task),
                "episodes": [episode_summary(e)
                    for e in episodes if e["task_id"] == task and trajectories[e["trajectory"]][0]["update"] == update]})
        task_packet = {"task_id": task, "descriptor": descriptor, "checkpoints": checkpoints,
                       "visual_observations": overview, "case_memory": memory,
                       "window_steps": options["window_steps"],
                       "independent_success": histories[-1]["report"].get("native_success_contracts", {}).get(task),
                       "recording_scope": f"{cfg['eval_episodes']} evaluation outcomes per checkpoint; "
                           f"{options.get('recorded_episodes_per_task', cfg['eval_episodes'])} complete physical trajectories; RGB only for episode 0"}
        selection = call_agent(cfg, folder / "selection", SELECT_PROMPT, task_packet, selection_schema(),
                               [v["image_path"] for v in overview], lambda r: validate_selection(r, videos))
        evidence, windows = {}, []
        for request in selection["windows"]:
            update = request["update"]; video = videos[update]; rows = trajectories[video["trajectory"]]
            start = request["start_step"]; end = min(video["frames"], start + options["window_steps"] - 1)
            # Shift near-end selections backwards to retain a full window when possible.
            start = max(1, end - options["window_steps"] + 1)
            steps = list(range(start, end + 1))
            view = contact_sheet(video, steps, folder / f"window_{update:06d}.png", options["tile_size"])
            windows.append({"update": update, "reason": request["reason"], **view})
            for step in steps:
                row = rows[step]
                evidence[row["evidence_ref"]] = exact_evidence(row, before[row["evidence_ref"]], descriptor)
        stage_ids = [s["id"] for s in descriptor["stages"]]
        def validate_diagnosis(response):
            if sorted(s["stage_id"] for s in response["stages"]) != sorted(stage_ids):
                raise ValueError("Every task stage requires a diagnosis exactly once")
            unknown = {ref for s in response["stages"] for ref in s["evidence_refs"] if ref not in evidence}
            if unknown:
                raise ValueError(f"Diagnosis references must be exact IDs without commentary. Unknown: {sorted(unknown)}")
        detail = {**task_packet, "selection": selection, "physical_evidence": list(evidence.values()),
                  "checkpoints": [{"update": c["update"], "trajectory": c["trajectory"], "episodes": c["episodes"],
                                   "evaluation_results": c["evaluation_results"]}
                                  for c in checkpoints],
                  "full_timeline_review": str(folder / "selection" / "packet.json"),
                  "selected_windows": windows,
                  "state_notes": "corners_summary_only is not an executable field. Archived states retain all original corners. "
                                 "Finger positions are link origins, not fingertip surface points."}
        response = call_agent(cfg, folder / "diagnosis", DIAGNOSE_PROMPT, detail, diagnosis_schema(evidence),
                              [v["image_path"] for v in overview + windows], validate_diagnosis)
        cited = {ref for stage in response["stages"] for ref in stage["evidence_refs"]}
        all_evidence.update({ref: evidence[ref] for ref in sorted(cited)})
        for update, video in videos.items():
            steps = [evidence[ref]["control_step"] for ref in cited if evidence[ref]["update"] == update]
            if steps:
                visuals.append({"update": update, **contact_sheet(video, steps,
                    folder / f"cited_{update:06d}.png", options["tile_size"])})
        coverage = {"task_id": task, "checkpoint_updates": sorted(videos),
            "numeric_timeline_steps": sum(len(c["full_step_timeline"]["rows"]) for c in checkpoints),
            "overview_frames": sum(len(v["control_steps"]) for v in overview),
            "exact_window_frames": sum(len(v["control_steps"]) for v in windows),
            "windows": windows, "full_video_claimed_viewed": False,
            "full_evaluation_trajectories": len([e for e in episodes if e["task_id"] == task]),
            "evaluated_episodes": sum(c["evaluation_results"]["episode_count"] for c in checkpoints)}
        write(folder / "coverage.json", coverage)
        reviews.append({"task_id": task, "diagnosis": response, "coverage": coverage})
    write(destination / "temporal_review.json", {"reviews": reviews, "archive_hashes": [digest(h["manifest"]) for h in histories]})
    return all_evidence, visuals, reviews


def _pointer_value(root, pointer):
    """Resolve a JSON pointer for localization, without evaluating agent code."""
    if pointer == "":
        return root
    if not isinstance(pointer, str) or not pointer.startswith("/"):
        raise ValueError("Condition pointer must be a JSON pointer")
    value = root
    for raw in pointer[1:].split("/"):
        # JSON Pointer allows only ~0 and ~1 escapes.
        import re
        if re.search(r"~(?![01])", raw):
            raise ValueError("Invalid condition pointer escape")
        key = raw.replace("~1", "/").replace("~0", "~")
        if isinstance(value, list):
            if not key.isdigit() or (len(key) > 1 and key.startswith("0")):
                raise ValueError("Invalid condition pointer index")
            value = value[int(key)]
        else:
            value = value[key]
    return value


def validate_structured_diagnosis(response, descriptor, videos, trajectories, evidence, windows, options,
                                  probe_options=None, prior_issues=(), *, evidence_programs=None):
    """Validate exact provenance/coverage; a diagnosis is still an agent hypothesis."""
    from cadre.rewards.program import identity_program
    updates = sorted(videos)
    if response["training_trend"]["checkpoint_updates"] != updates:
        raise ValueError("Learning trend must explicitly review every checkpoint in order")
    stages = {s["id"]: s for s in descriptor["stages"]}
    cases = response["cases"]
    if {c["stage_id"] for c in cases} != set(stages):
        raise ValueError("Structured diagnosis must cover every task stage")
    case_ids = [c["case_id"] for c in cases]
    if len(case_ids) != len(set(case_ids)):
        raise ValueError("Case IDs must be unique")
    for case in cases:
        stage = stages[case["stage_id"]]
        if (case["template_id"] != template_id(stage)
                or not case["case_id"].startswith(f"{descriptor['task_id']}/{stage['id']}/")):
            raise ValueError("Case identity must name its actual stage and shared template")
        refs = case["evidence_refs"]
        if len(refs) != len(set(refs)) or not set(refs) <= set(evidence):
            raise ValueError("Case references must be unique supplied evidence IDs")
        cited = set()
        for interval in case["evidence_windows"]:
            update, start, end = interval["update"], interval["start_step"], interval["end_step"]
            trial = next((w for w in windows if w.get('evidence_role')=='post_trial'
                and w['update']==update and w['control_steps'][0]<=start<=end<=w['control_steps'][-1]
                and interval['evidence_refs']==w['evidence_refs'][start-w['control_steps'][0]:end-w['control_steps'][0]+1]),None)
            if trial is not None:
                if any(ref not in evidence or evidence[ref].get('evidence_source',{}).get('source_id') != trial['source_id']
                       for ref in interval['evidence_refs']):
                    raise ValueError('Trial window lost its branch identity')
                cited.update(interval['evidence_refs'])
                continue
            if update not in videos or not 1 <= start <= end <= videos[update]["frames"]:
                raise ValueError("Case evidence interval is outside the episode")
            if not any(w["update"] == update and w["control_steps"][0] <= start
                       and end <= w["control_steps"][-1] for w in windows):
                raise ValueError("Case evidence interval was not inspected as a continuous window")
            rows = trajectories[videos[update]["trajectory"]]
            expected = [rows[i]["evidence_ref"] for i in range(start, end + 1)]
            if interval["evidence_refs"] != expected:
                raise ValueError("Case interval must cite every consecutive state in exact step order")
            cited.update(expected)
        if set(refs) != cited:
            raise ValueError("Case evidence references must equal its continuous window references")
        condition = case["blocked_condition"]
        if condition["source"] == "program":
            roots = [(evidence_programs or {}).get(ref, {}).get(stage['id'],stage['constraint'].get('program',identity_program()))
                     for ref in refs]
        else:
            roots = [evidence[ref]["measurements"][stage["id"]].get("base_diagnostics",
                     evidence[ref]["measurements"][stage["id"]].get("diagnostics", {})) for ref in refs]
        located = False
        for root in roots:
            try:
                _pointer_value(root, condition["pointer"])
                located = True
                break
            except (KeyError, IndexError, TypeError, ValueError):
                pass
        if not located:
            raise ValueError("Blocked condition pointer is absent from the cited evaluator")
    prior_reviews = response["prior_issue_reviews"]
    if sorted(r["case_id"] for r in prior_reviews) != sorted(r["case_id"] for r in prior_issues):
        raise ValueError("Every prior issue requires exactly one criterion-specific current review")
    for review in prior_reviews:
        refs = review["evidence_refs"]
        if not refs or len(set(refs)) != len(refs) or not set(refs) <= set(evidence):
            raise ValueError("Prior issue review must cite current supplied continuous-window evidence")
        if not review["criterion_comparison"].strip():
            raise ValueError("Prior issue review must compare the old criterion against current evidence")
    if len(response["additional_windows"]) > options.get("max_additional_windows_per_round", 3):
        raise ValueError("Additional evidence request exceeds the per-round window budget")
    for request in response["additional_windows"]:
        update, start, end = request["update"], request["start_step"], request["end_step"]
        if update not in videos or not 1 <= start <= end <= videos[update]["frames"]:
            raise ValueError("Additional evidence interval is outside the recorded episode")
        if end - start + 1 > options.get("max_additional_window_steps", options["window_steps"]):
            raise ValueError("Additional evidence interval exceeds the configured step budget")
    probe_options = probe_options or {}
    if len(response["physical_probes"]) > probe_options.get("max_requests_per_round", 2):
        raise ValueError("Physical probe requests exceed the configured request budget")
    for request in response["physical_probes"]:
        if (request["update"] not in videos
                or not 1 <= request["start_step"] <= videos[request["update"]]["frames"]):
            raise ValueError("Physical probe must reference an actual recorded starting step")
        if len(request["actions"]) > probe_options.get("max_steps", 30):
            raise ValueError("Physical probe exceeds the configured action-step budget")
        if not any(w["update"] == request["update"] and w["start_step"] <= request["start_step"] <= w["end_step"]
                   for case in cases for w in case["evidence_windows"]):
            raise ValueError("Physical probe start must belong to a case's inspected continuous evidence window")


def prepare_structured_reviews(cfg, destination, descriptors, trajectories, before, episodes, histories, memory):
    """Return reviews, all selected continuous evidence, images, and coverage.

    Additional windows only read verified archives. A separate executor may run
    physical probe requests after reproducing and checking their starting state.
    """
    options = cfg["temporal_evidence"]
    probe_options = cfg.get("feedback", {}).get("physical_probes", {})
    max_rounds = options.get("max_additional_rounds", 2)
    all_evidence, reviews, visuals, coverage_all = {}, [], [], []
    for task_index, (task, descriptor) in enumerate(descriptors.items()):
        folder = destination / "temporal_reviews" / f"task_{task_index:03d}"
        folder.mkdir(parents=True, exist_ok=True)
        videos = {h["report"]["update"]: next(v for v in h["manifest"]["videos"] if v["task_id"] == task)
                  for h in histories}
        checkpoints, overview = [], []
        for update in sorted(videos):
            video = videos[update]
            rows = trajectories[video["trajectory"]]
            steps = sorted({1 + round(i * (video["frames"] - 1) / max(1, options["overview_frames"] - 1))
                            for i in range(options["overview_frames"])})
            overview.append({"update": update, **contact_sheet(video, steps,
                folder / f"overview_{update:06d}.png", options["tile_size"])})
            checkpoints.append({"update": update, "trajectory": video["trajectory"],
                "full_step_timeline": timeline(rows, before, descriptor),
                "stage_opportunities": stage_opportunities(rows, before, descriptor),
                "initial_physical_state": exact_evidence(rows[0], {"stages": {}}, descriptor)["state"],
                "initial_state_control_step": 0, "initial_state_rgb_saved": False,
                "evaluation_results": next(t for h in histories if h["report"]["update"] == update
                                            for t in h["report"].get("tasks", []) if t["task_id"] == task),
                "episodes": [episode_summary(e) for e in episodes if e["task_id"] == task
                             and trajectories[e["trajectory"]][0]["update"] == update]})
        task_memory = compact_task_memory(memory, task, descriptor)
        prior_issues = prior_issues_for_task(task_memory)
        task_packet = {"diagnosis_mode": "structured_v1", "task_id": task, "descriptor": descriptor,
            "checkpoint_updates": sorted(videos), "checkpoints": checkpoints,
            "visual_observations": overview, "case_memory": task_memory, "prior_issues": prior_issues,
            "window_steps": options["window_steps"],
            "independent_success": histories[-1]["report"].get("native_success_contracts", {}).get(task),
            "recording_scope": {"recorded_episodes_per_task": options.get("recorded_episodes_per_task", cfg["eval_episodes"]),
                "evaluated_episodes_per_checkpoint": cfg["eval_episodes"], "rgb_episode_index": 0,
                "sampling": "deterministic policy; fixed episode index across checkpoints",
                "limitation": "One RGB trajectory per checkpoint supports longitudinal diagnosis; it cannot alone estimate "
                              "population success or establish causal learning effects. Independent evaluation outcomes "
                              "retain their separate episode sample count."},
            "action_convention": {"dimension": 7, "controller": "osc_relative", "bounds": [-1, 1],
                "gripper_last_component": {"open": -1, "close": 1},
                "start_step": "Archived state after this control step; intervention begins at step + 1"},
            "physical_probe_capability": {"available": probe_options.get("enabled", False), "executed": False,
                "max_requests_per_round": probe_options.get("max_requests_per_round", 2),
                "max_steps": probe_options.get("max_steps", 30),
                "reason": "Execution follows diagnosis in a separate simulator process. Reproduce original seed "
                          "and action prefix, verify the starting state, then compare baseline/intervention branches; "
                          "portable observation snapshots alone are insufficient."}}
        selection = call_agent(cfg, folder / "selection", SELECT_PROMPT, task_packet, selection_schema(),
            [v["image_path"] for v in overview], lambda r: validate_selection(r, videos))
        evidence, windows, requests, probes = {}, [], [], {}

        def supply_window(update, start, end, reason, origin):
            if any(w["update"] == update and w["control_steps"] == list(range(start, end + 1)) for w in windows):
                return
            video = videos[update]
            rows = trajectories[video["trajectory"]]
            steps = list(range(start, end + 1))
            window = {"update": update, "reason": reason, "origin": origin,
                **contact_sheet(video, steps, folder / f"window_{update:06d}_{start:04d}_{end:04d}.png", options["tile_size"])}
            window["evidence_refs"] = [rows[step]["evidence_ref"] for step in steps]
            windows.append(window)
            for step in steps:
                row = rows[step]
                evidence[row["evidence_ref"]] = exact_evidence(row, before[row["evidence_ref"]], descriptor)

        for request in selection["windows"]:
            update = request["update"]
            end = min(videos[update]["frames"], request["start_step"] + options["window_steps"] - 1)
            start = max(1, end - options["window_steps"] + 1)
            supply_window(update, start, end, request["reason"], "initial_selection")
        for round_index in range(max_rounds + 1):
            detail = {**task_packet, "selection": selection, "physical_evidence": list(evidence.values()),
                "selected_windows": windows, "prior_evidence_requests": requests,
                "physical_probe_requests": list(probes.values()),
                "evidence_budget": {"additional_rounds_remaining": max_rounds - round_index,
                    "max_windows_per_round": options.get("max_additional_windows_per_round", 3),
                    "max_window_steps": options.get("max_additional_window_steps", options["window_steps"])},
                "state_notes": "corners_summary_only is not executable; archives retain exact corners. "
                               "Finger positions are link origins, not fingertip surface points."}
            response = call_agent(cfg, folder / f"diagnosis_{round_index:02d}", STRUCTURED_DIAGNOSE_PROMPT,
                detail, structured_diagnosis_schema(evidence, [issue["case_id"] for issue in prior_issues]),
                [v["image_path"] for v in overview + windows],
                lambda r: validate_structured_diagnosis(r, descriptor, videos, trajectories, evidence, windows,
                                                        options, probe_options, prior_issues))
            for request in response["physical_probes"]:
                linked_cases = [case for case in response["cases"] if any(
                    window["update"] == request["update"]
                    and window["start_step"] <= request["start_step"] <= window["end_step"]
                    for window in case["evidence_windows"])]
                source_ref = trajectories[videos[request["update"]]["trajectory"]][request["start_step"]]["evidence_ref"]
                probes[digest(request)] = {**request, "task_id": task,
                    "case_ids": [case["case_id"] for case in linked_cases], "source_evidence_refs": [source_ref],
                    "status": "requested_pending_execution" if probe_options.get("enabled", False) else "pending_unavailable",
                    "executed": False,
                    "capability_reason": task_packet["physical_probe_capability"]["reason"]}
            if not response["additional_windows"]:
                break
            if round_index == max_rounds:
                requests.extend({**r, "status": "pending_budget_exhausted", "round": round_index}
                                for r in response["additional_windows"])
                break
            for request in response["additional_windows"]:
                supply_window(request["update"], request["start_step"], request["end_step"], request["reason"],
                              f"additional_round_{round_index + 1}")
                requests.append({**request, "status": "supplied_from_archive", "round": round_index + 1,
                                 "physical_probe_executed": False})
        # Send every state and RGB frame in these continuous windows onward, not
        # only the individual references that the final diagnosis happens to cite.
        all_evidence.update(evidence)
        visuals.extend(windows)
        coverage = {"task_id": task, "checkpoint_updates": sorted(videos),
            "trend_checkpoint_updates": response["training_trend"]["checkpoint_updates"],
            "stage_opportunities": [{"update": c["update"], "stages": c["stage_opportunities"]} for c in checkpoints],
            "numeric_timeline_steps": sum(len(c["full_step_timeline"]["rows"]) for c in checkpoints),
            "overview_frames": sum(len(v["control_steps"]) for v in overview),
            "exact_window_frames": sum(len(v["control_steps"]) for v in windows),
            "unique_exact_states": len(evidence), "windows": windows,
            "full_video_claimed_viewed": False, "physical_probes_executed": 0,
            "full_evaluation_trajectories": len([e for e in episodes if e["task_id"] == task]),
            "evaluated_episodes": sum(c["evaluation_results"]["episode_count"] for c in checkpoints),
            "recording_scope": task_packet["recording_scope"], "evidence_requests": requests}
        review = {"task_id": task, "diagnosis": response, "coverage": coverage,
                  "probe_requests": list(probes.values()), "evidence_requests": requests}
        write(folder / "coverage.json", coverage)
        write(folder / "structured_review.json", review)
        coverage_all.append(coverage)
        reviews.append(review)
    write(destination / "temporal_review.json", {"diagnosis_mode": "structured_v1", "reviews": reviews,
          "archive_hashes": [digest(h["manifest"]) for h in histories]})
    return reviews, all_evidence, visuals, coverage_all
