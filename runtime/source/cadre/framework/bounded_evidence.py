"""Budgeted, task-local evidence reads with canonical structured-review output.

Full trajectories stay in the existing archive. The first request contains all
checkpoint summaries and a few deterministic continuous windows. Subsequent
requests expand only named archive sections. No provider tools are enabled.
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

from .config import digest, read
from . import temporal_evidence as temporal
from cadre.feedback.stage_interface import template_id


PROMPT = """Diagnose this task from a bounded evidence view. All checkpoint SUMMARY
statistics are provided, not full timelines. Only windows[].states and their
synchronized RGB images have been inspected. Statistics from the recorded episode
are not population estimates; independent evaluations have separate denominators.
Stage gates/hold/complete are interpreter judgments, not physical ground truth.
World z displacement is not verified lift. Missing observations remain unknown.
Positive gripper action closes, negative opens; measured aperture is the response.
learning_history, event_previews and windows[].states use dictionary_columns.v1: columns are nested key paths;
row[j] maps to columns[varying_columns[j]]. constant_columns assigns exact shared
values by column index, column_aliases reuses an earlier identical column.
Expand these mappings to read the full ordered rows. Values are not rounded.

Start with the earliest supported blockage; consider competing policy, physical
and constraint explanations. Cover every stage, but do not blame an unattempted
downstream stage. Do not equate native success with grasping. Inspect summaries
across all checkpoint_updates. Emit concise observations and hypotheses.

Return decision=read with diagnosis=null to request more evidence. windows asks
for a continuous interval in an archived checkpoint. details reads a JSON pointer:
source=program,id=stage_id reads that stage's effective program;
source=stage,id=stage_id reads the original stage/constraint configuration;
source=initial_state,id=checkpoint update as a string reads its exact step-0 state;
source=events,id=checkpoint update as a string reads its full event-position index;
source=window,id=window_id reads the pointer from EACH full evidence row of an
already supplied window (e.g. /state/gripper or /measurements/stage_01/base_diagnostics);
source=memory,id=prior_issues or case_memory reads archived task memory.
Empty pointer reads the root; large reads may be denied with child-key hints.
Event previews identify candidate steps, not causes. They may omit event types;
read the full events index when needed. Choose follow-up windows around the
specific condition or physical change needed to distinguish your hypotheses.
Nearest gripper/body origins are sampling anchors, not surface clearance or
grasp feasibility. Joint displacement is unsigned, not verified task progress.
Only delivered expansions are observed; denied requests are not evidence.
State/measurement reads preserve full precision. Never infer an expression's
computed value merely from its source: request its expression trace if needed.

Return decision=finish with no read requests and a diagnosis when evidence is
sufficient, or when the remaining uncertainty must be stated explicitly. Each
case cites window_ids; the executor expands exact evidence IDs. Cite only windows
in the current input. case_id starts task_id/stage_id/. The template must match
the stage. blocked_condition.source is program or base; a nonempty program
pointer requires an actual program read AND its evaluated expression trace from
a cited window (escape '/' as '~1' when the trace key is itself a JSON pointer).
A nonempty base pointer
requires the cited base_diagnostics to have been expanded. Use pointer='' and
classification=unresolved when localization is unsupported. No invented sensors.
For each prior issue, review its original criterion, not just the whole stage;
unread or inconclusive prior criteria require insufficient_evidence.
Physical probes are requests, never executed evidence. They must start inside a
cited window and respect the announced budget. Actions are 7D relative OSC;
probe start_step denotes the state AFTER that step, with intervention at step+1.
Finger link origins are not fingertip surface points. Do not invent pad offsets.
Keep explanations short. No tools.
No change to PPO, native success, policy inputs or reward interpreter. Observed
behavior and agent hypotheses do not prove learning improvement.
"""


def validate_options(options):
    fields = {"mode", "text_token_budget", "initial_text_token_budget", "max_rounds", "initial_windows", "window_steps",
              "max_windows_per_round", "max_detail_reads_per_round", "task_workers"}
    if set(options) != fields or options.get("mode") != "bounded_v1":
        raise ValueError("Expected complete bounded_v1 evidence_reading options")
    limits = {"text_token_budget": (5000, 10000), "initial_text_token_budget": (5000, 10000), "max_rounds": (1, 5),
              "initial_windows": (1, 3), "window_steps": (2, 11),
              "max_windows_per_round": (1, 3), "max_detail_reads_per_round": (1, 4),
              "task_workers": (1, 4)}
    for key, (low, high) in limits.items():
        if type(options[key]) is not int or not low <= options[key] <= high:
            raise ValueError(f"evidence_reading.{key} must be an integer in [{low}, {high}]")
    if options["initial_text_token_budget"] > options["text_token_budget"]:
        raise ValueError("Initial text budget cannot exceed the per-request budget")


def dumps(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


@lru_cache(maxsize=1)
def tokenizer():
    import tiktoken
    return tiktoken.get_encoding("o200k_base")


def measure_request(text, schema):
    count = lambda value: len(tokenizer().encode(value, disallowed_special=()))
    prompt_tokens, schema_tokens = count(text), count(dumps(schema))
    return {"text_tokens": prompt_tokens + schema_tokens, "prompt_tokens": prompt_tokens,
            "response_schema_tokens": schema_tokens, "text_characters": len(text),
            "tokenizer": "o200k_base", "scope": "reference tokenizer; excludes image tokens and provider framing"}


def packet_measure(packet, schema):
    return measure_request(PROMPT + "\nINPUT:\n" + dumps(packet), schema)


def bool_counts(values):
    known = [v for v in values if type(v) is bool]
    longest = run = 0
    for value in values:
        run = run + 1 if value is True else 0
        longest = max(longest, run)
    return {"true_steps": sum(known), "false_steps": len(known) - sum(known),
            "unknown_steps": len(values) - len(known), "longest_true_run": longest}


def action_counts(rows):
    commands = [r.get("action", [None])[-1] if r.get("action") else None for r in rows]
    known = [v for v in commands if type(v) in (int, float)]
    return {"close_steps": sum(v > 0 for v in known), "open_steps": sum(v < 0 for v in known),
            "zero_steps": sum(v == 0 for v in known), "unknown_steps": len(commands) - len(known)}


def contact(row, subject):
    value = row["state"].get("finger_contacts", {}).get(subject, {})
    return (value["left"] and value["right"]
            if type(value.get("left")) is bool and type(value.get("right")) is bool else None)


def event_positions(rows, before, descriptor):
    """Index measured transitions and extrema; never bridge unknown transitions."""
    events = {}
    def changes(name, values):
        steps = [rows[i]["control_step"] for i in range(1, len(rows))
                 if values[i-1] is not None and values[i] is not None and values[i-1] != values[i]]
        if steps: events[name] = steps
    changes("native_success", [r.get("native_success") for r in rows])
    commands = [r.get("action", [None])[-1] if r.get("action") else None for r in rows]
    changes("action.gripper_sign", [None if v is None else (v > 0) - (v < 0) for v in commands])
    for subject in sorted({s["constraint"].get("subject") for s in descriptor["stages"]} - {None}):
        changes(f"physical.{subject}.bilateral_contact", [contact(r, subject) for r in rows])
        positions = [r["state"].get("bodies", {}).get(subject, {}).get("position") for r in rows]
        movement = [(abs(positions[i][2] - positions[i-1][2]), rows[i]["control_step"])
                    for i in range(1, len(rows)) if positions[i] is not None and positions[i-1] is not None]
        if movement and max(movement)[0] > 0:
            events[f"physical.{subject}.largest_world_z_change"] = [max(movement)[1]]
    for stage in descriptor["stages"]:
        sid = stage["id"]
        constraint = stage["constraint"]
        target = constraint.get("interaction_body") or constraint.get("subject")
        distances = []
        for row in rows[1:]:
            body = row["state"].get("bodies", {}).get(target, {}).get("position")
            gripper = row["state"].get("gripper", {}).get("position")
            if body is not None and gripper is not None:
                distances.append((sum((a-b)**2 for a, b in zip(body, gripper)), row["control_step"]))
        if distances and min(d for d, _ in distances) != max(d for d, _ in distances):
            events[f"physical.{target}.closest_gripper_origin"] = [min(distances)[1]]
        joint = constraint.get("joint")
        initial = rows[0]["state"].get("joints", {}).get(joint)
        if type(initial) in (int, float):
            positions = [(row["state"].get("joints", {}).get(joint), row["control_step"]) for row in rows[1:]]
            movement = [(abs(value-initial), step) for value, step in positions if type(value) in (int, float)]
            if movement and max(movement)[0] > 0:
                events[f"physical.{joint}.max_abs_joint_displacement"] = [max(movement)[1]]
        ms = [before[r["evidence_ref"]]["stages"][sid] for r in rows[1:]]
        for key in ("complete", "valid"):
            changes(f"interpreter.{sid}.{key}", [None] + [m.get(key) for m in ms])
        for key in ("dependency_satisfied", "hold_valid"):
            changes(f"interpreter.{sid}.{key}", [None] + [m.get("diagnostics", {}).get(key) for m in ms])
        named = [m.get("program_diagnostics", {}).get("diagnostics", {}) for m in ms]
        for key in sorted(set().union(*(m for m in named))):
            vals = [m.get(key) for m in named]
            if any(type(v) is bool for v in vals) and all(v is None or type(v) is bool for v in vals):
                changes(f"interpreter.{sid}.program.{key}", [None] + vals)
    return events


def event_priority(name):
    # Sampling priorities only; these labels never map to an allowed repair.
    if name == "native_success": return 0
    if name.endswith("bilateral_contact"): return 1
    if name == "action.gripper_sign": return 2
    if name.endswith(("hold_valid", "complete")): return 3
    if name.endswith("dependency_satisfied"): return 4
    if name.startswith("interpreter."): return 5
    if name.endswith("closest_gripper_origin"): return 6
    if name.endswith("max_abs_joint_displacement"): return 7
    return 8


def summarize(rows, before, descriptor, evaluation):
    active = rows[1:]
    stages = {}
    for stage in descriptor["stages"]:
        sid = stage["id"]
        measurements = [before[r["evidence_ref"]]["stages"][sid] for r in active]
        stages[sid] = {"dependency_open": bool_counts([m["diagnostics"].get("dependency_satisfied") for m in measurements]),
            "hold_valid": bool_counts([m["diagnostics"].get("hold_valid") for m in measurements]),
            "complete": bool_counts([m["complete"] for m in measurements]),
            "mean_score": sum(m["score"] for m in measurements) / len(measurements),
            "max_score": max(m["score"] for m in measurements)}
    physical = {}
    subjects = sorted({s["constraint"].get("subject") for s in descriptor["stages"]} - {None})
    for subject in subjects:
        positions = [r["state"].get("bodies", {}).get(subject, {}).get("position") for r in rows]
        zs = [p[2] for p in positions if p is not None]
        physical[subject] = {"bilateral_contact": bool_counts([contact(r, subject) for r in active]),
            "world_z_range": [min(zs), max(zs)] if zs else None,
            "world_z_net_change": positions[-1][2] - positions[0][2]
                if positions[-1] is not None and positions[0] is not None else None}
    return {"update": rows[0]["update"], "recorded_steps": len(active),
        "evaluation": {k: evaluation[k] for k in ("episode_count", "native_success_rate", "mean_return", "mean_length") if k in evaluation},
        "gripper_action": action_counts(active), "physical": physical, "interpreter": stages}


def thin_state(row):
    """An explicitly partial, exact-valued view; omitted fields are readable later."""
    state = row["state"]
    return {"control_step": row["control_step"], "action": row.get("action"),
        "native_success": row.get("native_success"),
        "physical": {"gripper": {k: v for k, v in state.get("gripper", {}).items()
                                  if k in ("position", "aperture_fraction")},
            "bodies": {name: {"position": body.get("position")} for name, body in state.get("bodies", {}).items()},
            "finger_contacts": {name: {k: v for k, v in item.items() if k in ("left", "right")}
                                for name, item in state.get("finger_contacts", {}).items()},
            "joints": state.get("joints", {})},
        "interpreter": {sid: {"score": m["score"], "complete": m["complete"], "valid": m["valid"],
            "dependency_satisfied": m.get("diagnostics", {}).get("dependency_satisfied"),
            "hold_valid": m.get("diagnostics", {}).get("hold_valid"),
            "phase_index": m.get("diagnostics", {}).get("phase_index")}
            for sid, m in row["measurements"].items()}}


def response_schema(window_ids, prior_ids, stage_count, options):
    obj = temporal.object_schema
    string = {"type": "string", "maxLength": 1200}
    # Window IDs are checked against the supplied windows by the validator. The
    # schema stays identical across read rounds, so it does not break the
    # provider's cached request prefix when windows are added.
    ids = {"type": "array", "minItems": 1, "items": {"type": "string", "maxLength": 64}}
    diagnosis = temporal.structured_diagnosis_schema(prior_issue_ids=prior_ids)
    case = diagnosis["properties"]["cases"]["items"]
    for field in ("evidence_refs", "evidence_windows"):
        case["properties"].pop(field); case["required"].remove(field)
    case["properties"]["window_ids"] = ids
    case["required"].append("window_ids")
    diagnosis["properties"]["cases"]["maxItems"] = stage_count * 2
    prior = diagnosis["properties"]["prior_issue_reviews"]["items"]
    prior["properties"].pop("evidence_refs"); prior["required"].remove("evidence_refs")
    prior["properties"]["window_ids"] = ids; prior["required"].append("window_ids")
    diagnosis["properties"].pop("additional_windows"); diagnosis["required"].remove("additional_windows")
    # Bound narrative output too; IDs are generated by the executor, not copied per state.
    def bound(value):
        if isinstance(value, dict):
            if value.get("type") == "string": value.setdefault("maxLength", 1200)
            for child in value.values(): bound(child)
        elif isinstance(value, list):
            for child in value: bound(child)
    bound(diagnosis)
    return obj({"decision": {"type": "string", "enum": ["read", "finish"]},
        "diagnosis": {"anyOf": [diagnosis, {"type": "null"}]},
        "windows": {"type": "array", "maxItems": options["max_windows_per_round"], "items": obj({
            "update": {"type": "integer"}, "start_step": {"type": "integer"},
            "end_step": {"type": "integer"}, "reason": string})},
        "details": {"type": "array", "maxItems": options["max_detail_reads_per_round"], "items": obj({
            "source": {"type": "string", "enum": ["program", "stage", "initial_state", "events", "window", "memory"]},
            "id": string, "pointer": string, "reason": string})}})


class TaskReader:
    def __init__(self, cfg, folder, descriptor, trajectories, before, histories, memory):
        from cadre.rewards.program import identity_program
        self.cfg, self.folder, self.descriptor = cfg, Path(folder), descriptor
        self.options = cfg["feedback"]["evidence_reading"]
        validate_options(self.options)
        self.folder.mkdir(parents=True, exist_ok=True)
        task = descriptor["task_id"]
        self.trajectories, self.before = trajectories, before
        self.videos = {h["report"]["update"]: next(v for v in h["manifest"]["videos"] if v["task_id"] == task)
                       for h in histories}
        self.memory = temporal.compact_task_memory(memory, task, descriptor)
        self.prior = temporal.prior_issues_for_task(self.memory)
        self.programs = {s["id"]: s["constraint"].get("program", identity_program()) for s in descriptor["stages"]}
        self.evidence, self.windows, self.expansions, self.read_log = {}, {}, [], []
        self.history = [summarize(trajectories[self.videos[h["report"]["update"]]["trajectory"]], before,
            descriptor, next(t for t in h["report"]["tasks"] if t["task_id"] == task)) for h in histories]
        self.events = {u: event_positions(trajectories[v["trajectory"]], before, descriptor) for u, v in self.videos.items()}
        self.archive = {"descriptor": descriptor, "programs": self.programs,
            "event_index": {str(u): events for u, events in self.events.items()},
            "independent_success": histories[-1]["report"].get("native_success_contracts", {}).get(task),
            "case_memory": self.memory, "prior_issues": self.prior,
            "sources": [{"update": u, "trajectory": v["trajectory"], "video": v["path"]} for u, v in self.videos.items()],
            "history_manifest_hashes": [digest(h["manifest"]) for h in histories]}
        self.archive_hash = digest(self.archive)
        target = self.folder / "archive_index.json"
        if target.exists() and read(target) != self.archive:
            raise ValueError("Interrupted bounded review archive changed")
        temporal.write(target, self.archive)
        self.statuses = []
        self.initializing = True
        self.initialize_windows()
        self.initializing = False

    def schema(self):
        return response_schema(list(self.windows), [p["case_id"] for p in self.prior],
                               len(self.descriptor["stages"]), self.options)

    def packet(self, round_index=0):
        previews = []
        for update, events in self.events.items():
            names = sorted(events, key=lambda name: (event_priority(name), name))[:4]
            previews.extend({"update": update, "event_types_total": len(events), "name": name,
                "count": len(events[name]), "first_step": events[name][0], "last_step": events[name][-1]}
                for name in names)
            if not names:
                previews.append({"update": update, "event_types_total": 0, "name": None,
                                 "count": 0, "first_step": None, "last_step": None})
        return {"reading_protocol": "bounded_v1", "task_id": self.descriptor["task_id"],
            "instruction": self.descriptor.get("instruction"), "archive_sha256": self.archive_hash,
            "independent_success": self.archive["independent_success"],
            "stages": [{"stage_id": s["id"], "template_id": template_id(s),
                "dependencies": self.programs[s["id"]].get("dependencies", s.get("depends_on", [])),
                "roles": {k: s["constraint"][k] for k in ("subject", "reference", "support", "interaction_body", "joint") if k in s["constraint"]},
                "program_hash": digest(self.programs[s["id"]]),
                "program_index": {k: list(self.programs[s["id"]].get(k, {}))
                                  for k in ("definitions", "registers", "outputs")}}
                for s in self.descriptor["stages"]],
            "checkpoint_updates": list(self.videos), "learning_history": temporal.pack_evidence(self.history),
            "event_previews": temporal.pack_evidence(previews), "complete_event_index_available": True,
            "sampling": "Each physical/action summary covers one recorded deterministic episode; evaluations have their own sample count. Counts are steps, not independent events. No causal conclusion.",
            "prior_issues": [{k: p.get(k) for k in ("case_id", "stage_id", "template_id", "selected_at_update")}
                             for p in self.prior],
            "prior_criteria_access": "Read memory/prior_issues by list-index pointer before judging a prior issue resolved or unresolved.",
            "windows": [{"window_id": wid, "update": w["update"], "start_step": w["control_steps"][0],
                "end_step": w["control_steps"][-1], "evidence_sha256": w["evidence_sha256"],
                "sampling_reason": w["reason"],
                "states": temporal.pack_evidence([thin_state(self.evidence[r]) for r in w["evidence_refs"]])}
                for wid, w in self.windows.items()],
            "expanded_sections": self.expansions, "last_read_results": self.statuses,
            "remaining_read_rounds": self.options["max_rounds"] - round_index - 1,
            "read_limits": {"window_steps": self.options["window_steps"],
                "windows_per_round": self.options["max_windows_per_round"],
                "details_per_round": self.options["max_detail_reads_per_round"]},
            "physical_probe_budget": self.cfg["feedback"].get("physical_probes", {"enabled": False})}

    def fits(self):
        # Leave room for a short validation error and final-round metadata.
        limit = self.options["initial_text_token_budget"] if self.initializing else self.options["text_token_budget"]
        return packet_measure(self.packet(), self.schema())["text_tokens"] <= limit - 512

    def add_window(self, update, start, end, reason):
        if update not in self.videos or not 1 <= start <= end <= self.videos[update]["frames"]:
            raise ValueError("Requested window is outside archived video")
        if end - start + 1 > self.options["window_steps"]:
            raise ValueError("Requested window exceeds control-step budget")
        wid = f"w{update}_{start}_{end}"
        if wid in self.windows:
            return wid, True
        rows = self.trajectories[self.videos[update]["trajectory"]]
        selected = [temporal.exact_evidence(r, self.before[r["evidence_ref"]], self.descriptor) for r in rows[start:end+1]]
        old_evidence = self.evidence.copy()
        self.evidence.update({r["evidence_ref"]: r for r in selected})
        window = {"window_id": wid, "update": update, "control_steps": list(range(start, end+1)),
            "evidence_refs": [r["evidence_ref"] for r in selected], "evidence_sha256": digest(selected), "reason": reason}
        self.windows[wid] = window
        if not self.fits():
            del self.windows[wid]; self.evidence = old_evidence
            return wid, False
        window.update(temporal.contact_sheet(self.videos[update], list(range(start, end+1)),
            self.folder / f"{wid}.png", self.cfg["temporal_evidence"]["tile_size"]))
        temporal.write(self.folder / f"{wid}.json", {"window": window, "physical_evidence": selected})
        return wid, True

    def initialize_windows(self):
        latest = max(self.videos)
        def rank(h):
            return (h["evaluation"].get("native_success_rate", 0),
                    sum(p["bilateral_contact"]["true_steps"] for p in h["physical"].values()),
                    h["gripper_action"]["close_steps"], -h["update"])
        updates = [latest] + [h["update"] for h in sorted(self.history, key=rank, reverse=True) if h["update"] != latest]
        for update in updates[:self.options["initial_windows"]]:
            rows = self.trajectories[self.videos[update]["trajectory"]]
            events = self.events[update]
            name = min(events, key=lambda n: (event_priority(n), n)) if events else None
            center = events[name][0] if name else max(1, (len(rows)-1)//2)
            width = min(self.options["window_steps"], len(rows)-1)
            supplied = False
            while width >= 2:
                start = min(max(1, center-width//2), len(rows)-width)
                _, supplied = self.add_window(update, start, start+width-1,
                    "Latest checkpoint or physical-outcome comparison; " + (name if name else "no indexed event, midpoint"))
                if supplied: break
                width -= 1
            if not supplied:
                self.read_log.append({"kind": "initial_window", "update": update, "status": "not_supplied_text_budget"})
        if not self.windows:
            raise ValueError("Text budget cannot fit checkpoint summaries and one continuous window")

    def resolve_detail(self, request):
        source, ident, pointer = request["source"], request["id"], request["pointer"]
        if source == "program":
            return temporal._pointer_value(self.programs[ident], pointer)
        if source == "stage":
            stage = next((s for s in self.descriptor["stages"] if s["id"] == ident), None)
            if stage is None: raise ValueError("Unknown stage for evidence read")
            return temporal._pointer_value(stage, pointer)
        if source == "initial_state":
            video = self.videos[int(ident)]
            return temporal._pointer_value(self.trajectories[video["trajectory"]][0]["state"], pointer)
        if source == "events":
            return temporal._pointer_value(self.events[int(ident)], pointer)
        if source == "memory":
            return temporal._pointer_value({"prior_issues": self.prior, "case_memory": self.memory}[ident], pointer)
        if source == "window":
            return [{"control_step": self.evidence[r]["control_step"],
                     "value": temporal._pointer_value(self.evidence[r], pointer)} for r in self.windows[ident]["evidence_refs"]]
        raise ValueError("Unknown evidence source")

    def process_reads(self, response):
        self.statuses = []
        for request in response["windows"]:
            wid, supplied = self.add_window(request["update"], request["start_step"], request["end_step"], request["reason"])
            self.statuses.append({"kind": "window", "window_id": wid,
                "status": "supplied" if supplied else "not_supplied_text_budget"})
        for request in response["details"]:
            value = self.resolve_detail(request)
            item = {k: request[k] for k in ("source", "id", "pointer")}
            if any(all(e[k] == item[k] for k in item) for e in self.expansions):
                self.statuses.append({**item, "status": "already_supplied"}); continue
            self.expansions.append({**item, "value": value, "sha256": digest(value)})
            if self.fits():
                status = {**item, "status": "supplied"}
            else:
                self.expansions.pop()
                root = value[0]["value"] if request["source"] == "window" and value else value
                status = {**item, "status": "not_supplied_text_budget", "request_narrower_pointer": True,
                    "child_keys": list(root)[:24] if isinstance(root, dict) else None}
            self.statuses.append(status)
        self.read_log.append({"requests": copy.deepcopy(response), "results": copy.deepcopy(self.statuses)})
        temporal.write(self.folder / "read_log.json", self.read_log)

    def covers(self, source, ident, pointer):
        def contains(expansion, expected):
            prefix = expansion["pointer"]
            if not (expected == prefix or expected.startswith(prefix + "/")):
                return False
            values = ([r["value"] for r in expansion["value"]]
                      if expansion["source"] == "window" else [expansion["value"]])
            for value in values:
                try:
                    temporal._pointer_value(value, expected[len(prefix):])
                    return True
                except (KeyError, IndexError, TypeError, ValueError):
                    continue
            return False
        for e in self.expansions:
            if e["id"] != ident: continue
            if e["source"] == source and contains(e, pointer): return True
            if source == "program" and e["source"] == "stage" and contains(e, "/constraint/program" + pointer):
                return True
        return False

    def same_trial_expression(self, window, stage, pointer):
        """A parent program read also localizes a post-trial window whose candidate has the identical expression there."""
        sources = getattr(self, "trial_sources", None) or {}
        if window.get("source_id") not in sources or not self.covers("program", stage, pointer):
            return False
        try:
            trial = sources[window["source_id"]]["programs"][self.descriptor["task_id"]][stage]
            return temporal._pointer_value(trial, pointer) == temporal._pointer_value(self.programs[stage], pointer)
        except (KeyError, IndexError, TypeError, ValueError):
            return False

    def canonical_diagnosis(self, diagnosis):
        result = copy.deepcopy(diagnosis)
        unknown = sorted({w for item in result["cases"] + result["prior_issue_reviews"]
                          for w in item["window_ids"]} - set(self.windows))
        if unknown:
            raise ValueError(f"Unknown evidence window ids: {unknown}; cite supplied window_id values")
        # The provider's strict response-schema subset does not support uniqueItems.
        for item in result["cases"] + result["prior_issue_reviews"]:
            if len(item["window_ids"]) != len(set(item["window_ids"])):
                raise ValueError("Duplicate evidence window ids")
        for case in result["cases"]:
            windows = [self.windows[w] for w in case.pop("window_ids")]
            case["evidence_windows"] = [{"update": w["update"], "start_step": w["control_steps"][0],
                "end_step": w["control_steps"][-1], "evidence_refs": w["evidence_refs"]} for w in windows]
            case["evidence_refs"] = list(dict.fromkeys(r for w in windows for r in w["evidence_refs"]))
            condition, sid = case["blocked_condition"], case["stage_id"]
            if condition["pointer"]:
                if condition["source"] == "program":
                    program_read = all((self.covers('trial',w['source_id'],'/programs/'+sid+condition['pointer'])
                        or self.same_trial_expression(w, sid, condition['pointer']))
                        if w.get('evidence_role')=='post_trial' else self.covers('program',sid,condition['pointer'])
                        for w in windows)
                    if not program_read:
                        raise ValueError("Localized program condition requires a supplied program read")
                    trace_key = condition["pointer"].replace("~", "~0").replace("/", "~1")
                    trace_path = f"/measurements/{sid}/program_diagnostics/expression_trace/{trace_key}"
                    if not any(self.covers("window", w["window_id"], trace_path) for w in windows):
                        raise ValueError("Localized program condition requires its supplied expression trace")
                elif not any(self.covers("window", w["window_id"],
                        f"/measurements/{sid}/base_diagnostics" + condition["pointer"]) for w in windows):
                    raise ValueError("Localized base condition requires a supplied base diagnostic read")
        for issue in result["prior_issue_reviews"]:
            issue["evidence_refs"] = list(dict.fromkeys(r for wid in issue.pop("window_ids")
                                                       for r in self.windows[wid]["evidence_refs"]))
            index = next(i for i, p in enumerate(self.prior) if p["case_id"] == issue["case_id"])
            if issue["resolution"] != "insufficient_evidence" and not self.covers("memory", "prior_issues", f"/{index}"):
                raise ValueError("Resolving a prior issue requires reading its original criterion")
        result["additional_windows"] = []
        temporal.validate_structured_diagnosis(result, self.descriptor, self.videos, self.trajectories,
            self.evidence, list(self.windows.values()), self.cfg["temporal_evidence"],
            self.cfg["feedback"].get("physical_probes", {}), self.prior,
            evidence_programs=getattr(self,'evidence_programs',None))
        return result

    def validate_response(self, response):
        if response["decision"] == "finish":
            if response["diagnosis"] is None or response["windows"] or response["details"]:
                raise ValueError("Finish requires a diagnosis and no evidence requests")
            self.canonical_diagnosis(response["diagnosis"])
        else:
            if response["diagnosis"] is not None or not (response["windows"] or response["details"]):
                raise ValueError("Read requires requests and diagnosis=null")
            for r in response["windows"]:
                if r["update"] not in self.videos or not 1 <= r["start_step"] <= r["end_step"] <= self.videos[r["update"]]["frames"]:
                    raise ValueError("Requested window is outside archived video")
                if r["end_step"] - r["start_step"] + 1 > self.options["window_steps"]:
                    raise ValueError("Requested window exceeds control-step budget")
            for request in response["details"]:
                self.resolve_detail(request)

    def run(self, preview_only=False):
        started = time.monotonic()
        metrics = []
        for round_index in range(self.options["max_rounds"]):
            packet, schema = self.packet(round_index), self.schema()
            folder = self.folder / f"read_{round_index:02d}"
            measurement = packet_measure(packet, schema)
            if measurement["text_tokens"] > self.options["text_token_budget"]:
                raise ValueError("Bounded review packet exceeds configured token budget")
            metrics.append({"round": round_index, **measurement, "image_count": len(self.windows),
                            "continuous_frames": sum(len(w["control_steps"]) for w in self.windows.values())})
            temporal.write(self.folder / "request_metrics.json", metrics)
            if preview_only:
                temporal.write(folder / "packet.json", packet)
                temporal.write(folder / "response.schema.json", schema)
                (folder / "prompt.txt").write_text(PROMPT + "\nINPUT:\n" + dumps(packet))
                return {"task_id": self.descriptor["task_id"], "preview_only": True, **metrics[0]}
            response = temporal.call_agent(self.cfg, folder, PROMPT, packet, schema,
                [w["image_path"] for w in self.windows.values()], self.validate_response)
            self.validate_response(response)
            if response["decision"] == "finish":
                diagnosis = self.canonical_diagnosis(response["diagnosis"])
                break
            if round_index == self.options["max_rounds"] - 1:
                temporal.write(self.folder / "budget_exhausted.json", {"response": response,
                    "status": "no_final_diagnosis", "revision_generated": False})
                raise RuntimeError("Evidence reading budget exhausted without a final diagnosis; no revision generated")
            self.process_reads(response)
        coverage = {"task_id": self.descriptor["task_id"], "reading_protocol": "bounded_v1",
            "checkpoint_updates": list(self.videos), "trend_checkpoint_updates": diagnosis["training_trend"]["checkpoint_updates"],
            "numeric_timeline_steps": 0, "summarized_recorded_steps": sum(h["recorded_steps"] for h in self.history),
            "unique_exact_states": len(self.evidence), "windows": list(self.windows.values()),
            "full_video_claimed_viewed": False, "physical_probes_executed": 0,
            "evidence_requests": self.read_log, "request_metrics": metrics, "wall_seconds": time.monotonic() - started}
        probes = []
        for request in diagnosis["physical_probes"]:
            linked = [c["case_id"] for c in diagnosis["cases"] if any(w["update"] == request["update"]
                and w["start_step"] <= request["start_step"] <= w["end_step"] for w in c["evidence_windows"])]
            rows = self.trajectories[self.videos[request["update"]]["trajectory"]]
            probes.append({**request, "task_id": self.descriptor["task_id"], "case_ids": linked,
                "source_evidence_refs": [rows[request["start_step"]]["evidence_ref"]], "executed": False,
                "status": "requested_pending_execution" if self.cfg["feedback"].get("physical_probes", {}).get("enabled") else "pending_unavailable"})
        review = {"task_id": self.descriptor["task_id"], "diagnosis": diagnosis,
                  "coverage": coverage, "probe_requests": probes, "evidence_requests": self.read_log}
        temporal.write(self.folder / "coverage.json", coverage)
        temporal.write(self.folder / "structured_review.json", review)
        return review, self.evidence, list(self.windows.values()), coverage


def prepare_bounded_reviews(cfg, destination, descriptors, trajectories, before, episodes, histories, memory,
                            *, preview_only=False):
    options = cfg["feedback"]["evidence_reading"]
    validate_options(options)
    tokenizer()  # Initialize once before workers; no repeated tokenizer fetches.
    started = time.monotonic()
    def review(item):
        index, (_, descriptor) = item
        return TaskReader(cfg, Path(destination) / "temporal_reviews" / f"task_{index:03d}", descriptor,
                          trajectories, before, histories, memory).run(preview_only)
    # Workers share read-only trajectories/replay, and write separate task folders.
    # map preserves descriptor order for stable aggregation and physical-probe budgets.
    with ThreadPoolExecutor(max_workers=options["task_workers"]) as pool:
        results = list(pool.map(review, enumerate(descriptors.items())))
    metrics = {"reading_protocol": "bounded_v1", "preview_only": preview_only,
        "wall_seconds": time.monotonic() - started, "task_workers": options["task_workers"],
        "text_token_budget_per_request": options["text_token_budget"],
        "tasks": results if preview_only else [dict(task_id=r[0]["task_id"], requests=r[3]["request_metrics"],
                                                   wall_seconds=r[3]["wall_seconds"]) for r in results]}
    temporal.write(Path(destination) / "reading_metrics.json", metrics)
    if preview_only: return metrics
    reviews, evidence, images, coverage = [], {}, [], []
    for r, e, v, c in results:
        reviews.append(r); evidence.update(e); images.extend(v); coverage.append(c)
    temporal.write(Path(destination) / "temporal_review.json", {"diagnosis_mode": "structured_v1",
        "reading_protocol": "bounded_v1", "reviews": reviews,
        "archive_hashes": [digest(h["manifest"]) for h in histories]})
    return reviews, evidence, images, coverage


def main():
    """Measure first inputs from an existing replay archive, without provider calls."""
    import gzip
    from .config import load, path
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--source-feedback", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    cfg, source, output = load(args.config), path(args.source_feedback), path(args.output)
    if output.exists(): raise ValueError("Preview output must be a new directory")
    parent_cfg = load(source.parent.parent / "resolved_config.json")
    descriptors = read(source / "parent_descriptors.json")
    update = int(source.name.split("_")[-1])
    histories, trajectories = temporal.load_history(parent_cfg, source.parent.parent, update, descriptors)
    with gzip.open(source / "baseline_replay.json.gz", "rt") as stream:
        before = json.load(stream)
    packet = read(source / "packet.json")
    memory = packet.get("case_memory", [])
    if packet.get("prior_trial_review"):
        memory = [*memory, {"trial_review": packet["prior_trial_review"]}]
    result = prepare_bounded_reviews(cfg, output, descriptors, trajectories, before, [], histories, memory, preview_only=True)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
