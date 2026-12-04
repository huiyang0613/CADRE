"""Generic shared-program revisions and physical replay, independent of simulator.

No failure taxonomy selects editable fields. JSON tree edits operate on an
entire constraint program. The frozen interpreter, native evaluator and PPO
are outside the generated artifact.
"""
from __future__ import annotations

import copy
import hashlib
import json
from collections import defaultdict

import torch

from cadre.rewards.program import VERSION, identity_program, validate_program, ProgramConstraintScoreSession
from .stage_interface import template_id

PROTOCOL = "cadre.feedback.program.v1"
PROMPT = """You are the constraint revision agent in a frozen multi-task PPO experiment.
Diagnose the earliest blocked or incorrectly scored phase using synchronized
physical trajectories, rendered frames and prior trial memory. Distinguish
observation, causal hypothesis and demonstrated contradiction. You decide the
repair; there is NO mapping from diagnosis labels to allowed parameter fields.

Revise shared executable constraint programs using generic add/remove/replace/
connect tree edits. Programs may compose arbitrary available physical inputs,
derived expressions, temporal registers, stage conditions, dependencies and
continuous satisfaction functions in the supplied fixed language. Definitions
are pure derived functions. Outputs score in [0,1] and complete are mandatory.
The base score/complete/details remain available as reusable components.
Replacing an entire program at path '' is valid. New programs start from the
identity program in the packet. Do not invent measurements. Report unavailable
measurements explicitly. Use role placeholders so one revision applies across
all instances of a shared template. Edit several coupled templates if needed.

The native success evaluator, simulation, policy, PPO, observation layout,
language interpreter, global reward sum and validation rules are fixed. Changes
are generated descriptor artifacts, never changes to those source files. A
native success signal is an independent outcome, not proof of a prescribed grasp.
Do not equate an old descriptor joint range with the effective simulator range;
the independent success contract and observation metadata identify runtime limits.

Each edited template needs evidence references PRESENT in physical_evidence and
at least one executable check specifying which score/complete/valid/diagnostic
must change on a cited state. Checks are hypotheses, not independent ground truth.
Use alternative causes and future native/phase regression criteria. Trials may
be proposed without proof that the current predicate is wrong. Offline checks
cannot demonstrate improved learning. Respect the shared template scope and
review previous unresolved issues before proposing more edits. A keep decision
needs an explicit explanation; flat zero success alone is not evidence of good
constraints. Answer only the supplied JSON schema. Do not use external tools.
"""


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def revision_prompt(*, require_checks=True):
    if require_checks:
        return PROMPT
    return PROMPT.replace(
        "at least one executable check specifying which score/complete/valid/diagnostic\n"
        "must change on a cited state. Checks are hypotheses, not independent ground truth.",
        "a concrete explanation of the intended behavior change. Executable offline\n"
        "checks are optional (checks=[] is valid); they are advisory hypotheses,\n"
        "not admission criteria or independent ground truth. A missing diagnostic\n"
        "or a failed check is recorded for the next interaction review.")


def response_schema(*, require_checks=True):
    string = {"type": "string"}
    def obj(properties):
        return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}
    operation = obj({"op": {"type": "string", "enum": ["add", "remove", "replace", "connect"]},
                     "path": string, "value_json": string})
    check = obj({"evidence_ref": string, "quantity": string,
                 "relation": {"type": "string", "enum": ["increase", "decrease", "true", "false", "equal"]},
                 "minimum_delta": {"type": "number"}})
    edit = obj({"template_id": string, "parent_program_hash": string,
                "hypothesis": string, "alternatives": string, "expected_online_effect": string,
                "evidence_refs": {"type": "array", "items": string, "minItems": 1},
                "operations": {"type": "array", "items": operation, "minItems": 1},
                "checks": {"type": "array", "items": check, "minItems": 1 if require_checks else 0}})
    return obj({"summary": string, "decision": {"type": "string", "enum": ["revise", "keep"]},
                "edits": {"type": "array", "items": edit}, "unavailable_measurements": {"type": "array", "items": string}})


def programs(descriptors):
    result = {}
    for task, descriptor in descriptors.items():
        for stage in descriptor["stages"]:
            c = stage["constraint"]; template = template_id(stage)
            program = c.get("program", identity_program())
            if template in result and result[template]["program"] != program:
                raise ValueError("Shared template programs disagree")
            item = result.setdefault(template, {"program": copy.deepcopy(program), "program_hash": digest(program), "locations": []})
            item["locations"].append({"task_id": task, "stage_id": stage["id"]})
    return result


def tree_edit(root, operation):
    op, pointer = operation["op"], operation["path"]
    value = None if op == "remove" else json.loads(operation["value_json"])
    if op == "connect" and (not isinstance(value, dict) or set(value) != {"ref"}):
        raise ValueError("connect value must be a definition reference")
    if pointer == "":
        if op not in {"replace", "add"}: raise ValueError("Program root must remain an object")
        return value
    if not pointer.startswith("/"): raise ValueError("Edit path must be a JSON pointer")
    keys = [x.replace("~1", "/").replace("~0", "~") for x in pointer[1:].split("/")]
    parent = root
    for key in keys[:-1]: parent = parent[int(key)] if isinstance(parent, list) else parent[key]
    key = keys[-1]
    if isinstance(parent, list):
        index = len(parent) if key == "-" else int(key)
        if index < 0 or index > len(parent): raise ValueError("Invalid list edit index")
        if op == "add": parent.insert(index, value)
        elif op == "remove": parent.pop(index)
        else: parent[index] = value
    elif isinstance(parent, dict):
        if op == "add" and key in parent: raise ValueError("add requires an absent key")
        if op != "add" and key not in parent: raise ValueError("Edit path not found")
        if op == "remove": del parent[key]
        else: parent[key] = value
    else: raise ValueError("Edit parent must be a mapping or list")
    return root


def apply_response(response, descriptors, evidence, *, require_checks=True):
    """Apply tree edits; optional assertions never relax program execution rules."""
    import jsonschema
    from cadre.feedback.revisions import _validate_descriptor
    jsonschema.validate(response, response_schema(require_checks=require_checks))
    if (response["decision"] == "keep") != (not response["edits"]):
        raise ValueError("Decision and edits disagree")
    catalog = programs(descriptors); revised = copy.deepcopy(descriptors); deltas = []; seen = set()
    for edit in response["edits"]:
        template = edit["template_id"]
        if template not in catalog or template in seen: raise ValueError("Unknown or duplicate template edit")
        seen.add(template); original = catalog[template]
        if edit["parent_program_hash"] != original["program_hash"]: raise ValueError("Stale program hash")
        if not set(edit["evidence_refs"]) <= set(evidence): raise ValueError("Evidence was not supplied to agent")
        source_tasks = {loc["task_id"] for loc in original["locations"]}
        if any(evidence[r]["task_id"] not in source_tasks for r in edit["evidence_refs"]):
            raise ValueError("Evidence does not instantiate the edited template")
        for check in edit["checks"]:
            if not require_checks and check["evidence_ref"] not in evidence:
                raise ValueError("Check evidence was not supplied to agent")
            if require_checks and (check["evidence_ref"] not in edit["evidence_refs"]
                                   or not math_finite_nonnegative(check["minimum_delta"])):
                raise ValueError("Checks require linked evidence and a nonnegative finite delta")
        updated = copy.deepcopy(original["program"])
        for operation in edit["operations"]: updated = tree_edit(updated, operation)
        validate_program(updated)
        if updated == original["program"]: raise ValueError("Revision does not change the program")
        for loc in original["locations"]:
            stage = next(s for s in revised[loc["task_id"]]["stages"] if s["id"] == loc["stage_id"])
            stage["constraint"]["program"] = copy.deepcopy(updated)
            deltas.append({**loc, "template_id": template, "old_program": original["program"], "new_program": updated})
    for task, descriptor in revised.items():
        _validate_descriptor(descriptor)
        if descriptor["final_constraints"] != descriptors[task]["final_constraints"]:
            raise ValueError("Independent final descriptor goals changed")
        for i, stage in enumerate(descriptor["stages"]):
            spec = stage["constraint"].get("program", {})
            if "dependencies" in spec and any(s not in [x["id"] for x in descriptor["stages"][:i]] for s in spec["dependencies"]):
                raise ValueError("Dependencies must form an ordered DAG")
    return revised, deltas


def math_finite_nonnegative(value):
    import math
    return not isinstance(value, bool) and math.isfinite(value) and value >= 0


class RecordedPairs(dict):
    """A recorded contact map lists only the touching pairs; any other pair is not in contact."""

    def __init__(self, pairs, device):
        super().__init__({tuple(pair): torch.ones(1, dtype=torch.bool, device=device) for pair in pairs})
        self.device = device

    def __missing__(self, pair):
        return torch.zeros(1, dtype=torch.bool, device=self.device)


def tensor_state(state, *, device="cpu"):
    out = {}
    for group, values in state.items():
        if group in {"contacts", "support_contacts", "native_contacts"}:
            out[group] = RecordedPairs(values, device)
        elif group == "joints":
            out[group] = {name: torch.tensor([v], dtype=torch.float32, device=device) for name, v in values.items()}
        elif group in ("gripper", "robot", "action"):
            out[group] = {name: torch.as_tensor(v, device=device, dtype=torch.float32).unsqueeze(0) for name, v in values.items()}
        else:
            out[group] = {name: {field: torch.as_tensor(v, device=device, dtype=torch.bool if group == "finger_contacts" and field in {"left", "right"} else torch.float32).unsqueeze(0)
                                  for field, v in entry.items()} for name, entry in values.items()}
    return out


def scalar(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().item() if value.numel() == 1 else value.detach().cpu().tolist()
    return value


def replay(descriptors, reward, trajectories, *, device="cpu", diagnostics_mode="basic"):
    """Replay all archived states with the SAME Torch interpreter as training."""
    records, episodes = {}, []
    for filename, rows in trajectories.items():
        if not rows: raise ValueError("Empty trajectory")
        task = rows[0]["task_id"]; descriptor = descriptors[task]
        session = ProgramConstraintScoreSession(descriptor, reward, device=device,
                                                diagnostics_mode=diagnostics_mode,
                                                capture_expression_trace=diagnostics_mode == "preserve_v1")
        session.reset(tensor_state(rows[0]["state"], device=device))
        stats = {s["id"]: {"max_score": 0., "complete_once": False, "max_phase": 0, "score_sum": 0.} for s in descriptor["stages"]}
        total = 0.
        for row in rows[1:]:
            state = tensor_state(row["state"], device=device)
            result = session.step(state)
            measurements = {}
            for stage in descriptor["stages"]:
                sid = stage["id"]; value = result["constraints"][sid]
                detail = {k: scalar(v) for k, v in value["details"].items()}
                item = {"score": scalar(value["score"]), "complete": scalar(value["complete"]),
                        "valid": detail.get("program_valid", True), "diagnostics": detail}
                if diagnostics_mode == "preserve_v1":
                    def unpack(value):
                        if isinstance(value, dict): return {k: unpack(v) for k, v in value.items()}
                        if isinstance(value, (list, tuple)): return [unpack(v) for v in value]
                        return scalar(value)
                    item.update({key: unpack(value[key]) for key in ("base_diagnostics", "program_diagnostics")
                                 if key in value})
                measurements[sid] = item
                st = stats[sid]; st["max_score"] = max(st["max_score"], item["score"])
                st["complete_once"] |= item["complete"]; st["score_sum"] += item["score"]
                st["max_phase"] = max(st["max_phase"], int(detail.get("phase_index", 0)))
                st["final"] = item
            total += scalar(result["reward"])
            records[row["evidence_ref"]] = {"task_id": task, "control_step": row["control_step"], "stages": measurements}
        episodes.append({"task_id": task, "trajectory": filename, "steps": len(rows) - 1,
                         "native_success": any(r.get("native_success", False) for r in rows),
                         "return": total, "stages": stats})
    return records, episodes


def resolve_check_quantity(stage, quantity):
    """Read a check across flat evaluator and preserved program diagnostics.

    Runtime fields retain their meaning. A flat diagnostic path can refer to a
    declared program diagnostic that is not in the flat runtime map. Never
    substitute a base measurement for an absent program field.
    """
    def read_path(path):
        value = stage
        for key in path.split("."):
            value = value[key]
        return value

    try:
        return read_path(quantity), quantity
    except KeyError:
        if not quantity.startswith("diagnostics."):
            raise
        resolved = "program_diagnostics." + quantity
        return read_path(resolved), resolved


def validate_revision(response, before, after, descriptors):
    checks, errors = [], []
    for edit in response["edits"]:
        for check in edit["checks"]:
            ref = check["evidence_ref"]; task = before[ref]["task_id"]
            stage_ids = [s["id"] for s in descriptors[task]["stages"]
                         if template_id(s) == edit["template_id"]]
            for sid in stage_ids:
                def get(record):
                    return resolve_check_quantity(record[ref]["stages"][sid], check["quantity"])
                (old, old_path), (new, new_path) = get(before), get(after)
                relation = check["relation"]; delta = check["minimum_delta"]
                passed = ((new - old > delta) if relation == "increase" else (old - new > delta) if relation == "decrease"
                          else new is True if relation == "true" else new is False if relation == "false" else abs(new - old) <= delta)
                checks.append({**check, "template_id": edit["template_id"], "stage_id": sid,
                    "old": old, "new": new, "old_quantity_path": old_path,
                    "new_quantity_path": new_path, "passed": bool(passed)})
                if not passed: errors.append(f"Hypothesis check failed: {ref}/{sid}/{check['quantity']}")
    return {"passed": not errors, "scope": "all_recorded_states_and_proposal_hypotheses", "checks": checks,
            "errors": errors, "checked_states": len(after), "online_learning_validated": False,
            "note": "Agent-authored checks test its hypothesis, not native correctness or improved learning. Next training block is an explicit trial."}
