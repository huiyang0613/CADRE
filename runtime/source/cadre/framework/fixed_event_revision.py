"""Admission boundary for geometry edits and extra predicates in existing events.

This is a scope/identity check, not evidence that a revision improves learning.
"""
from __future__ import annotations

import copy
import json
import math

from cadre.feedback import program as protocol


PROMPT = """Submit one revision for the supplied task(s), from their completed five
episode diagnoses. Keep all task/subtask types, stage IDs/order/dependencies,
event types/order, physical geometry, observation API, PPO, native success and
reward weights fixed. The editable space is ONLY:

1. geometry_edits: replace an existing geometric constraint value at one of the
supplied editable_geometry_paths. These are constraint regions/tolerances, not
changes to simulator objects. Each edit identifies task_id, stage_id, exact path
relative to constraint, JSON value, hypothesis and real evidence references.
Do not loosen a completion condition simply to count failed behavior as success.
Do not invent unmeasured fingertip geometry or unjustified thresholds.

2. response.edits: extra judgment predicates inside existing events, in the fixed
program language. Keep outputs.score EXACTLY the parent score expression. Keep
phase_names and dependencies unchanged (omit them when absent); outputs.phase
must stay absent or the original expression. outputs.complete must retain the
parent complete expression as an unchanged conjunct (including through refs).
Any hold_valid output must contain base.details.hold_valid as a conjunct;
acquired outputs cannot be added/changed. Existing definitions/registers are
immutable; add new ones for extra predicates. Do not bypass base contact, closing,
stability or lift events. Additional outputs.valid may reject invalid completion.
Only use available state fields: recorded action is evidence, NOT automatically
an executable state input. A missing measurement must be reported, never invented.

Geometry-only changes use response.decision=keep and response.edits=[], with
geometry_edits carrying the actual revision. Program changes use decision=revise.
No supported repair may use both empty lists with a clear keep explanation.
Every case needs one revise/keep decision. edit_paths lists the actual constraint
or program paths affected. State expected phase/native behavior and falsification.
Checks must be []; no candidate selection or retrospective learning test runs.
Use template hashes from programs. All evidence IDs must be from physical_evidence.
Diagnoses already inspected the original video/timelines; this submission contains
their conclusions and the reference catalog, not newly watched videos.
Return the schema, in Chinese, without tools. A submitted trial is not proof of gain.
"""


GEOMETRIC_SCALARS = {"align_tolerance_m", "enclosure_tolerance_m", "relative_motion_tolerance_m",
                     "footprint_tolerance_m", "height_tolerance_m", "region_margin_fraction"}


def editable_geometry_paths(descriptors):
    result = []
    for task, descriptor in descriptors.items():
        for stage in descriptor["stages"]:
            c = stage["constraint"]
            paths = [f"/phase_contract/{k}" for k in sorted(GEOMETRIC_SCALARS) if k in c["phase_contract"]]
            for index, region in enumerate(c["phase_contract"].get("interaction_regions", [])):
                paths += [f"/phase_contract/interaction_regions/{index}/{k}"
                          for k in ("position", "rotation", "half_size") if k in region]
            if "reference_local_region" in c:
                paths += [f"/reference_local_region/{k}" for k in ("position", "rotation", "half_size")
                          if k in c["reference_local_region"]]
            result.append({"task_id": task, "stage_id": stage["id"], "paths": paths})
    return result


def extend_schema(schema):
    string = {"type": "string"}
    props = {"task_id": string, "stage_id": string, "path": string, "value_json": string,
             "hypothesis": string, "evidence_refs": {"type": "array", "items": string, "minItems": 1}}
    schema["properties"]["geometry_edits"] = {"type": "array", "items": {
        "type": "object", "properties": props, "required": list(props), "additionalProperties": False}}
    schema["required"].append("geometry_edits")
    return schema


def contains_conjunct(expression, required, definitions):
    if expression == required:
        return True
    if set(expression) == {"ref"}:
        return contains_conjunct(definitions[expression["ref"]], required, definitions)
    return expression.get("op") == "and" and any(
        contains_conjunct(e, required, definitions) for e in expression["args"])


def validate_program_scope(before, after):
    for field in ("phase_names", "dependencies"):
        if before.get(field) != after.get(field):
            raise ValueError(f"Fixed event scope forbids changing {field}")
    for section in ("definitions", "memory"):
        if any(after[section].get(k) != v for k, v in before[section].items()):
            raise ValueError("Existing predicates/registers cannot be rewritten in fixed event scope")
    old, new = before["outputs"], after["outputs"]
    for name in ("score", "phase", "acquired"):
        if old.get(name) != new.get(name):
            raise ValueError(f"Fixed event scope forbids changing output {name}")
    for name in ("complete", "valid", "hold_valid"):
        required = old.get(name)
        if name == "hold_valid" and name in new and required is None:
            required = {"read": ["base", "details", "hold_valid"]}
        if required is not None and (name not in new or not contains_conjunct(new[name], required, after["definitions"])):
            raise ValueError(f"Additional rule must retain the existing {name} condition")


def apply_response(value, descriptors, evidence, *, geometry_paths=None, program_validator=None):
    """Assemble geometry and additional predicates while freezing event contracts."""
    from cadre.feedback.revisions import _validate_descriptor
    modified = copy.deepcopy(descriptors)
    allowed = {(x["task_id"], x["stage_id"]): x["paths"]
               for x in (geometry_paths or editable_geometry_paths)(descriptors)}
    deltas, seen = [], set()
    for edit in value["geometry_edits"]:
        key = edit["task_id"], edit["stage_id"]
        identity = (*key, edit["path"])
        if key not in allowed or edit["path"] not in allowed[key] or identity in seen:
            raise ValueError("Geometry edit must replace a unique allowed existing constraint field")
        seen.add(identity)
        if not edit["evidence_refs"] or any(r not in evidence or evidence[r]["task_id"] != key[0] for r in edit["evidence_refs"]):
            raise ValueError("Geometry edit needs supplied evidence from its own task")
        stage = next(s for s in modified[key[0]]["stages"] if s["id"] == key[1])
        original = copy.deepcopy(stage["constraint"])
        new_value = json.loads(edit["value_json"])
        leaf = edit["path"].rsplit("/", 1)[-1]
        if leaf in ("position", "half_size", "rotation"):
            import numpy as np
            a = np.asarray(new_value, dtype=float)
            expected = (3, 3) if leaf == "rotation" else (3,)
            if a.shape != expected or not np.isfinite(a).all():
                raise ValueError("Constraint region needs finite geometry with the existing dimensions")
            if leaf == "half_size" and not (a > 0).all():
                raise ValueError("Constraint half sizes must be positive")
            if leaf == "rotation" and (not np.allclose(a.T @ a, np.eye(3), atol=1e-5)
                                        or not np.isclose(np.linalg.det(a), 1., atol=1e-5)):
                raise ValueError("Constraint rotation must be a proper orthonormal matrix")
        elif (type(new_value) not in (int, float) or not math.isfinite(new_value) or new_value < 0
              or (leaf == "region_margin_fraction" and new_value >= .5)):
            raise ValueError("Invalid geometric tolerance")
        stage["constraint"] = protocol.tree_edit(stage["constraint"], {"op": "replace", "path": edit["path"], "value_json": edit["value_json"]})
        if stage["constraint"] == original:
            raise ValueError("Geometry edit does not change the constraint")
        deltas.append({"task_id": key[0], "stage_id": key[1],
            "template_id": original["phase_contract"]["template_id"], "change_kind": "geometric_relation",
            "path": edit["path"], "old_constraint": original, "new_constraint": copy.deepcopy(stage["constraint"])})
    revised, program_deltas = protocol.apply_response(value["response"], modified, evidence, require_checks=False)
    for delta in program_deltas:
        (program_validator or validate_program_scope)(delta["old_program"], delta["new_program"])
    for task, descriptor in revised.items():
        _validate_descriptor(descriptor)
        # Only the admitted constraints can differ; no task/stage/event metadata.
        frozen = copy.deepcopy(descriptor)
        for index, stage in enumerate(frozen["stages"]):
            stage["constraint"] = descriptors[task]["stages"][index]["constraint"]
        if frozen != descriptors[task]:
            raise ValueError("Fixed task/stage contract changed")
    return revised, [*deltas, *program_deltas]
