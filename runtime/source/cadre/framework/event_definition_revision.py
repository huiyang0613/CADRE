"""Fixed event identities with revisable executable definitions.

A revision is checked for structure and provenance, not physical truth or
learning efficacy: those require subsequent interaction. The interpreter and
initial descriptors stay fixed.
"""
from __future__ import annotations

import copy
import inspect

from cadre.rewards import tensor_constraints
from . import fixed_event_revision as v1

SCOPE = "fixed_event_definitions_v2"

PROMPT = """Submit one revision after diagnosing interaction bottlenecks. The aim
is better physical progress across the blocked event and its neighboring events.
An old predicate need not be a false-positive/false-negative classifier to warrant
a learning-oriented revision. Inspect approach direction, opportunities to act,
continuous guidance and temporal transitions. Distinguish an evidence-supported
trial hypothesis from demonstrated causation or improved learning.

Freeze task/subtask identity, stage IDs/order/dependencies and the event identities,
meanings and phase order listed in event_contracts. Inside these events you may
REWRITE geometric relations, satisfaction functions, thresholds, contact/stability
judgments, temporal memory and associated continuous score definitions. Existing
definitions/registers and score/complete/hold_valid/acquired/phase expressions may
be replaced; there is NO requirement to retain old predicates as conjuncts.
Preserve the physical meaning of each event: do not replace grasping with pushing,
delete/bypass an event, or count tipping/contact alone as successful grasp/lift.
Simulator geometry, measured observation API, native success, PPO and global
reward aggregation remain fixed. Constraint geometry is editable data, not a
change to physical objects. Never invent fingertip offsets or new measurements.

Use response.edits for generic program tree edits (root replacement is allowed).
Programs must retain every named event definition listed in event_contracts.
Each event definition is an executable boolean predicate contributing to
outputs.complete, directly or via other definitions/registers. Expose each under
diagnostics using its exact event name. Helper definitions/registers may change
freely; reserve event_ names for the supplied events. Existing base measurements
are reusable but are not ground truth. Use canonical phase_names when emitting
outputs.phase, preserve phase meanings/order and never emit unused phase indices.
For grasp emit hold_valid and
acquired so revised holding/acquisition reaches the next stage. References to
memory/next must use declared registers; register next expressions read old memory,
not next. Event predicates may represent witnessed past events: open alignment
precedes closing, holding precedes release. Do not require mutually exclusive
physical states simultaneously; preserve event order through appropriate witnesses.
Use the supplied generic language with role placeholders.

geometry_edits can replace values at editable_geometry_paths. All other event
definition changes belong in programs. Geometry-only proposals have
response.decision=keep and no program edits, but their case decision is revise.
Every diagnosed case needs a revise/keep reason, exact paths, expected behavior
at the preceding/blocked/following event, independent native expectation and
falsification criterion. Upstream-blocked stages may stay unchanged. A lack of
retrospective proof of learning gain alone is not a reason to keep a diagnosed
learning bottleneck unchanged. Do not force unsupported changes.

Read prior_trial_review: compare its physical predictions with current evidence,
retain useful changes and correct persistent or newly introduced bottlenecks.
Scores from different definitions are not comparable evidence of improvement.
Checks must be []: no candidate evaluation/selection or claimed online experiment.
Use supplied parent hashes and physical_evidence references. Diagnoses inspected
the original recordings; this revision receives their findings and reference
catalog, not newly watched videos. Return the schema in Chinese, without tools.
"""

# These identities document the existing evaluators; they are not a failure/fix
# lookup. The five grasp identities correspond to completion_evidence in order.
GRASP_EVENTS = [
    ("event_open_alignment", "open_jaw_segment_intersects_grasp_region", "open approach and grasp alignment"),
    ("event_closing", "measured_closing_travel", "actual closing after open alignment"),
    ("event_bilateral_contact", "stable_bilateral_object_contact", "stable bilateral object contact"),
    ("event_relative_stability", "stable_relative_position", "stable gripper/object relative relation"),
    ("event_lifting", "object_lift_relative_to_episode_start", "lifting the held object"),
]
PLACE_EVENTS = [
    ("event_transport", "holding_transport", "transport after grasp/lift"),
    ("event_geometry", "in_region_geometry", "object inside the target region"),
    ("event_support", "support_contact", "target supports the placed object"),
    ("event_release", "released", "release after target geometry and support"),
    ("event_settling", "settled", "placed object settles"),
]


def event_contract(stage):
    c = stage["constraint"]
    if c["operator"] == "grasp_lift" and c["phase_contract"].get("closure_model") == "contact_verified.v1":
        events = GRASP_EVENTS
        if c.get("completion_evidence") != [e[1] for e in events]:
            raise ValueError("Grasp event identities differ from the existing contract")
        phases = ["approach", "open_aligned", "closing", "holding_lifting"]
        extra = ["hold_valid", "acquired"]
    elif c["operator"] == "in_region" and c.get("require_release"):
        events = PLACE_EVENTS
        # The existing placement evaluator emits only 2/3/4. Padding labels
        # retain those numeric identities without inventing two extra events.
        phases = ["unused_0", "unused_1", "transport", "inside_region", "released_settling"]
        extra = []
    else:
        raise ValueError("This event scope needs an explicit existing-event contract for this operator")
    return {"stage_id": stage["id"], "operator": c["operator"],
            "template_id": c["phase_contract"]["template_id"],
            "depends_on": stage["depends_on"], "phase_names": phases,
            "events": [{"definition": name, "event_type": kind, "meaning": meaning}
                       for name, kind, meaning in events],
            "required_outputs": ["score", "complete", "phase", *extra]}


def event_contracts(descriptors):
    return [{"task_id": task, **event_contract(stage)}
            for task, d in descriptors.items() for stage in d["stages"]]


def evaluator_source():
    """One exact source excerpt, instead of expecting an agent to infer formulas."""
    return "\n\n".join(inspect.getsource(f) for f in (
        tensor_constraints.interaction_alignment, tensor_constraints._closure_geometry,
        tensor_constraints._observe_contact_grasp, tensor_constraints._evaluate_contact_grasp,
        tensor_constraints.evaluate_precise))


def editable_geometry_paths(descriptors):
    rows = v1.editable_geometry_paths(descriptors)
    for row in rows:
        stage = next(s for s in descriptors[row["task_id"]]["stages"] if s["id"] == row["stage_id"])
        for key, value in stage["constraint"]["phase_contract"].items():
            # jaw_max_opening_m calibrates the measured physical aperture; it is
            # not a satisfaction threshold. Identity/structural booleans are fixed.
            if type(value) in (int, float) and key != "jaw_max_opening_m":
                row["paths"].append("/phase_contract/" + key)
        row["paths"] = sorted(set(row["paths"]))
    return rows


extend_schema = v1.extend_schema


def _complete_dependencies(program):
    """Trace executable definition/register dependencies, including temporal ones."""
    seen_defs, seen_regs = set(), set()

    def visit(value):
        if not isinstance(value, dict):
            return
        if "ref" in value:
            name = value["ref"]
            if name not in seen_defs:
                seen_defs.add(name)
                visit(program["definitions"][name])
        if "read" in value and value["read"][0] in ("memory", "next"):
            name = value["read"][1]
            if name not in seen_regs:
                seen_regs.add(name)
                for expr in program["memory"][name].values():
                    visit(expr)
        for arg in value.get("args", []):
            visit(arg)

    visit(program["outputs"]["complete"])
    return seen_defs


def validate_event_program(stage, program):
    contract = event_contract(stage)
    if program.get("dependencies", stage["depends_on"]) != stage["depends_on"]:
        raise ValueError("Existing stage dependencies cannot change")
    if program.get("phase_names") != contract["phase_names"]:
        raise ValueError("Existing phase identities/order cannot change")
    names = {e["definition"] for e in contract["events"]}
    if {k for k in program["definitions"] if k.startswith("event_")} != names:
        raise ValueError("Existing event definitions cannot be deleted/renamed or new events inserted")
    if not names <= _complete_dependencies(program):
        raise ValueError("Every existing event must contribute to completion, not just diagnostics")
    if not set(contract["required_outputs"]) <= program["outputs"].keys():
        raise ValueError("Revised events need explicit phase and shared holding/acquisition outputs")
    for name in names:
        if program.get("diagnostics", {}).get(name) != {"ref": name}:
            raise ValueError("Every event definition needs an observable diagnostic")


def apply_response(value, descriptors, evidence):
    revised, deltas = v1.apply_response(value, descriptors, evidence,
        geometry_paths=editable_geometry_paths, program_validator=lambda before, after: None)
    for task, descriptor in revised.items():
        for stage in descriptor["stages"]:
            original = next(s for s in descriptors[task]["stages"] if s["id"] == stage["id"])
            if stage["constraint"].get("program") != original["constraint"].get("program"):
                validate_event_program(original, stage["constraint"]["program"])
            c = stage["constraint"]["phase_contract"]
            for key in ("open_min_fraction", "close_max_fraction", "release_min_fraction", "lift_fraction"):
                if key in c and not 0 <= c[key] <= 1:
                    raise ValueError("Fraction threshold must be in [0,1]")
            if type(c["stable_grasp_steps"]) is not int or c["stable_grasp_steps"] < 1:
                raise ValueError("Stability duration must be a positive integer")
    for delta in deltas:
        stage = next(s for s in descriptors[delta["task_id"]]["stages"] if s["id"] == delta["stage_id"])
        delta["event_contract"] = event_contract(stage)
        if "new_program" in delta:
            delta["event_definitions"] = [{**e,
                "before": copy.deepcopy(delta["old_program"]["definitions"].get(e["definition"])),
                "after": copy.deepcopy(delta["new_program"]["definitions"][e["definition"]])}
                for e in delta["event_contract"]["events"]]
    return revised, deltas
