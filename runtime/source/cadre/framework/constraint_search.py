"""Structured constraint candidates, configurable replay audits and trial attribution.

The program language, PPO, native evaluator and initial descriptors are unchanged.
Replay selection is explicitly provisional: archived trajectories cannot establish
that a counterfactual policy would learn better after a reward revision.
"""
from __future__ import annotations

import copy
import gzip
import json
import math
from collections import defaultdict

import jsonschema
from pathlib import Path

from cadre.feedback import program as protocol
from .config import digest, read
from .temporal_evidence import (call_agent, pack_evidence, unpack_evidence,
                                encode_candidate_packet, EVIDENCE_ENCODING_NOTE)
from cadre.feedback.stage_interface import template_id

SEARCH_VERSION = "cadre.constraint_search.v1"
VALIDATION_MODES = {"replay_gated_v1", "advisory_v1", "direct_submit_v1"}
AUDIT_ERRORS = (ValueError, KeyError, IndexError, TypeError, RuntimeError, jsonschema.ValidationError)
CANDIDATE_PROMPT = """You propose alternative shared constraint programs for a diagnosed bottleneck.
Use the physical observations, continuous windows, base/program diagnostics and
all checkpoint trends. Cross-task review evidence_refs may use
control_step_refs.v1: each segment's prefix plus each integer in steps reconstructs
an exact evidence ID in order (literal segments retain an ID verbatim). This only
compresses repeated ID prefixes; condition pointers, diagnosis and trends remain
unchanged. In every response/check, emit the original complete evidence ID string;
never emit this encoding object or a shortened prefix as an evidence reference.
A false predicate is not by itself the cause of failure.
Distinguish physical infeasibility, mistaken measurement/constraint interpretation,
and a policy that has not learned an action despite an adequate constraint.

Generate meaningfully different, targeted hypotheses (up to the supplied budget),
including structural/temporal changes when supported; do not default to threshold
changes. If fewer than two candidates are supported, explicitly explain the unused
alternative budget in summary instead of inventing a second unsupported repair. Generic program tree edits are the edit space, NOT a human failure-to-fix
lookup table. Multiple dependent templates will be combined in a later joint trial.
Every candidate must link actual case IDs, diagnosed condition pointers, exact edit
paths and executable evidence checks. All presented task windows remain available;
if a check cites another window than its initial case, explicitly link those IDs
in target_conditions.additional_evidence_refs. A root/unknown diagnosis remains a hypothesis,
never claim it is precisely localized. Existing valid physical behavior must remain
recognized. Native success is an independent outcome, not proof of a prescribed grasp.
If a diagnosed constraint_mismatch shows the old completion was a false positive,
use guard_exemptions with exact case-window counterevidence and a reason. Every
lost completion outside those explicit counterexamples remains protected. An
exemption records a falsifiable hypothesis, not ground truth.

The no-change baseline is always available. You may return no candidates with an
explicit reason if essential evidence is missing; describe what is needed rather
than inventing contacts, observations, physical experiments or learning outcomes.
Recorded actions describe what happened. Changing action numbers in a JSON replay
is NOT a physical intervention. Only physical_probe_results marked executed may
be used as intervention evidence; distinguish paired_local_probe from inconclusive
restoration and report missing observations. No online training A/B trial ran here.

Provide phase and independent-native expected outcomes for the next training block,
with a direction and a falsifiable explanation, not a promised success percentage.
Use the frozen program protocol and supplied JSON schema. Do not use tools.
""" + protocol.PROMPT + "\n" + EVIDENCE_ENCODING_NOTE

SELECT_PROMPT = """Select a joint provisional trial from replay-validated constraint candidates.
Only listed candidate IDs and the no-change baseline are valid choices. Choose at
most one candidate for each shared template. Evaluate evidence coverage, structural
hypothesis, alternative explanations, trend across checkpoints, replay checks and
regressions. Increasing a candidate's own score is not evidence of better learning.
The independent native evaluator was not changed and historical native outcomes
cannot change under replay. Explain tradeoffs and unresolved evidence. Do not
invent physical probes or online A/B experiments. You may retain the baseline.
Return only the supplied schema, without tools.
"""


ADVISORY_CANDIDATE_PROMPT = """Propose structured revisions for the observed task bottlenecks.
Use the supplied continuous physical windows, synchronized frames, checkpoint
trends and prior issue memory. Identify the blocked subtask, describe what really
happened, distinguish competing explanations, then change its shared constraint
program. Structural, temporal and satisfaction-function edits are available;
do not default to numeric threshold tuning. Combine compatible changes to the
same template (for example alignment and closure) in one coherent candidate when
they address the same causal hypothesis. Alternative candidates should express
different hypotheses, not split a needed repair merely to meet the budget.

Cross-task evidence_refs may use control_step_refs.v1: append each integer in a
segment's steps to its prefix to reconstruct the original ID; literal segments
retain the ID verbatim. Emit complete original ID strings in your response.

This experiment uses advisory_v1 admission. Case-window link checks, optional
agent-authored offline checks and preservation of old completion labels are
AUDITS, not rejection criteria. You need not prove a learning improvement on old
trajectories to propose a trial. A previous constraint may itself be wrong.
Keep structured case IDs, condition pointers, explanations, exact edit operations
and expected phase/native outcomes with a falsification condition. A pointer can
be revised or broadened with an explanation; do not claim uncertain localization
is proven. Cite real supplied evidence and report unavailable measurements.
Checks may be empty when no meaningful retrospective assertion applies.

Use generic tree edits, not a human failure-to-fix lookup. If fewer than two
alternatives are justified, explain why in summary. No change is available when
no supported executable repair can be proposed; failure of a check or lack of
proof of future improvement alone is not a reason to withhold a trial.
Physical interventions must come from executed physical_probe_results. Never
invent experiments or claim changed JSON actions were executed. Native remains
the independent outcome; scores under different reward versions are not directly
comparable. No online learning trial has yet run for these proposals.
""" + protocol.revision_prompt(require_checks=False) + "\n" + EVIDENCE_ENCODING_NOTE

ADVISORY_SELECT_PROMPT = """Choose a structured revision for the next interaction trial.
All listed candidates executed on the archived trajectories. You receive their
full proposals and before/after programs. Offline checks and preservation reports
are advisory: failures, missing diagnostic fields and evidence-link warnings do
not disqualify a candidate. Compare the diagnosed bottleneck, causal explanation,
actual program change and expected behavioral transition across related tasks.
Do not prefer a smaller numeric edit simply because it passes its own assertions.
There is no requirement for retrospective proof of learning improvement.
Select at most one coherent candidate per shared template, avoiding conflicting
edits to the same parent. Explain why selected edits address the observed blockage
and what the next training/evaluation window must establish. Keep baseline only
with a specific diagnosis-based explanation, not a generic lack-of-proof argument.
Native is fixed and no online A/B comparison has run. Use listed IDs, the supplied
schema and no tools. Distinguish a proposed trial from demonstrated improvement.
"""


DIRECT_SUBMIT_PROMPT = """Submit one joint structured constraint revision using the
already completed diagnoses from this feedback checkpoint. This is direct_submit_v1.
The user requests NO intermediate candidate evaluation, replay verification,
preservation audit or second selection agent. Produce the actual revision now,
not competing candidates or a plan to revise later. Address all diagnosed cases
with a revise/keep decision and concrete reason. An upstream-blocked later stage
may remain unchanged with an explanation. A lack of retrospective proof of
learning improvement is not by itself a reason to avoid a diagnosed repair.

Review all six tasks together. Merge compatible alignment, closing, holding or
stage-transition changes into ONE program per shared template. Choose the
content yourself based on the archived observations, competing causal hypotheses
and learning trends. You can rewrite program logic, temporal relationships and
continuous satisfaction, not just thresholds. Do not invent a new failure-to-fix
catalog or treat the old completion labels as ground truth. Identify uncertainty
and say what physical behavior the next training block should change.

The complete archived diagnoses, trends, available executed probe results,
initial observation schema and parent programs are supplied. physical_evidence
here is explicitly a reference catalog into the ORIGINAL observations; it does
not repeat their state vectors. Those original observations, videos and their
interpretations were already inspected during diagnosis. Do not claim to have
newly watched videos, run probes or tested programs in this submission. No new
simulator execution or offline replay occurs. All referenced evidence IDs must
come from the catalog. Use the language's declared inputs and role placeholders.

For every case provide: observed blockage, causal hypothesis, exact edit paths
(empty for keep), reason, expected phase/native outcomes and falsification.
Use generic add/remove/replace/connect operations in response.edits, one edit per
template. Checks MUST be [] because no intermediate checks are requested. Keep
native success, PPO, global reward aggregation and the interpreter unchanged.
The result is a submitted constraint version, not a demonstrated learning gain.
Return the supplied JSON schema without tools.
""" + protocol.revision_prompt(require_checks=False) + "\n" + EVIDENCE_ENCODING_NOTE


def direct_submission_schema(case_ids):
    string = {"type": "string"}
    response = protocol.response_schema(require_checks=False)
    response["properties"]["edits"]["items"]["properties"]["checks"]["maxItems"] = 0
    case = _object({"case_id": {"type": "string", "enum": sorted(case_ids)},
        "decision": {"type": "string", "enum": ["revise", "keep"]},
        "observation": string, "hypothesis": string,
        "edit_paths": {"type": "array", "items": string}, "reason": string,
        "phase_expectation": string, "native_expectation": string, "falsification": string})
    return _object({"summary": string, "case_revisions": {"type": "array", "items": case},
                    "response": response})


def run_direct_submission(cfg, destination, descriptors, reward, packet, evidence, visual=()):
    """Reuse completed diagnoses and submit one joint edit without replay/selection.

    Only JSON/tree assembly and parent identity are checked. Runtime execution
    and learning effects are deliberately untested in this mode.
    """
    from .multilevel_feedback import options as multilevel_options, run_proposal
    if multilevel_options(cfg) and cfg.get('_agent_diagnosis', {}).get('allow_activation'):
        return run_proposal(cfg, destination, descriptors, reward, packet, evidence)
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    cases = {c["case_id"]: {**copy.deepcopy(c), "task_id": review["task_id"]}
             for review in packet["temporal_reviews"] for c in review["diagnosis"]["cases"]}
    update = max(point["update"] for point in packet["learning_history"])
    _write(destination / "cases.json", cases)
    _write(destination / "parent_descriptors.json", descriptors)
    # Reuse the completed diagnoses in full. Avoid re-sending multi-megabyte raw
    # state windows: this mode neither diagnoses again nor evaluates candidates.
    direct_packet = {k: copy.deepcopy(packet[k]) for k in (
        "protocol", "language", "state_schema_example", "state_notes", "independent_success",
        "learning_history", "case_memory", "temporal_reviews", "evidence_window",
        "physical_probe_results", "prior_trial_review") if k in packet}
    direct_packet.update(validation_mode="direct_submit_v1", descriptors=packet.get("descriptors", descriptors),
        programs=protocol.programs(descriptors), source_method_hash=packet.get("method_hash"),
        physical_evidence=[{k: row[k] for k in ("evidence_ref", "task_id", "update", "control_step") if k in row}
                           for row in evidence.values()],
        evidence_scope="Reference catalog only; completed diagnoses above retain their physical observations. Full original trajectories and video are archived at the source.",
        original_evidence_archive=packet.get("diagnosis_source", str(destination / "packet.json")))
    schema = direct_submission_schema(cases)
    escalation = cfg.get('_feedback_escalation')
    if cfg.get('agent_runtime', {}).get('escalation', {}).get('enabled') and escalation is None:
        raise ValueError('Escalation-enabled proposal requires the frozen diagnosis policy context')
    if escalation and escalation.get('active'):
        from .feedback_escalation import escalation_schema
        schema['properties']['escalation_plan'] = escalation_schema(escalation, cases, evidence)
        schema['required'].append('escalation_plan')
        direct_packet['feedback_escalation'] = copy.deepcopy(escalation)
    revision_scope = cfg.get("feedback", {}).get("revision_scope")
    fixed_scope = revision_scope in ("fixed_events_v1", "fixed_event_definitions_v2")
    prompt = DIRECT_SUBMIT_PROMPT
    if cfg.get("agent_runtime"):
        fixed_scope = False
        prompt = ("Propose at most one coherent shaping-only reward revision for the supplied diagnosed cases. "
            "Use the current-course learner signal and supplied frozen rules. Keep hard event outputs, "
            "event diagnostics, temporal registers, dependencies, static geometry/thresholds and native goals unchanged. "
            "You may change score/current-course credit expressions and helper definitions outside every hard dependency cone. "
            "A stage with no program can start from the identity program, preserving its base complete output. "
            "Report unsupported event-definition repairs without approximating them. Keep is valid. "
            "State physical predictions, competing explanations and falsification in each case record. "
            "Checks must be [] in this proposal transport; independent tools execute admission checks afterwards. "
            "Return the supplied JSON schema without tools. Answer in English.")
        if escalation and escalation.get('active'):
            from .feedback_escalation import PROMPT as ESCALATION_PROMPT
            prompt += '\n' + ESCALATION_PROMPT
    if fixed_scope:
        if revision_scope == "fixed_event_definitions_v2":
            from . import event_definition_revision as scoped
            direct_packet["event_contracts"] = scoped.event_contracts(descriptors)
            direct_packet["current_evaluator_source"] = scoped.evaluator_source()
        else:
            from . import fixed_event_revision as scoped
        schema = scoped.extend_schema(schema)
        direct_packet["editable_geometry_paths"] = scoped.editable_geometry_paths(descriptors)
        prompt = scoped.PROMPT

    def assemble(value):
        # These checks make an unambiguous artifact, not an efficacy gate.
        jsonschema.validate(value, schema)
        ids = [c["case_id"] for c in value["case_revisions"]]
        if len(ids) != len(set(ids)) or set(ids) != set(cases):
            raise ValueError("Direct submission needs exactly one revision decision per diagnosed case")
        revised, deltas = (scoped.apply_response(value, descriptors, evidence) if fixed_scope else
                          protocol.apply_response(value["response"], descriptors, evidence, require_checks=False))
        edits = {e["template_id"]: e for e in value["response"]["edits"]}
        changed_templates = {d["template_id"] for d in deltas}
        for case in value["case_revisions"]:
            if any(not case[k].strip() for k in ("observation", "hypothesis", "reason",
                                                "phase_expectation", "native_expectation", "falsification")):
                raise ValueError("Direct revision records need observation, explanation and future outcomes")
            template = cases[case["case_id"]]["template_id"]
            if case["decision"] == "revise" and (template not in changed_templates or not case["edit_paths"]):
                raise ValueError("A revised case must identify its actual template edit")
        if cfg.get("agent_runtime"):
            declared = {cases[c["case_id"]]["template_id"] for c in value["case_revisions"] if c["decision"] == "revise"}
            if declared != changed_templates:
                raise ValueError("Every edited template requires an explicit revised-case decision")
            for case in value["case_revisions"]:
                if case["decision"] != "revise":
                    continue
                operations = edits[cases[case["case_id"]]["template_id"]]["operations"]
                if not set(case["edit_paths"]) <= {operation["path"] for operation in operations}:
                    raise ValueError("Declared edit_paths must name submitted tree operations")
        if escalation and escalation.get('active'):
            from .feedback_escalation import validate_escalation
            validate_escalation(value, escalation, cases, evidence, descriptors, revised, deltas)
        return revised, deltas

    submitted = call_agent({**cfg, "_agent_stage": "reward-revise"}, destination / "direct_submission", prompt,
                           direct_packet, schema, [], assemble)
    revised, deltas = assemble(submitted)
    response = submitted["response"]
    _write(destination / "response.json", response)
    _write(destination / "delta.json", deltas)
    _write(destination / "proposed_descriptors.json", revised)
    _write(destination / "candidate_descriptors.json", revised)
    parent_hash, new_hash = digest(descriptors), digest(revised)
    status = "accepted_for_trial" if deltas else "no_change"
    trial_id = f"update_{update:06d}_direct_{digest({'parent': parent_hash, 'candidate': new_hash})[:16]}" if deltas else None
    trace = {"validation_mode": "direct_submit_v1", "update": update, "trial_id": trial_id,
        "status": "submitted" if deltas else "no_change", "summary": submitted["summary"],
        "parent_descriptor_hash": parent_hash, "descriptor_hash": new_hash,
        "observed_cases": cases, "case_revisions": submitted["case_revisions"],
        "response": response, "program_changes": deltas,
        "offline_validation_performed": False, "execution_checked": False,
        "selection_performed": False, "online_learning_validated": False}
    if fixed_scope:
        trace.update(revision_scope=revision_scope, geometry_edits=submitted["geometry_edits"])
        if revision_scope == "fixed_event_definitions_v2":
            trace["event_contracts"] = direct_packet["event_contracts"]
    _write(destination / "revision_trace.json", trace)
    report = {"update": update, "status": status, "protocol": protocol.PROTOCOL,
        "diagnosis_mode": "structured_v1", "validation_mode": "direct_submit_v1",
        "method_hash": packet.get("submission_method_hash", packet.get("method_hash")),
        "source_method_hash": packet.get("method_hash"), "diagnosis_source": packet.get("diagnosis_source"),
        "trial_id": trial_id, "trial_status": "direct_submitted_for_trial" if deltas else "no_change",
        "case_ids": sorted(cases), "cases": str(destination / "cases.json"),
        "expected_outcomes": [{k: c[k] for k in ("case_id", "phase_expectation", "native_expectation", "falsification")}
                              for c in submitted["case_revisions"]],
        "revision_trace": str(destination / "revision_trace.json"),
        "descriptors": str(destination / "candidate_descriptors.json"),
        "parent_descriptor_hash": parent_hash, "descriptor_hash": new_hash,
        "reward_hash": digest(reward), "reward_code_changed": False, "native_success_changed": False,
        "offline_validation_performed": False, "execution_checked": False, "selection_performed": False,
        "online_learning_validated": False, "evidence_window": packet.get("evidence_window"),
        "attribution": "One joint revision submitted directly from completed diagnoses. No candidate replay, preservation check, selector or online learning validation ran."}
    if escalation and escalation.get('active'):
        from .feedback_escalation import validate_escalation
        plan = submitted['escalation_plan']
        validation = validate_escalation(submitted, escalation, cases, evidence, descriptors, revised, deltas)
        state = {'propose_bounded_trial': 'structural_trial_proposed',
                 'request_specific_evidence': 'pending_evidence',
                 'request_profile_revision': 'blocked_profile_validation'}[plan['action']]
        additions = {'escalation_plan': plan, 'escalation_level': escalation['level'],
            'escalation_status': state, 'feedback_escalation': escalation,
            'escalation_validation': validation}
        report.update(additions); trace.update(additions)
        if not deltas:
            report['status'] = 'evidence_requested' if plan['action'] == 'request_specific_evidence' else 'profile_revision_requested'
        _write(destination / 'escalation_plan.json', {**additions, 'executed': False})
        _write(destination / 'revision_trace.json', trace)
    _write(destination / "search_report.json", report)
    return report


def validation_mode(cfg):
    mode = cfg.get("feedback", {}).get("search", {}).get("validation_mode", "replay_gated_v1")
    if mode not in VALIDATION_MODES:
        raise ValueError("Unknown feedback search validation mode")
    return mode


def _write(filename, value):
    from .feedback import write_feedback_json
    write_feedback_json(Path(filename), value)


def _archive(filename, value):
    filename = Path(filename)
    filename.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()
    # mtime=0 makes identical replay archives byte-identical across interrupted calls.
    filename.write_bytes(gzip.compress(encoded, mtime=0))
    return {"path": str(filename), "content_hash": digest(value), "records": len(value)}


def _object(properties):
    return {"type": "object", "properties": properties, "required": list(properties),
            "additionalProperties": False}


def candidate_schema(case_ids, evidence_refs, count, *, validation_mode="replay_gated_v1"):
    string = {"type": "string"}
    refs = {"type": "string", "enum": sorted(evidence_refs)}
    response = protocol.response_schema(require_checks=validation_mode != "advisory_v1")
    response["properties"]["decision"] = {"type": "string", "enum": ["revise"]}
    response["properties"]["edits"]["minItems"] = 1
    response["properties"]["edits"]["maxItems"] = 1
    edit = response["properties"]["edits"]["items"]["properties"]
    edit["evidence_refs"]["items"] = refs
    edit["checks"]["items"]["properties"]["evidence_ref"] = refs
    target = _object({"case_id": {"type": "string", "enum": sorted(case_ids)},
        "source": {"type": "string", "enum": ["base", "program"]},
        "condition_pointer": string,
        "edit_paths": {"type": "array", "items": string, "minItems": 1},
        "additional_evidence_refs": {"type": "array", "items": refs},
        "rationale": string})
    outcome = _object({"case_id": {"type": "string", "enum": sorted(case_ids)},
        "phase_expectation": string, "native_expectation": string,
        "direction": {"type": "string", "enum": ["increase", "preserve"]},
        "falsification": string})
    exception = _object({"case_id": {"type": "string", "enum": sorted(case_ids)},
        "evidence_refs": {"type": "array", "items": refs, "minItems": 1}, "reason": string})
    candidate = _object({"label": string,
        "case_ids": {"type": "array", "items": {"type": "string", "enum": sorted(case_ids)}, "minItems": 1},
        "target_conditions": {"type": "array", "items": target, "minItems": 1},
        "expected_outcomes": {"type": "array", "items": outcome, "minItems": 1},
        "guard_exemptions": {"type": "array", "items": exception}, "response": response})
    return _object({"summary": string,
        "candidates": {"type": "array", "items": candidate, "maxItems": count},
        "unavailable_evidence": {"type": "array", "items": string}})


def collect_cases(packet, descriptors, evidence):
    """Validate case provenance before any generated operation is considered."""
    catalog = protocol.programs(descriptors)
    result = {}
    for review in packet.get("temporal_reviews", []):
        task = review["task_id"]
        if task not in descriptors:
            raise ValueError("Diagnosis task is not in the current descriptors")
        stages = {s["id"]: s for s in descriptors[task]["stages"]}
        for supplied in review["diagnosis"]["cases"]:
            case = {**copy.deepcopy(supplied), "task_id": task}
            cid, sid, template = case["case_id"], case["stage_id"], case["template_id"]
            if cid in result or sid not in stages or template not in catalog:
                raise ValueError("Duplicate case or unknown stage/template")
            if template_id(stages[sid]) != template:
                raise ValueError("Diagnosed condition does not belong to the declared template")
            refs = case["evidence_refs"]
            if not refs or not set(refs) <= set(evidence):
                raise ValueError("Case evidence was not supplied")
            if any(evidence[r]["task_id"] != task for r in refs):
                raise ValueError("Case cites another task's physical evidence")
            window_refs = set()
            for window in case["evidence_windows"]:
                selected = [evidence[r] for r in window["evidence_refs"]]
                expected = list(range(window["start_step"], window["end_step"] + 1))
                if ([r["control_step"] for r in selected] != expected
                        or any(r["update"] != window["update"] for r in selected)):
                    raise ValueError("Case window is not an exact continuous observation")
                window_refs.update(window["evidence_refs"])
            if set(refs) != window_refs:
                raise ValueError("Case references must retain complete continuous windows")
            condition = case["blocked_condition"]
            if condition["source"] not in {"program", "base"} or not isinstance(condition["pointer"], str):
                raise ValueError("Unknown diagnosed condition namespace")
            case["localization"] = "exact_pointer_hypothesis" if condition["pointer"] else "hypothesis_only"
            result[cid] = case
    if not result:
        raise ValueError("Structured search requires evidence-linked temporal cases")
    return result



def case_evidence_refs(case, evidence):
    """Supplement a case only with a real branch that starts inside its window."""
    refs = set(case["evidence_refs"])
    for ref, row in evidence.items():
        probe = row.get("probe")
        if not probe or probe.get("source_task_id") != case["task_id"]:
            continue
        if any(w["update"] == probe.get("source_update")
               and w["start_step"] <= probe.get("source_start_step", -1) <= w["end_step"]
               for w in case["evidence_windows"]):
            refs.add(ref)
    return refs


def _validate_candidate_links(candidate, template, cases, evidence):
    """Check the observation→condition→actual tree edit identity, not causal truth."""
    ids = candidate["case_ids"]
    if len(ids) != len(set(ids)) or not ids or not set(ids) <= set(cases):
        raise ValueError("Candidate case IDs are missing, duplicated or unknown")
    if any(cases[c]["template_id"] != template for c in ids):
        raise ValueError("Candidate changes an unrelated template")
    response = candidate["response"]
    if response["decision"] != "revise" or len(response["edits"]) != 1:
        raise ValueError("Each local candidate revises exactly its diagnosed template")
    edit = response["edits"][0]
    if edit["template_id"] != template:
        raise ValueError("Candidate edit scope differs from diagnosed template")
    allowed_refs = set().union(*(case_evidence_refs(cases[c], evidence) for c in ids))
    paths = {op["path"] for op in edit["operations"]}
    linked, declared_paths = set(), set()
    for target in candidate["target_conditions"]:
        cid = target["case_id"]
        if cid not in ids:
            raise ValueError("Edit target does not reference its case")
        condition = cases[cid]["blocked_condition"]
        if (target["source"] != condition["source"]
                or target["condition_pointer"] != condition["pointer"]):
            raise ValueError("Candidate substituted a different diagnosed condition")
        if not target["rationale"].strip() or not target["edit_paths"] or not set(target["edit_paths"]) <= paths:
            raise ValueError("Explained edit paths do not match actual tree operations")
        supplemental = target.get("additional_evidence_refs", [])
        if (not set(supplemental) <= set(evidence)
                or any(evidence[r]["task_id"] != cases[cid]["task_id"] for r in supplemental)):
            raise ValueError("Additional evidence must be explicitly tied to the same diagnosed task")
        allowed_refs.update(supplemental)
        linked.add(cid); declared_paths.update(target["edit_paths"])
    if not set(edit["evidence_refs"]) <= allowed_refs:
        raise ValueError("Edit evidence is not linked to its case windows or explicit additional evidence")
    if linked != set(ids) or declared_paths != paths:
        raise ValueError("Every cited case and actual edit path needs an explicit diagnosis link")
    if any(e["case_id"] not in ids for e in candidate.get("guard_exemptions", [])):
        raise ValueError("Preservation exemption must refer to a candidate's diagnosed case")
    if {o["case_id"] for o in candidate["expected_outcomes"]} != set(ids):
        raise ValueError("Each case needs phase/native trial outcomes and falsification")
    for outcome in candidate["expected_outcomes"]:
        if any(not outcome[k].strip() for k in ("phase_expectation", "native_expectation", "falsification")):
            raise ValueError("Expected trial outcome cannot be empty")


def validate_candidate(candidate, template, cases, descriptors, evidence, *, validation_mode="replay_gated_v1"):
    if validation_mode not in VALIDATION_MODES:
        raise ValueError("Unknown feedback search validation mode")
    if validation_mode == "replay_gated_v1":
        _validate_candidate_links(candidate, template, cases, evidence)
    else:
        # Structured provenance remains mandatory. Whether a condition is the
        # right causal target or old completion should be preserved is advisory.
        schema = candidate_schema(cases, evidence, 1, validation_mode=validation_mode)
        jsonschema.validate(candidate, schema["properties"]["candidates"]["items"])
        ids = candidate["case_ids"]
        if len(ids) != len(set(ids)) or any(cases[c]["template_id"] != template for c in ids):
            raise ValueError("Candidate must identify cases of its edited template")
        if candidate["response"]["edits"][0]["template_id"] != template:
            raise ValueError("Candidate edit scope differs from diagnosed template")
        if {o["case_id"] for o in candidate["expected_outcomes"]} != set(ids):
            raise ValueError("Each case needs phase/native trial outcomes and falsification")
        for outcome in candidate["expected_outcomes"]:
            if any(not outcome[k].strip() for k in ("phase_expectation", "native_expectation", "falsification")):
                raise ValueError("Expected trial outcome cannot be empty")
        edit = candidate["response"]["edits"][0]
        if any(not edit[k].strip() for k in ("hypothesis", "alternatives", "expected_online_effect")):
            raise ValueError("Structured revisions need a hypothesis, alternatives and expected behavior")
    return protocol.apply_response(candidate["response"], descriptors, evidence,
                                   require_checks=validation_mode != "advisory_v1")


def _advisory_audit(check, *args, **kwargs):
    """A failed or unreadable semantic assertion cannot veto an executable edit."""
    try:
        result = check(*args, **kwargs)
        return {**(result or {"passed": True}), "advisory": True, "status": "evaluated"}
    except AUDIT_ERRORS as exc:
        return {"passed": None, "advisory": True, "status": "error",
                "error": {"type": type(exc).__name__, "message": str(exc)}}


def _replay_audits(mode, response, before, after, descriptors, trajectories, cases, exemptions):
    if mode == "advisory_v1":
        checks = (_advisory_audit(protocol.validate_revision, response, before, after, descriptors)
                  if any(e["checks"] for e in response["edits"]) else
                  {"passed": None, "status": "not_requested", "advisory": True, "checks": []})
        guard = _advisory_audit(preservation_guard, before, after, trajectories,
                                cases=cases, exemptions=exemptions)
    else:
        checks = protocol.validate_revision(response, before, after, descriptors)
        guard = preservation_guard(before, after, trajectories, cases=cases, exemptions=exemptions)
    return checks, guard


def _selection_candidate(entry):
    """Transport full edits but summarize repeated derived regression audit rows.

    Full per-state audits remain in validation.json. No physical evidence window
    or program expression is truncated by this selector-only representation.
    """
    item = copy.deepcopy(entry["item"])
    guard = item["native_success_preservation"]
    for field in ("regressions", "explained_false_positive_hypotheses"):
        if field not in guard:
            continue
        rows = guard.pop(field)
        counts = defaultdict(int)
        for row in rows:
            counts[(row.get("task_id"), row.get("stage_id"), row.get("case_id"), row.get("reason"))] += 1
        guard[field + "_count"] = len(rows)
        guard[field + "_by_task_stage"] = [
            {"task_id": task, "stage_id": stage, "case_id": case, "reason": reason, "states": count}
            for (task, stage, case, reason), count in counts.items()]
    guard["full_audit_archive"] = item["validation"]
    guard["transport_note"] = "Repeated per-state audit losses are summarized by task/stage/reason; all details remain archived."
    return {**item, "proposal_inline": entry["proposal"], "program_changes": entry["program_changes"]}


def preservation_guard(before, after, trajectories, *, cases=None, exemptions=()):
    """Require evidence-linked explanations for lost completion; native ≠ grasp.

Exemptions acknowledge an agent hypothesis about an old false positive. They do
not make the revised completion ground truth or count as an online improvement.
    """
    regressions, explained, checked = [], [], 0
    cases = cases or {}
    exempted = {}
    for exemption in exemptions:
        cid = exemption["case_id"]
        if cid not in cases or cases[cid]["classification"] != "constraint_mismatch":
            raise ValueError("Preservation exemption requires a diagnosed constraint mismatch case")
        case = cases[cid]
        refs = exemption["evidence_refs"]
        if (not refs or not exemption["reason"].strip()
                or not set(refs) <= set(case["evidence_refs"])):
            raise ValueError("Exemption needs counterevidence in its complete case window")
        for ref in refs:
            sid = case["stage_id"]
            if (before[ref]["task_id"] != case["task_id"]
                    or not before[ref]["stages"][sid]["complete"]
                    or after[ref]["stages"][sid]["complete"]):
                raise ValueError("Exemption must identify an actual lost-completion counterexample")
            exempted[(ref, sid)] = {"case_id": cid, "reason": exemption["reason"],
                                   "interpretation": "agent false-positive hypothesis, not independent ground truth"}
    for filename, rows in trajectories.items():
        if not any(r.get("native_success", False) for r in rows):
            continue
        for row in rows[1:]:
            ref = row["evidence_ref"]
            for sid, old in before[ref]["stages"].items():
                if old["complete"]:
                    checked += 1
                    if not after[ref]["stages"][sid]["complete"]:
                        loss = {"trajectory": str(filename), "evidence_ref": ref,
                            "task_id": row["task_id"], "stage_id": sid,
                            "reason": "previously complete stage lost on a native-success trajectory"}
                        if (ref, sid) in exempted:
                            explained.append({**loss, **exempted[(ref, sid)]})
                        else:
                            regressions.append(loss)
    return {"passed": not regressions, "checked_stage_states": checked,
            "regressions": regressions, "explained_false_positive_hypotheses": explained,
            "scope": "reject unexplained loss of previously true stage completion on native-success episodes",
            "limitation": "Native success does not establish grasp. Explicit case-linked counterexamples may challenge old completion; neither evaluator becomes ground truth."}


def _change_summary(before, after):
    totals = defaultdict(lambda: {"states": 0, "completion_gains": 0, "completion_losses": 0,
                                 "old_score_sum": 0., "new_score_sum": 0.})
    for ref, original in before.items():
        for sid, old in original["stages"].items():
            new = after[ref]["stages"][sid]
            v = totals[(original["task_id"], sid)]
            v["states"] += 1; v["old_score_sum"] += old["score"]; v["new_score_sum"] += new["score"]
            v["completion_gains"] += int(not old["complete"] and new["complete"])
            v["completion_losses"] += int(old["complete"] and not new["complete"])
    return [{"task_id": task, "stage_id": sid, **v,
             "old_mean_score": v["old_score_sum"] / v["states"],
             "new_mean_score": v["new_score_sum"] / v["states"]}
            for (task, sid), v in sorted(totals.items())]




def compact_history(value, template, tasks):
    """Scope historical summaries without re-sending every old window reference.

Current physical windows are never passed through this function. Prior concrete
programs are retained so the agent can propose an exact generic root replacement
back to the old program, while all omitted references remain in source archives.
    """
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            if key in {"evidence_refs", "evidence_windows"}:
                result[key + "_count"] = len(item)
                result["historical_evidence_storage"] = "Full references remain in the source report/cases/packet artifacts; these are historical summaries."
            elif key == "prior_parent_programs":
                result[key] = {k: copy.deepcopy(v) for k, v in item.items() if k == template}
            else:
                result[key] = compact_history(item, template, tasks)
        return result
    if isinstance(value, list):
        result = []
        for item in value:
            if isinstance(item, dict):
                if "template_id" in item and item["template_id"] != template:
                    continue
                if "task_id" in item and item["task_id"] not in tasks:
                    continue
                if "case_ids" in item and item["case_ids"] and all(isinstance(c, str) for c in item["case_ids"]):
                    scoped = item["case_ids"]
                    if template not in scoped and not any(any(c.startswith(t + "/") for t in tasks) for c in scoped):
                        continue
                if item.get("case_id") and "/" not in item["case_id"] and item["case_id"] != template:
                    continue
            result.append(compact_history(item, template, tasks))
        return result
    return value



def compact_review_references(value):
    """Losslessly share repeated evidence-ID prefixes in cross-task diagnoses.

Current case windows and physical states remain separately complete. Encoding
these repeated references keeps every exact ID addressable without re-sending
its checkpoint/trajectory path hundreds of times.
    """
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            if key == "evidence_refs" and isinstance(item, list) and all(isinstance(r, str) for r in item):
                segments = []
                for ref in item:
                    prefix, separator, step = ref.rpartition(":")
                    if separator and step.isdecimal() and str(int(step)) == step:
                        prefix += ":"
                        if segments and segments[-1].get("prefix") == prefix:
                            segments[-1]["steps"].append(int(step))
                        else:
                            segments.append({"prefix": prefix, "steps": [int(step)]})
                    else:
                        segments.append({"literal": ref})
                result[key] = {"encoding": "control_step_refs.v1", "segments": segments}
            else:
                result[key] = compact_review_references(item)
        return result
    if isinstance(value, list):
        return [compact_review_references(item) for item in value]
    return value


def expand_review_references(value):
    """Audit helper that recovers the unchanged original diagnoses exactly."""
    if isinstance(value, dict):
        if value.get("encoding") == "control_step_refs.v1":
            return [ref for segment in value["segments"]
                    for ref in ([segment["literal"]] if "literal" in segment else
                                [segment["prefix"] + str(step) for step in segment["steps"]])]
        return {key: expand_review_references(item) for key, item in value.items()}
    if isinstance(value, list):
        return [expand_review_references(item) for item in value]
    return value


def _case_groups(packet, cases, descriptors, evidence, visual, count, *, candidate_prompt=CANDIDATE_PROMPT):
    """Split oversized shared-template packets by task, never trim a time window."""
    grouped = defaultdict(list)
    for case in cases.values():
        # Nonblocked cases still diagnose scoring contradictions; include those.
        if case["blocked"] or case["classification"] == "constraint_mismatch":
            grouped[case["template_id"]].append(case)
    catalog = protocol.programs(descriptors)
    for template, active in sorted(grouped.items()):
        task_ids = {loc["task_id"] for loc in catalog[template]["locations"]}
        common = {k: packet[k] for k in ("protocol", "language", "state_schema_example", "state_notes",
                  "independent_success", "evidence_window", "case_memory", "prior_trial_review") if k in packet}
        for field in ("case_memory", "prior_trial_review"):
            if field in common:
                common[field] = compact_history(common[field], template, task_ids)
        common.update(template_id=template, program=catalog[template], candidate_budget=count,
            no_change_baseline={"descriptor_hash": digest(descriptors), "edits": []},
            descriptors={t: d for t, d in packet["descriptors"].items() if t in task_ids},
            learning_history=[{"update": h["update"], "tasks": [t for t in h["tasks"] if t["task_id"] in task_ids]}
                              for h in packet.get("learning_history", [])],
            cross_task_reviews=compact_review_references(
                [r for r in packet["temporal_reviews"] if r["task_id"] in task_ids]))
        def build(selected):
            tasks = {c["task_id"] for c in selected}
            # Retain EVERY presented physical window for each selected task,
            # even windows not cited by the diagnosis. Only unrelated stage
            # diagnostic columns can be omitted; physical states are untouched.
            refs = {ref for ref, row in evidence.items() if row["task_id"] in tasks}
            stage_sets = {}
            for task in tasks:
                stages = {stage["id"]: stage for stage in descriptors[task]["stages"]}
                wanted = {loc["stage_id"] for loc in catalog[template]["locations"] if loc["task_id"] == task}
                pending = list(wanted)
                while pending:
                    stage = stages[pending.pop()]
                    effective = stage["constraint"].get("program", {}).get("dependencies", stage.get("depends_on", []))
                    for dependency in effective:
                        if dependency not in wanted:
                            wanted.add(dependency); pending.append(dependency)
                stage_sets[task] = wanted
            values = []
            for ref in sorted(refs):
                row = copy.deepcopy(evidence[ref])
                wanted = stage_sets[row["task_id"]]
                for field in ("measurements", "base_diagnostics", "program_diagnostics"):
                    if isinstance(row.get(field), dict):
                        row[field] = {sid: val for sid, val in row[field].items() if sid in wanted}
                values.append(row)
            images = [v for v in visual if v["task_id"] in tasks]
            probes = [p for p in packet.get("physical_probe_results", [])
                      if p.get("request", {}).get("task_id") in tasks]
            return {**common, "cases": selected,
                    "physical_evidence": pack_evidence(values),
                    "evidence_scope": {"all_task_windows_preserved": True,
                        "diagnostic_stages": {task: sorted(stages) for task, stages in stage_sets.items()},
                        "physical_states_subsampled": False},
                    "physical_probe_results": probes,
                    "visual_observations": images}, images
        full, images = build(active)
        if len(json.dumps(full, ensure_ascii=False, separators=(",", ":")).encode()) <= 850000:
            yield template, active, full, images
            continue
        for task in sorted({c["task_id"] for c in active}):
            selected = [c for c in active if c["task_id"] == task]
            subpacket, images = build(selected)
            # 850 kB is a grouping target, not the provider's hard input limit.
            # A task with verified probe branches can exceed that target while
            # its complete prompt still fits. Preserve all evidence and reserve
            # 16 KiB for validation feedback on retries.
            subpacket["grouping_note"] = "Shared-template evidence exceeded packet budget; task-local full windows, cross-task diagnoses/trends and global replay are retained."
            request_size = len(candidate_prompt + "\nINPUT:\n" + encode_candidate_packet(subpacket))
            if request_size > 1048576 - 16384:
                raise ValueError("One task's complete search windows exceed packet budget; request a smaller explicit window budget, do not drop evidence")
            yield template, selected, subpacket, images


def run_search(cfg, destination, descriptors, reward, trajectories, before, packet, evidence, visual):
    """Generate alternatives and select an executable, explicitly provisional trial."""
    mode = validation_mode(cfg)
    if cfg.get("agent_runtime") and not cfg.get("_agent_diagnosis", {}).get("allow_activation", False):
        from .agent_feedback import diagnosis_only_report
        return diagnosis_only_report(cfg, destination, descriptors, packet)
    if mode == "direct_submit_v1":
        return run_direct_submission(cfg, destination, descriptors, reward, packet, evidence, visual)
    advisory = mode == "advisory_v1"
    candidate_prompt = ADVISORY_CANDIDATE_PROMPT if advisory else CANDIDATE_PROMPT
    selectable_status = "execution_ready" if advisory else "offline_validated"
    destination = Path(destination)
    root = destination / "candidates"; root.mkdir(parents=True, exist_ok=True)
    count = cfg.get("feedback", {}).get("search", {}).get("candidate_count", 3)
    if type(count) is not int or not 1 <= count <= 8:
        raise ValueError("candidate_count must be between 1 and 8")
    cases = collect_cases(packet, descriptors, evidence)
    _write(destination / "cases.json", cases)
    baseline_archive = _archive(destination / "baseline_replay.json.gz", before)
    all_candidates, validated, seen = [], {}, set()
    for group_index, (template, group_cases, group_packet, images) in enumerate(
            _case_groups(packet, cases, descriptors, evidence, visual, count, candidate_prompt=candidate_prompt)):
        group_folder = root / f"group_{group_index:03d}"
        local_cases = {c["case_id"]: c for c in group_cases}
        refs = {row["evidence_ref"] for row in unpack_evidence(group_packet["physical_evidence"])}
        schema = candidate_schema(local_cases, refs, count, validation_mode=mode)
        if advisory:
            group_packet["validation_mode"] = mode
        def check_budget_reason(value):
            if len(value["candidates"]) < 2 and not value["summary"].strip():
                raise ValueError("Fewer than two alternatives requires an explicit evidence-based summary reason")
        response = call_agent({**cfg, "_agent_stage": "reward-revise"}, group_folder / "proposal", candidate_prompt, group_packet,
                              schema, [v["image_path"] for v in images], check_budget_reason)
        _write(group_folder / "proposal.json", response)
        for index, candidate in enumerate(response["candidates"]):
            cid = f"g{group_index:03d}_c{index:02d}"
            folder = group_folder / cid; folder.mkdir(parents=True, exist_ok=True)
            _write(folder / "proposal.json", candidate)
            item = {"candidate_id": cid, "template_id": template, "case_ids": candidate["case_ids"],
                    "proposal": str(folder / "proposal.json"), "label": candidate["label"],
                    "expected_outcomes": candidate["expected_outcomes"], "status": "rejected",
                    "online_learning_validated": False}
            phase = "structure_and_provenance"
            try:
                revised, deltas = validate_candidate(candidate, template, local_cases, descriptors, evidence,
                                                     validation_mode=mode)
                linkage = (_advisory_audit(_validate_candidate_links, candidate, template, local_cases, evidence)
                           if advisory else {"passed": True})
                if advisory:
                    _write(folder / "evidence_link_audit.json", linkage)
                signature = digest(protocol.programs(revised))
                if signature in seen:
                    raise ValueError("Duplicate executable candidate; relabeling is not an alternative")
                seen.add(signature)
                _write(folder / "descriptors.json", revised)
                _write(folder / "delta.json", deltas)
                phase = "execution"
                after, episodes = protocol.replay(revised, reward, trajectories, diagnostics_mode="preserve_v1")
                replay_archive = _archive(folder / "replay.json.gz", after)
                _write(folder / "episodes.json", episodes)
                phase = "offline_audit"
                check, guard = _replay_audits(mode, candidate["response"], before, after, descriptors,
                    trajectories, local_cases, candidate.get("guard_exemptions", []))
                changes = _change_summary(before, after)
                validation = {"passed": True if advisory else check["passed"] and guard["passed"],
                    "validation_mode": mode,
                    "scope": "execution_only" if advisory else "replay_hypotheses_and_preservation",
                    "execution_passed": True, "evidence_link_audit": linkage,
                    "hypothesis_checks": check, "native_success_preservation": guard,
                    "changes": changes, "online_learning_validated": False}
                _write(folder / "validation.json", validation)
                item.update(descriptor_hash=digest(revised), descriptors=str(folder / "descriptors.json"),
                    validation=str(folder / "validation.json"), replay=replay_archive,
                    hypothesis_checks=check, native_success_preservation=guard, changes=changes)
                if advisory:
                    item.update(validation_mode=mode, evidence_link_audit=linkage, execution_passed=True)
                if validation["passed"]:
                    item["status"] = selectable_status
                    validated[cid] = {"proposal": candidate, "item": item, "program_changes": deltas}
                else:
                    item["reason"] = "hypothesis checks or preserved-success regression failed"
            except AUDIT_ERRORS as exc:
                item["reason"] = {"type": type(exc).__name__, "message": str(exc)}
                if advisory:
                    item["rejection_category"] = "execution_error" if phase == "execution" else phase
                _write(folder / "rejected.json", item["reason"])
            _write(folder / "result.json", item)
            all_candidates.append(item)
    _write(destination / "candidate_index.json", all_candidates)
    selection = {"selected_candidate_ids": [],
        "reason": "No executable candidate; retain baseline" if advisory else "No replay-validated candidate; retain baseline",
        "unresolved": []}
    if validated:
        selection_schema = _object({
            "selected_candidate_ids": {"type": "array", "items": {"type": "string", "enum": sorted(validated)}},
            "reason": {"type": "string"}, "unresolved": {"type": "array", "items": {"type": "string"}}})
        def validate_selection(value):
            ids = value["selected_candidate_ids"]
            if len(ids) != len(set(ids)) or not set(ids) <= set(validated):
                raise ValueError("Selection may only use distinct eligible candidates")
            templates = [validated[c]["item"]["template_id"] for c in ids]
            if len(templates) != len(set(templates)):
                raise ValueError("At most one alternative per shared template can be selected")
            if not value["reason"].strip():
                raise ValueError("Selection needs an evidence-based reason")
        selection_packet = {"baseline": {"candidate_id": "no_change", "select_with_empty_list": True,
                "descriptor_hash": digest(descriptors)}, "candidates": [v for v in all_candidates if v["status"] == selectable_status],
            "cases": [{k: v for k, v in case.items() if k not in {"evidence_refs", "evidence_windows"}}
                      for case in cases.values()], "case_evidence_archive": str(destination / "cases.json"),
            "learning_history": packet.get("learning_history", []),
            "prior_trial_review": packet.get("prior_trial_review"),
            "note": "All native historical outcomes are fixed; offline selection is a trial hypothesis, not learning validation."}
        if advisory:
            selection_packet["validation_mode"] = mode
            selection_packet["candidates"] = [_selection_candidate(entry) for entry in validated.values()]
        selection = call_agent({**cfg, "_agent_stage": "trial-review"}, destination / "selection", ADVISORY_SELECT_PROMPT if advisory else SELECT_PROMPT, selection_packet,
                               selection_schema, [], validate_selection)
        validate_selection(selection)
    _write(destination / "selection.json", selection)
    ids = selection["selected_candidate_ids"]
    chosen = [validated[c]["proposal"] for c in ids]
    joint_response = {"summary": selection["reason"], "decision": "revise" if ids else "keep",
        "edits": [edit for c in chosen for edit in c["response"]["edits"]],
        "unavailable_measurements": sorted({m for c in chosen for m in c["response"]["unavailable_measurements"]})}
    _write(destination / "response.json", joint_response)
    revised, deltas = descriptors, []
    validation = {"passed": True, "scope": "no_change", "validation_mode": mode,
                  "online_learning_validated": False}
    status = "no_change"
    try:
        revised, deltas = protocol.apply_response(joint_response, descriptors, evidence, require_checks=not advisory)
        if deltas:
            after, episodes = protocol.replay(revised, reward, trajectories, diagnostics_mode="preserve_v1")
            joint_archive = _archive(destination / "joint_replay.json.gz", after)
            checks, guard = _replay_audits(mode, joint_response, before, after, descriptors, trajectories, cases,
                [e for c in chosen for e in c.get("guard_exemptions", [])])
            validation = {"passed": True if advisory else checks["passed"] and guard["passed"],
                "validation_mode": mode, "execution_passed": True,
                "scope": "joint_execution_only" if advisory else "joint_global_replay",
                "hypothesis_checks": checks, "native_success_preservation": guard,
                "replay": joint_archive, "changes": _change_summary(before, after),
                "online_learning_validated": False}
            _write(destination / "joint_episodes.json", episodes)
            status = "accepted_for_trial" if validation["passed"] else "rejected"
    except AUDIT_ERRORS as exc:
        validation = {"passed": False, "validation_mode": mode,
            "scope": "joint_execution_only" if advisory else "joint_global_replay",
            "error": {"type": type(exc).__name__, "message": str(exc)},
            "online_learning_validated": False}
        status = "rejected"
    _write(destination / "validation.json", validation)
    _write(destination / "delta.json", deltas)
    # Rejected joint candidate remains archived; runtime receives the unchanged baseline.
    _write(destination / "proposed_descriptors.json", revised)
    active = revised if status == "accepted_for_trial" else descriptors
    _write(destination / "candidate_descriptors.json", active)
    update = max(h["update"] for h in packet["learning_history"])
    trial_id = f"update_{update:06d}_{digest({'parent': digest(descriptors), 'selected': ids, 'candidate': digest(active)})[:16]}" if ids else None
    report = {"update": update, "status": status, "protocol": protocol.PROTOCOL,
        "diagnosis_mode": "structured_v1", "search_version": SEARCH_VERSION,
        "validation_mode": mode,
        "method_hash": packet.get("method_hash"), "trial_id": trial_id,
        "trial_status": ("execution_selected_for_trial" if advisory else "offline_selected_for_trial") if status == "accepted_for_trial" else status,
        "case_ids": sorted({c for chosen_id in ids for c in validated[chosen_id]["proposal"]["case_ids"]}),
        "cases": str(destination / "cases.json"), "selected_candidate_ids": ids,
        "expected_outcomes": [o for c in chosen for o in c["expected_outcomes"]],
        "candidates": [{k: v for k, v in c.items() if k in {"candidate_id", "template_id", "case_ids", "status", "proposal", "descriptors", "descriptor_hash", "validation", "reason", "rejection_category"}} for c in all_candidates],
        "candidate_index": str(destination / "candidate_index.json"), "baseline_replay": baseline_archive,
        "descriptors": str(destination / "candidate_descriptors.json"),
        "parent_descriptor_hash": digest(descriptors), "descriptor_hash": digest(active),
        "reward_hash": digest(reward), "reward_code_changed": False, "native_success_changed": False,
        "online_learning_validated": False,
        "physical_probe_executed": any(p.get("executed", False) for p in packet.get("physical_probe_results", [])),
        "physical_probe_results": packet.get("physical_probe_results", []),
        "pending_physical_probes": pending_probes(packet),
        "evidence_window": packet.get("evidence_window"),
        "attribution": "Offline checks validate executable hypotheses and guard regressions; next training block is an observational trial, not an equal-budget A/B comparison."}
    if advisory:
        report["attribution"] = "Admission checks execution only; evidence links, agent assertions and old-completion preservation are advisory. The next interaction window tests the revision hypothesis; no learning benefit or causal A/B result is established."
        trace = {"validation_mode": mode, "status": status, "update": update, "trial_id": trial_id,
            "parent_descriptor_hash": digest(descriptors), "proposed_descriptor_hash": digest(revised),
            "active_descriptor_hash": digest(active), "selection": selection,
            "revisions": [{"candidate_id": cid, "template_id": validated[cid]["item"]["template_id"],
                "observed_cases": [cases[c] for c in validated[cid]["proposal"]["case_ids"]],
                "structured_proposal": validated[cid]["proposal"],
                "program_changes": validated[cid]["program_changes"],
                "offline_audit": validated[cid]["item"]["validation"]} for cid in ids],
            "next_review": {"primary_outcome": "independent_native_success",
                "review_previous_issues_first": True, "compare_reward_only_within_same_version": True,
                "expected_outcomes": report["expected_outcomes"]}, "online_learning_validated": False}
        _write(destination / "revision_trace.json", trace)
        report["revision_trace"] = str(destination / "revision_trace.json")
    _write(destination / "search_report.json", report)
    return report



def pending_probes(packet):
    executed = {(p.get("request", {}).get("task_id"), p.get("request", {}).get("update"),
                 p.get("request", {}).get("start_step"))
                for p in packet.get("physical_probe_results", []) if p.get("executed", False)}
    return [{"task_id": review["task_id"], **probe}
        for review in packet["temporal_reviews"]
        for probe in review["diagnosis"].get("physical_probes", [])
        if (review["task_id"], probe.get("update"), probe.get("start_step")) not in executed]


def _history_points(histories):
    """Retain sample counts and all checkpoints, not just reward maxima."""
    points = defaultdict(list)
    for item in histories:
        report = item.get("report", item)
        for task in report["tasks"]:
            count = task.get("episode_count", len(task.get("episodes", [])))
            episodes = task.get("episodes", [])
            successes = sum(bool(e.get("native_success")) for e in episodes) if episodes else None
            rate = task.get("native_success_rate")
            if rate is None and successes is not None and count:
                rate = successes / count
            points[task["task_id"]].append({"update": report["update"], "episode_count": count,
                "success_count": successes, "native_success_rate": rate,
                "mean_return": task.get("mean_return"), "mean_length": task.get("mean_length")})
    return {task: sorted(rows, key=lambda r: r["update"]) for task, rows in sorted(points.items())}


def _trend(points):
    valid = [p for p in points if isinstance(p.get("native_success_rate"), (float, int))
             and math.isfinite(p["native_success_rate"])]
    if not valid:
        return {"points": len(points), "direction": "unavailable"}
    n = len(valid); sx = sum(p["update"] for p in valid) / n
    sy = sum(p["native_success_rate"] for p in valid) / n
    denominator = sum((p["update"] - sx) ** 2 for p in valid)
    slope = sum((p["update"] - sx) * (p["native_success_rate"] - sy) for p in valid) / denominator if denominator else None
    return {"points": n, "first": valid[0]["native_success_rate"], "last": valid[-1]["native_success_rate"],
        "mean": sy, "ols_slope_per_update": slope,
        "direction": "insufficient_points" if slope is None else "increasing" if slope > 0 else "decreasing" if slope < 0 else "flat",
        "uncertainty": "Descriptive repeated-policy evaluations, not independent samples or causal estimates."}


def trial_artifact_directory(output, filename, previous):
    """Canonical reports may reference one immutable method attempt in that round."""
    output, filename = Path(output).resolve(), Path(filename)
    expected = output / "feedback" / f"update_{previous['update']:06d}"
    if filename.parent.resolve() != expected or filename.name != "report.json":
        raise ValueError("Prior trial report is outside its declared run and round")
    target = Path(previous.get("artifact_dir", filename.parent))
    if any(part.is_symlink() for part in (target, *target.parents, filename)):
        raise ValueError("Prior trial artifacts cannot contain symlinks")
    target = target.resolve()
    if target != expected and not (target.parent.name == "method_attempts" and target.parent.parent == expected):
        raise ValueError("Prior trial artifact directory is outside its canonical round")
    if target != expected and read(target / "report.json") != previous:
        raise ValueError("Nested trial report differs from its canonical publication")
    return target


def review_trial(output, destination, update, descriptors, current_history):
    """Link the last selected version to later outcomes without claiming causality."""
    output, destination = Path(output), Path(destination)
    prior = []
    for filename in sorted((output / "feedback").glob("update_*/report.json")):
        report = read(filename)
        if report.get("update", update) < update and report.get("status") == "accepted_for_trial" and report.get("trial_id"):
            prior.append((filename, report))
    if not prior:
        result = {"status": "no_previous_structured_trial", "update": update,
                  "online_learning_validated": False}
    else:
        filename, previous = prior[-1]
        artifacts = trial_artifact_directory(output, filename, previous)
        packet_file = artifacts / "packet.json"
        packet = read(packet_file)
        baseline = _history_points(packet.get("learning_history", []))
        post = _history_points(current_history)
        tasks = sorted(set(baseline) | set(post))
        same_version = previous["descriptor_hash"] == digest(descriptors)
        cases_file = artifacts / "cases.json"
        cases = read(cases_file) if cases_file.exists() else {}
        parent_file = artifacts / "parent_descriptors.json"
        parent_programs = protocol.programs(read(parent_file)) if parent_file.exists() else {}
        result = {"status": "observed" if same_version else "version_mismatch",
            "update": update, "trial_id": previous["trial_id"],
            "selected_at_update": previous["update"], "source_report": str(filename),
            "source_artifact_dir": str(artifacts),
            "baseline_descriptor_hash": previous["parent_descriptor_hash"],
            "expected_descriptor_hash": previous["descriptor_hash"], "observed_descriptor_hash": digest(descriptors),
            "case_ids": previous.get("case_ids", []), "expected_outcomes": previous.get("expected_outcomes", []),
            "prior_parent_programs": parent_programs,
            "prior_cases": list(cases.values()),
            "case_links": [{"case_id": cid, "task_id": cases.get(cid, {}).get("task_id"),
                           "stage_id": cases.get(cid, {}).get("stage_id"),
                           "template_id": cases.get(cid, {}).get("template_id")}
                          for cid in previous.get("case_ids", [])],
            "tasks": [{"task_id": task, "baseline": baseline.get(task, []), "post": post.get(task, []),
                "baseline_trend": _trend(baseline.get(task, [])), "post_trend": _trend(post.get(task, [])),
                "last_native_delta": (post[task][-1]["native_success_rate"] - baseline[task][-1]["native_success_rate"])
                    if baseline.get(task) and post.get(task) and baseline[task][-1]["native_success_rate"] is not None
                    and post[task][-1]["native_success_rate"] is not None else None}
                      for task in tasks],
            "phase_outcomes": "Match prior case stage IDs to current continuous-window diagnoses; native outcomes alone cannot close a phase issue.",
            "resolution": "pending_current_case_diagnosis", "online_learning_validated": False,
            "attribution": "observational before/after training; no unchanged-constraint equal-budget control",
            "reward_comparability": "Reward changed with the descriptor version; compare independent native outcomes and physical phase evidence, not raw return alone."}
    _write(destination / "trial_review.json", result)
    return result


def finalize_trial_review(trial_review, temporal_reviews, destination):
    """Resolve the old condition explicitly; another blocked phase is distinct."""
    result = copy.deepcopy(trial_review)
    if result.get("status") not in {"observed", "version_mismatch"}:
        _write(Path(destination) / "trial_review.json", result)
        return result
    current = defaultdict(list)
    issue_reviews = {}
    all_refs = set()
    for review in temporal_reviews:
        task = review["task_id"]
        for case in review["diagnosis"]["cases"]:
            current[(task, case["stage_id"])].append(case)
            all_refs.update(case["evidence_refs"])
        for issue in review["diagnosis"].get("prior_issue_reviews", []):
            if issue["case_id"] in issue_reviews:
                raise ValueError("Duplicate explicit review of an old issue")
            issue_reviews[issue["case_id"]] = {**issue, "task_id": task}
    prior = {case["case_id"]: case for case in result.get("prior_cases", [])}
    case_outcomes = []
    for link in result.get("case_links", []):
        key = link["task_id"], link["stage_id"]
        observations = current.get(key, [])
        judgment = issue_reviews.get(link["case_id"])
        if result["status"] == "version_mismatch":
            resolution = "not_applied"
        elif judgment is None:
            resolution = "insufficient_evidence"
        else:
            if (judgment["task_id"] != link["task_id"]
                    or judgment["resolution"] not in {"resolved", "unresolved", "insufficient_evidence"}
                    or not judgment["criterion_comparison"].strip()
                    or not judgment["evidence_refs"]):
                raise ValueError("Old issue review needs same-task evidence and an explicit criterion comparison")
            # Temporal diagnosis validates IDs against every presented current
            # window, which can include uncited case windows. Do not narrow that
            # evidence to only frames referenced by current-stage cases again.
            resolution = judgment["resolution"]
        case_outcomes.append({**link, "resolution": resolution,
            "prior_condition": prior.get(link["case_id"], {}).get("blocked_condition"),
            "criterion_comparison": judgment["criterion_comparison"] if judgment else "No old-condition-specific judgment was supplied",
            "evidence_refs": judgment["evidence_refs"] if judgment else [],
            "current_case_ids": [c["case_id"] for c in observations],
            "current_conditions": [c["blocked_condition"] for c in observations],
            "judgment_source": "explicit agent review of the old condition against current physical windows; observational"})
    resolved = {o["case_id"] for o in case_outcomes if o["resolution"] == "resolved"}
    prior_by_stage = defaultdict(list)
    for case in prior.values():
        prior_by_stage[(case.get("task_id"), case["stage_id"])].append(case)
    regressions = []
    for key, observations in current.items():
        old = prior_by_stage.get(key, [])
        for observation in observations:
            if not observation["blocked"]:
                continue
            condition = observation["blocked_condition"]
            identity = condition["source"], condition["pointer"]
            same = [c for c in old if (c["blocked_condition"]["source"], c["blocked_condition"]["pointer"]) == identity]
            resolved_other = [c for c in old if c["case_id"] in resolved and c["blocked_condition"]["pointer"]
                and condition["pointer"] and (c["blocked_condition"]["source"], c["blocked_condition"]["pointer"]) != identity]
            if ((same and not any(c["blocked"] for c in same)) or resolved_other
                    or (old and not any(c["blocked"] for c in old))):
                regressions.append({"task_id": key[0], "stage_id": key[1], "resolution": "new_blockage",
                    "current_condition": condition, "prior_case_ids": [c["case_id"] for c in old],
                    "current_case_ids": [observation["case_id"]], "evidence_refs": observation["evidence_refs"],
                    "attribution": "new observed condition blockage; not established as caused by the revision"})
    result["case_outcomes"] = case_outcomes
    result["new_blockages"] = regressions
    statuses = {c["resolution"] for c in case_outcomes}
    result["resolution"] = ("not_applied" if result["status"] == "version_mismatch" else
        "unresolved" if "unresolved" in statuses else
        "insufficient_evidence" if not case_outcomes or "insufficient_evidence" in statuses else
        "resolved_with_new_blockage" if regressions else "resolved")
    result["phase_outcomes"] = "Each old issue is judged against its own condition; a remaining or new blockage elsewhere in the same subtask is reported separately."
    _write(Path(destination) / "trial_review.json", result)
    return result
