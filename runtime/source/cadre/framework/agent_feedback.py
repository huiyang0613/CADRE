"""Fresh-run feedback admission and observed traces; no simulator or model imports.

Admission supports shaping edits only. Hard event semantics, temporal registers,
dependencies, physical constants and the native objective are frozen.
"""
from __future__ import annotations

import copy
import datetime
import hashlib
import importlib.util
import json
import math
import shutil
import tempfile
from pathlib import Path

from .config import ROOT, digest, path, read

CREDITS = ("approach_credit", "closing_credit", "stability_credit", "lifting_credit")
PROFILE = "agent_shaping_admission_v1"


from .feedback_errors import FeedbackUnavailableError, FeedbackImplementationError
from cadre.feedback.stage_interface import template_id


class MemoryContextBudgetError(FeedbackUnavailableError, ValueError):
    """An explicit optional memory read exceeded its independent allocation."""


def write(filename, value, *, immutable=False):
    filename = Path(filename)
    filename.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    value = json.loads(text)  # Compare immutable artifacts in their actual JSON domain.
    if immutable and filename.exists():
        if read(filename) != value:
            raise ValueError("Frozen agent artifact changed: " + str(filename))
        return
    temporary = filename.with_suffix(filename.suffix + ".tmp")
    temporary.write_text(text)
    temporary.replace(filename)


def file_ref(filename):
    original = Path(filename)
    original = original if original.is_absolute() else ROOT / original
    if any(part.is_symlink() for part in (original, *original.parents)):
        raise ValueError("Symlink in agent input: " + str(original))
    p = original.resolve()
    if not p.is_file():
        raise ValueError("Missing regular agent input: " + str(p))
    return {"path": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}


def enabled(cfg):
    return bool(cfg.get("agent_runtime"))


# Regeneration after failed trials carries every tested branch's evidence; both
# providers' context windows are far larger than this text budget.
MAX_TEXT_BUDGET = 128000
INITIAL_TEXT_BUDGET = 48000


def context_limits(cfg):
    runtime = cfg["agent_runtime"]
    policy = runtime.get("context_policy")
    if policy is None:
        budget = runtime.get("context_budget", {})
        policy = {"id":"agent_bounded_context_v1", "text_token_budget":budget.get("text_tokens",64000),
            "image_token_reserve":budget.get("image_token_reserve",24000),
            "output_token_reserve":budget.get("output_token_reserve",8192)}
    if policy.get("id") != "agent_bounded_context_v1":
        raise ValueError("Unknown agent context policy")
    text_budget = policy.get("text_token_budget",64000)
    if type(text_budget) is not int or not 16000 <= text_budget <= MAX_TEXT_BUDGET:
        raise ValueError(f"CADRE text budget must be between 16000 and {MAX_TEXT_BUDGET} tokens")
    for key in ("image_token_reserve","output_token_reserve"):
        if type(policy.get(key)) is not int or policy[key] < 0:
            raise ValueError("Invalid context planning allocation")
    # The first evidence round's cap; tasks with a larger state or course plan may raise it.
    initial = policy.get("initial_text_token_budget")
    if initial is not None and (type(initial) is not int or not 16000 <= initial <= text_budget):
        raise ValueError("Initial agent text budget must be between 16000 tokens and the request budget")
    return {**policy, "maximum_images":24, "maximum_read_rounds":4,
        "image_tokens_observed":False, "provider_framing_tokens_observed":False}


def memory_context(cfg, task_ids):
    """Validate the frozen retrieval, never re-query mutable memory during a call."""
    options = cfg.get("agent_runtime", {}).get("memory")
    if options is None:
        return None
    if options.get("id") != "agent_memory_v1":
        raise ValueError("Unknown agent memory policy")
    if ("text_token_budget" in options and "token_budget" in options
            and options["text_token_budget"] != options["token_budget"]):
        raise ValueError("Conflicting agent memory token budgets")
    budget = options.get("token_budget", options.get("text_token_budget", 4096))
    if type(budget) is not int or not 1 <= budget <= 16384:
        raise ValueError("CADRE memory budget must be between 1 and 16384 tokens")
    contexts = cfg.get("_agent_memory_context")
    if not isinstance(contexts, dict):
        raise ValueError("CADRE memory context must be frozen before diagnosis")
    if not task_ids or len(set(task_ids)) != len(task_ids):
        raise ValueError("CADRE memory delivery requires explicit unique task IDs")
    from .agent_memory import validate_context
    selected = {}
    for task in task_ids:
        if task not in contexts:
            raise ValueError("Missing frozen memory context for task: " + task)
        value = contexts[task]
        validate_context(value)
        if value["budget"]["token_budget"] > budget:
            raise ValueError("Task memory allocation exceeds the invocation memory budget")
        if value.get("task_id") != task:
            raise ValueError("Frozen memory context belongs to another task")
        selected[task] = copy.deepcopy(value)
    return selected


def prior_feedback_issues(prior, context, descriptor):
    """Require current evidence comparisons for the latest completed keep or trial cases."""
    result = copy.deepcopy(prior)
    known = {issue["case_id"]: issue for issue in result}
    entries = context["entries"]
    if not entries:
        return result
    stages = {stage["id"]: template_id(stage) for stage in descriptor["stages"]}
    for case in entries[0]["cases"]:
        sid, cid = case.get("stage_id"), case.get("case_id")
        if (sid not in stages or case.get("template_id") != stages[sid]
                or not isinstance(cid, str) or not cid.startswith(descriptor["task_id"]+"/"+sid+"/")):
            raise ValueError("Mandatory prior case no longer matches the current task contract")
        if cid in known:
            # Preserve the trial's original criterion, but acknowledge its exact
            # copy in the delivered summary. Case identity alone is insufficient.
            issue = known[cid]
            delivery = delivered_prior_criterion(issue, context)
            if delivery:
                issue.update(memory_context_identity=context['identity'],
                    memory_record_id=delivery['event_id'], prior_criterion_delivery=delivery)
            continue
        result.append({**copy.deepcopy(case), "prior_kind":"completed_feedback",
            "feedback_update":entries[0].get("update"),
            "memory_record_id":entries[0]["event_id"], "memory_context_identity":context["identity"],
            "prior_criterion_available":isinstance(case.get("blocked_condition"), dict)})
        known[cid] = result[-1]
    return result


def delivered_prior_criterion(issue, context):
    """Locate exact original trial criteria in the verified, delivered context."""
    for index, entry in enumerate(context['entries']):
        if (entry.get('update') != issue.get('selected_at_update')
                or not issue.get('trial_id') or entry.get('trial_id') != issue['trial_id']):
            continue
        for case_index, case in enumerate(entry.get('cases', [])):
            if case.get('case_id') != issue.get('case_id') or not isinstance(case.get('blocked_condition'), dict):
                continue
            keys = ('stage_id', 'template_id', 'blocked_condition', 'physical_observation',
                    'hypothesis', 'alternative_causes', 'expected_online_effect')
            if any(issue.get(k) != case.get(k) for k in keys):
                continue
            expected, revision = issue.get('expected_outcome'), case.get('revision', {})
            if not isinstance(expected, dict) or not expected:
                continue
            if any(k not in revision or revision[k] != v for k, v in expected.items()):
                continue
            return {'event_id': entry['event_id'], 'pointer': f'/entries/{index}/cases/{case_index}',
                'context_identity': context['identity'],
                'criterion_sha256': digest({'condition': case['blocked_condition'], 'expected_outcome': expected}),
                'scope': 'Exact original problem and prediction delivered; not a claim of model cognition.'}
    return None


def prior_criterion_is_delivered(issue, context):
    if issue.get('memory_context_identity') != context['identity'] or not issue.get('prior_criterion_available'):
        return False
    if issue.get('prior_kind') == 'completed_feedback':
        return any(entry.get('event_id') == issue.get('memory_record_id') and any(
            case.get('case_id') == issue.get('case_id') and case.get('blocked_condition') == issue.get('blocked_condition')
            for case in entry.get('cases', [])) for entry in context['entries'])
    delivery = delivered_prior_criterion(issue, context)
    return delivery is not None and delivery == issue.get('prior_criterion_delivery')


def memory_delivery(cfg, packet):
    """Identity of memory supplied in this request, not a claim of model cognition."""
    task_ids = [packet["task_id"]] if packet.get("task_id") else list(cfg.get("tasks", []))
    selected = memory_context(cfg, task_ids)
    if selected is None:
        return None
    if packet.get("prior_feedback") != selected:
        raise ValueError("Model request is missing or changed frozen prior feedback")
    from .agent_memory import reference_token_count
    expansions = [item for item in packet.get("expanded_sections", []) if item.get("source") == "memory"]
    expansion_tokens = sum(reference_token_count(item) for item in expansions)
    options = cfg["agent_runtime"]["memory"]
    budget = options.get("token_budget", options.get("text_token_budget", 4096))
    total = reference_token_count({"prior_feedback":selected, "expanded_memory":expansions})
    if total > budget:
        raise MemoryContextBudgetError("Mandatory prior feedback or additional memory reads exceed the independent memory token budget")
    contexts = {}
    for task, value in selected.items():
        contexts[task] = {"identity": value["identity"], "budget": value["budget"],
            "coverage": value["coverage"], "entries_sha256": digest(value["entries"]),
            "records":[{key:entry[key] for key in ("event_id", "event_key", "payload_sha256")}
                for entry in value["entries"]]}
    return {"schema": "cadre.agent_memory_delivery.v1", "status": "supplied_in_request",
        "contexts": contexts,
        "aggregate_memory_tokens":total, "aggregate_token_budget":budget,
        "preferred_token_budget":options.get("preferred_token_budget", budget),
        "above_preferred_budget":total > options.get("preferred_token_budget", budget),
        "additional_memory_read_tokens":expansion_tokens,
        "budget_scope":"Reference tokens of the complete prior_feedback task map and all supplied memory expansions, including their metadata. This receipt is counted in the overall request budget.",
        "provider_read_confirmed": False,
        "interpretation": "All selected compact prior cases, including keep decisions, are in this request. Raw historical evidence remains archived; supplied text does not prove model attention."}


def _rule_ref(cfg, filename):
    ref = file_ref(filename)
    options = cfg["agent_runtime"]
    root = path(options["run_root"])
    candidate = path(ref["path"])
    if candidate.is_relative_to(root / "rules"):
        return ref
    revision = options.get("method_revision")
    if not isinstance(revision, str) or not revision.replace("_", "").isalnum():
        raise ValueError("Rules must come from the frozen run or active method revision")
    revision_root = root / "method_revisions" / revision
    if not candidate.is_relative_to(revision_root / "rules"):
        raise ValueError("Rules must come from the frozen run or active method revision")
    snapshot_ref = file_ref(options["method_snapshot"])
    if not path(snapshot_ref["path"]).is_relative_to(revision_root):
        raise ValueError("Revision rules require an active revision snapshot")
    snapshot = read(snapshot_ref["path"])
    expected = snapshot.get("initialization_sha256", {}).get(str(candidate.relative_to(root)))
    if expected != ref["sha256"]:
        raise ValueError("Revision rule is missing or changed in frozen method snapshot")
    return ref


def feedback_round_root(cfg, output, update):
    destination = path(output)/"feedback"/f"update_{update:06d}"
    retry = cfg.get('_agent_feedback_round')
    if retry is not None:
        number = retry.get('number')
        if type(number) is not int or number < 2:
            raise ValueError('Reward retry round requires an integer number >= 2')
        destination = destination/'reward_retries'/f'round_{number:03d}'
    return destination


def feedback_destination(cfg, output, update):
    destination = feedback_round_root(cfg, output, update)
    attempt = cfg.get("agent_runtime", {}).get("feedback_method_attempt")
    if attempt:
        if not isinstance(attempt, str) or not attempt.replace("_", "").isalnum():
            raise ValueError("Invalid feedback method attempt")
        destination = destination/"method_attempts"/attempt
    return destination


def prepare_context(cfg, destination, descriptors, evaluation):
    options = cfg["agent_runtime"]
    if (cfg["feedback"].get("search", {}).get("validation_mode") != "direct_submit_v1"
            or cfg["feedback"].get("diagnosis_mode") != "structured_v1"
            or not cfg.get("temporal_evidence", {}).get("enabled")):
        raise ValueError("CADRE requires structured temporal diagnosis and direct proposal transport")
    if not Path(destination).resolve().is_relative_to(path(options["run_root"])/"feedback"):
        raise ValueError("CADRE output differs from declared run root")
    if cfg.get("temporal_evidence", {}).get("history_sources"):
        raise ValueError("Fresh agent cannot inherit history")
    rules = {}
    from .stage_skills import options as skill_options
    for key in ("rules_path",):
        ref = _rule_ref(cfg, options[key])
        rules[key] = {**ref, "text": Path(ref["path"]).read_text()}
    if '## Skill routing' in rules['rules_path']['text'] and not skill_options(cfg):
        raise ValueError('Stage-owned agent rules require their frozen stage_skills configuration')
    request = cfg.get("_agent_diagnosis", {})
    if not request.get("request_id"):
        raise ValueError("CADRE diagnosis needs a scheduler request ID")
    updates = int(cfg["feedback"].get("trial_updates", 0))
    if updates <= 0:
        raise ValueError("A finite positive trial budget is required")
    if cfg.get("_curriculum_feedback"):
        cfg["_curriculum_feedback"]["instruction"] = "Current-course shaping only; preserve hard event geometry, temporal registers, completion predicates and fixed reference evaluator. Compare physical reference progress, not reward increases."
    escalation = None
    if options.get("escalation", {}).get("enabled", False):
        from .feedback_escalation import build_context
        update = evaluation.get("update", request.get("trigger_update"))
        if type(update) is not int:
            raise ValueError("Feedback escalation requires an exact evaluation update")
        escalation = build_context(cfg, path(options["run_root"]), update, cfg.get("_curriculum_feedback"))
        write(Path(destination)/"escalation_context.json", escalation, immutable=True)
        cfg["_feedback_escalation"] = copy.deepcopy(escalation)
    else:
        cfg.pop("_feedback_escalation", None)
    context = {"profile": PROFILE, "method_id": options.get("method_id"),
        "rules": rules, "diagnosis_request": request, "context_policy":context_limits(cfg),
        "parent_descriptor_hash": digest(descriptors),
        "current_course": cfg.get("_curriculum_feedback"),
        "fixed_evaluation": evaluation.get("curriculum"),
        "learner_signal_contract": {"gamma": cfg["rsl_rl"]["algorithm"]["gamma"],
            "subgoal_bonus": cfg["curriculum"]["subgoal_bonus"],
            "success_hold_steps": cfg["curriculum"]["success_hold_steps"],
            "course_horizons": cfg["curriculum"]["courses"],
            "native_termination": cfg["training_episode_mode"],
            "continuation": "Prefix learner reward uses gamma*next_Phi-Phi+fixed subgoal bonus. Native/subgoal terminals zero next_Phi; timeouts bootstrap. Full-task uses the frozen dependency-gated stage-score sum.",
            "implementation": file_ref(Path(__file__).with_name("curriculum.py"))},
        "supported_edits": "Only score and current-course continuous credit expressions. Preserve all hard outputs, event diagnostics, temporal registers, dependencies, static geometry/thresholds and base config. Definitions exclusively used by these soft signals may change. Unsupported event revisions must be reported, not approximated by a weaker contract.",
        "trial_limits": {"updates": updates,
            "environment_steps": updates * cfg["rollout_steps"] * cfg["envs_per_task"] * cfg.get("expected_world_size", 1) * len(cfg["tasks"]),
            "review": "At budget expiry or earlier course/reset change, review the original prediction and fixed course/native metrics. No stacking before review.",
            "rollback": "Reward-only rollback requires an explicit trainer decision; it cannot undo learned policy updates."},
        "executor_sources": [file_ref(filename) for filename in (
            Path(__file__), Path(__file__).with_name("curriculum.py"), Path(__file__).with_name('course_reward.py'),
            Path(__file__).parents[1]/"rewards/program.py",
            Path(__file__).parents[1]/"rewards/tensor_reward.py",
            Path(__file__).parents[1]/"rewards/tensor_constraints.py")],
        "claim_limit": "Checks certify only preserved hard semantics and execution/influence on supplied sequences, never improved learning. Report unknowns and competing explanations."}
    if cfg.get('_retry_experience'):
        context['retry_experience'] = copy.deepcopy(cfg['_retry_experience'])
    if options.get('task_strategy_revision'):
        # An explicit human-approved profile change, not inferred Agent memory.
        context['task_strategy_revision'] = copy.deepcopy(options['task_strategy_revision'])
    evidence_review = review_evidence_action(cfg, evaluation)
    if evidence_review is not None:
        context['pending_evidence_review'] = evidence_review
    from .reward_signal_audit import read_training_evidence
    signal_evidence = read_training_evidence(path(options['run_root']), cfg,
        evaluation.get('update', request.get('trigger_update', 0)))
    write(Path(destination) / 'training_signal_audit.json', signal_evidence, immutable=True)
    context['training_signal_audit'] = signal_evidence
    context['executor_sources'].append(file_ref(Path(__file__).with_name('reward_signal_audit.py')))
    if escalation is not None:
        context["feedback_escalation"] = copy.deepcopy(escalation)
        context["executor_sources"].append(file_ref(Path(__file__).with_name("feedback_escalation.py")))
    if (options.get('multilevel') or {}).get('enabled'):
        context['multilevel_policy'] = copy.deepcopy(options['multilevel'])
        context['executor_sources'].extend(file_ref(Path(__file__).with_name(name))
            for name in ('multilevel_feedback.py', 'course_redesign.py', 'branch_trials.py'))
    context["context_hash"] = digest(context)
    write(Path(destination) / "agent_context.json", context, immutable=True)
    cfg["_agent_context"] = context
    cfg["_agent_feedback_dir"] = str(destination)
    return context


def prompt_context(cfg, prompt, packet):
    context = cfg.get("_agent_context")
    if not context:
        raise ValueError("CADRE model call has no frozen rules/context")
    instruction = ("\nRUNTIME CONTRACT:\nFollow the supplied frozen agent rules and stage skill. "
        "Separate observations, hypotheses and demonstrated contradictions; zero success does not prove a reward bug. "
        "Use the current course, fixed semantics and actual learner signal. Do not import task-specific human answers. "
        "Only shaping-only proposals are supported by this executor; event/plan/control changes are out of scope. "
        "When activation is disallowed by the scheduler, diagnose and retain/collect evidence without proposing a new trial. "
        "If pending_evidence_review is measured, compare its frozen competing predictions with the supplied "
        "deadline measurement before choosing the next action. Do not renew its collection budget or treat "
        "measurement availability as proof that a hypothesis is correct. "
        "Answer in English. No external tools.\n")
    from .stage_skills import model_rules
    stage = cfg.get("_agent_stage", "rl-diagnose")
    selected_rules = model_rules(cfg, stage)
    delivered_context = context
    if selected_rules is not None:
        delivered_context = {**context, "rules": selected_rules, "active_stage": stage}
        instruction = "\nFollow the supplied top-level policy and active stage skill. Use the supplied native schema and available interfaces; answer in English. No external tools.\n"
    packet = {**packet, "agent_context": delivered_context}
    if cfg.get("agent_runtime", {}).get("escalation", {}).get("enabled", False):
        escalation = cfg.get("_feedback_escalation")
        if (context.get("context_hash") != digest({k:v for k,v in context.items() if k != "context_hash"})
                or not isinstance(escalation, dict) or escalation != context.get("feedback_escalation")):
            raise ValueError("Feedback escalation is missing or differs from its frozen context")
        if "feedback_escalation" in packet and packet["feedback_escalation"] != escalation:
            raise ValueError("Model packet changed the frozen feedback escalation")
        packet["feedback_escalation"] = copy.deepcopy(escalation)
        instruction += ("Read feedback_escalation before selecting evidence. Revisit previous keep reasons and "
            "original trial predictions; distinguish observed no_improvement or falsification from insufficient_evidence. "
            "A stalled policy can justify a learning-guidance experiment without proving a reward bug. ")
        if escalation.get("active"):
            instruction += ("Escalation is active: seek a coherent structural redesign of the current-course "
                "continuous reward or credit computation beyond a coefficient-only adjustment. "
                "During diagnosis, formulate actionable competing mechanisms and request the program/expression "
                "and physical evidence needed to design and falsify a bounded experiment. Cite supplied evidence; "
                "do not convert uncertainty into either a fabricated bug or another unsupported keep. "
                "Use existing-artifact reads within the diagnosis budget, then formulate new reward hypotheses. "
                "Missing evidence becomes explicit trial limitations, competing predictions and falsification. "
                "Do not replace reward candidates with future-training measurement or profile-revision actions. "
                "A bounded trial does not require proof of a reward bug or elimination of every competing cause. "
                "Keep native success, hard predicates, dependencies, temporal registers, task decomposition and PPO fixed. ")
        instruction += "Escalation is experiment planning, not proof of causal improvement; obey scheduler activation and trial-budget limits.\n"
    task_ids = [packet["task_id"]] if packet.get("task_id") else list(cfg.get("tasks", []))
    prior = memory_context(cfg, task_ids)
    if prior is not None:
        if "prior_feedback" in packet and packet["prior_feedback"] != prior:
            raise ValueError("Model packet changed the frozen memory selection")
        packet["prior_feedback"] = prior
        if "case_memory" in packet:
            packet["case_memory"] = {"delivery": "replaced_by_bounded_prior_feedback",
                "archive": str(Path(cfg["_agent_feedback_dir"])/"packet.json") if cfg.get("_agent_feedback_dir") else None,
                "raw_history_supplied": False}
        if isinstance(packet.get("prior_trial_review"), dict):
            original = packet["prior_trial_review"]
            # Keep the current trial-control outcome; old program trees and full
            # historical case chains belong to the separately budgeted archive.
            allowed = {"status", "update", "trial_id", "selected_at_update", "source_report",
                "source_artifact_dir", "baseline_descriptor_hash", "expected_descriptor_hash",
                "observed_descriptor_hash", "case_ids", "expected_outcomes", "case_links", "tasks",
                "phase_outcomes", "resolution", "online_learning_validated", "attribution",
                "reward_comparability", "case_outcomes", "new_blockages", "context_changed",
                "current_context", "review_reason", "historical_projection", "outcome",
                "observable_trial_assessment", "physical_prediction_outcome"}
            packet["prior_trial_review"] = {key: value for key, value in original.items() if key in allowed}
            omitted = sorted(set(original)-allowed)
            if omitted:
                packet["prior_trial_review"]["historical_projection"] = {
                    "omitted_fields": omitted, "source_sha256": digest(original),
                    "archive": str(Path(cfg["_agent_feedback_dir"])/"trial_review.json") if cfg.get("_agent_feedback_dir") else None,
                    "raw_historical_fields_supplied": False,
                    "prior_case_summary_source": "prior_feedback"}
        packet["memory_delivery"] = memory_delivery(cfg, packet)
        instruction += ("Prior feedback is supplied in prior_feedback, including previous keep/no-change cases. "
            "Read its observations, hypotheses, alternatives, decisions and falsification criteria before diagnosing. "
            "Compare current observations with each prior hypothesis, its competing explanations and falsification criteria. "
            "For every prior_issues case, return a criterion-specific current-evidence review, including keep cases; "
            "insufficient_evidence is valid and no trial is implied. Past model conclusions are not physical ground truth. "
            "Coverage explicitly lists selected and omitted records. Raw historical evidence is not newly observed.\n")
    return prompt + instruction, packet


def _walk(value):
    yield value
    if isinstance(value, dict):
        for child in value.values():
            yield from _walk(child)
    elif isinstance(value, list):
        for child in value:
            yield from _walk(child)


def _closure(program, roots):
    """Definition dependency cone; read paths to registers stay explicit."""
    defs, found = program.get("definitions", {}), {}
    pending = list(roots)
    while pending:
        value = pending.pop()
        for node in _walk(value):
            if isinstance(node, dict) and "ref" in node:
                key = node["ref"]
                if key not in defs:
                    raise ValueError("Unknown definition: " + key)
                if key not in found:
                    found[key] = defs[key]
                    pending.append(defs[key])
    return found


def _program(constraint):
    from cadre.rewards.program import identity_program
    return constraint.get("program", identity_program())


def _hard_projection(program):
    outputs = {k: v for k, v in program["outputs"].items() if k != "score"}
    events = {k: v for k, v in program.get("diagnostics", {}).items() if k.startswith("event_")}
    memory = program.get("memory", {})
    roots = [outputs, events, memory]
    return {"outputs": outputs, "events": events, "memory": memory,
        "definitions": _closure(program, roots),
        "metadata": {k: v for k, v in program.items() if k not in {"outputs", "definitions", "memory", "diagnostics"}}}


def fixed_projection(descriptors):
    result = copy.deepcopy(descriptors)
    for descriptor in result.values():
        for stage in descriptor["stages"]:
            stage["constraint"].pop("program", None)
    return result


def check_scope(parent, candidate, context):
    """Conservative static equivalence, stronger than sampled preservation tests."""
    from cadre.feedback.revisions import _validate_descriptor
    from cadre.rewards.program import validate_program
    if fixed_projection(parent) != fixed_projection(candidate):
        raise ValueError("Fixed task structure, geometry, thresholds or final goals changed")
    changed, influence = [], []
    if parent != candidate:
        for descriptor in parent.values():
            for stage in descriptor["stages"]:
                for node in _walk(_hard_projection(_program(stage["constraint"]))):
                    if isinstance(node, dict) and "read" in node:
                        read_path = node["read"]
                        if read_path[0] == "stages" or (read_path[0] == "constraint" and "program" in read_path):
                            raise ValueError("Unsupported cross-program hard dependency")
    course = context.get("current_course") or {}
    allowed = course.get("allowed_stage_ids")
    from .course_reward import active_roots, allowed_aliases, shaping_diagnostics
    editable_diagnostics = shaping_diagnostics(course) | allowed_aliases(course)
    for task in parent:
        _validate_descriptor(candidate[task])
        for old_stage, new_stage in zip(parent[task]["stages"], candidate[task]["stages"]):
            if old_stage == new_stage:
                continue
            sid = old_stage["id"]
            if allowed is not None and sid not in allowed:
                raise ValueError("Future-course stage edit: " + sid)
            old, new = _program(old_stage["constraint"]), _program(new_stage["constraint"])
            validate_program(new)
            old_diagnostics, new_diagnostics = old.get("diagnostics", {}), new.get("diagnostics", {})
            if {k: v for k, v in old_diagnostics.items() if k not in editable_diagnostics} != {k: v for k, v in new_diagnostics.items() if k not in editable_diagnostics}:
                raise ValueError("Non-credit diagnostic expressions must remain fixed")
            if _hard_projection(old) != _hard_projection(new):
                raise ValueError("Hard event/temporal dependency cone changed: " + sid)
            changed.append({"task_id": task, "stage_id": sid,
                            "old_program_hash": digest(old), "new_program_hash": digest(new)})
            a, b = active_roots(old, course), active_roots(new, course)
            if digest([a, _closure(old, [a])]) != digest([b, _closure(new, [b])]):
                influence.append({"task_id": task, "stage_id": sid})
    if not changed:
        raise ValueError("no_effect: candidate is identical to parent")
    if not influence:
        raise ValueError("no_effect: changed expressions are outside the current learner signal")
    return {"status": "passed", "profile": PROFILE, "fixed_semantics_hash": digest(fixed_projection(parent)),
        "changed_stages": changed, "active_signal_changes": influence,
        "semantics_check": "Exact hard outputs/event definitions/registers/dependency closure and fixed descriptor equality; no event-definition edits admitted."}


def learner_signal_evidence(cfg, descriptor, rows):
    """Replay a hypothetical training prefix from the observed evaluation reset.

    Evaluation runs the whole task. Prefix training would stop earlier, so later
    evaluation steps are never mislabeled as reward transitions of that learner.
    """
    import torch
    from cadre.feedback.program import tensor_state, scalar
    from cadre.rewards.program import ProgramConstraintScoreSession
    from .config import reward_config
    from .curriculum import RewardSession
    local = copy.deepcopy(cfg); local["runtime_mode"] = "training"
    # Replays measure the current course's learner signal; rehearsal is a training draw.
    local["curriculum"]["rehearsal_fraction"] = 0.
    reward = reward_config(cfg)
    base = ProgramConstraintScoreSession(descriptor, reward, device="cpu", diagnostics_mode="preserve_v1")
    session = RewardSession(base, descriptor, local, reward, "cpu")
    session.course_index = cfg["_curriculum_feedback"].get("schedule_position", cfg["_curriculum_feedback"]["course_index"])
    session.reset(tensor_state(rows[0]["state"]))
    values = []
    for row in rows[1:]:
        result = session.step(tensor_state(row["state"]),
            terminated=torch.tensor([row.get("terminated", False)]),
            truncated=torch.tensor([row.get("truncated", False)]),
            succeeded=torch.tensor([bool(row.get("native_success", False))]))
        diagnostics = base.program_results[0][1]
        from .course_reward import course_alias, declared
        current = cfg["_curriculum_feedback"]
        declared(current)
        # The current course's declared potential terms, course-local aliases first.
        credits = {}
        for source in current["course_potentials"][current["course"]]:
            if source["source"] == "diagnostic":
                values_by_name = base.program_results[session.stage_index[source["stage"]]][1]
                local = course_alias(current, source["name"])
                credits[source["stage"]+"/"+source["name"]] = scalar(values_by_name.get(local, values_by_name[source["name"]]))
            else:
                credits["target/"+source["course"]] = scalar(session.extra_values[source["course"]]["score"])
        values.append({"control_step": row["control_step"], "evidence_ref": row["evidence_ref"],
            "credits": credits,
            "learner_reward": scalar(result["reward"]),
            "potential": scalar(result["curriculum_potential"]) if "curriculum_potential" in result else None,
            "curriculum_terminated": scalar(result["curriculum_terminated"]),
            "curriculum_truncated": scalar(result["curriculum_truncated"])})
        if values[-1]["curriculum_terminated"] or values[-1]["curriculum_truncated"] or row.get("terminated") or row.get("truncated"):
            break
    return {"scope": "CPU replay with the actual training reward wrapper on the recorded evaluation prefix; not an observed training rollout. Tail after the training stop is excluded.",
        "course_index": session.course_index, "transitions": values,
        "excluded_tail_steps": len(rows)-1-len(values)}


def execution_check(cfg, parent, candidate, reward, trajectories):
    """Execute both actual reward wrappers on bounded real temporal sequences."""
    import torch
    from cadre.feedback.program import tensor_state
    from cadre.rewards.program import ProgramConstraintScoreSession
    from .curriculum import RewardSession
    from .reward_signal_audit import transition_summary
    local = copy.deepcopy(cfg)
    local["runtime_mode"] = "training"
    if local.get("curriculum"):
        local["curriculum"]["rehearsal_fraction"] = 0.
    course = cfg.get("_curriculum_feedback", {}).get("course_index", 0)
    count, changed, max_delta, episodes, resets = 0, 0, 0., [], 0
    for filename, rows in sorted(trajectories.items()):
        if len(rows) < 2:
            continue
        task = rows[0]["task_id"]
        def make(descriptor):
            base = ProgramConstraintScoreSession(descriptor, reward, device="cpu", diagnostics_mode="preserve_v1")
            if cfg.get("curriculum", {}).get("enabled"):
                session = RewardSession(base, descriptor, local, reward, "cpu")
                session.course_index = cfg.get("_curriculum_feedback", {}).get("schedule_position", course)
                return session
            return base
        a, b = make(parent[task]), make(candidate[task])
        initial = tensor_state(rows[0]["state"])
        a.reset(initial); b.reset(initial)
        current = cfg.get("_curriculum_feedback", {})
        prefix = not current["full_task"] if "full_task" in current else course < 3
        initial_phi = [float(s.potential()) if isinstance(s, RewardSession) and prefix else None
                       for s in (a, b)]
        signals = [[], []]
        n, first = 0, None
        for row in rows[1:]:
            state = tensor_state(row["state"])
            kw = {"terminated": torch.tensor([row.get("terminated", False)]),
                  "truncated": torch.tensor([row.get("truncated", False)])}
            succeeded = torch.tensor([bool(row.get("native_success", False))])
            x, y = (s.step(state, **kw, **({"succeeded": succeeded} if isinstance(s, RewardSession) else {}))
                    for s in (a, b))
            for samples, output in zip(signals, (x, y)):
                samples.append({'reward': float(output['reward']),
                    'potential': float(output['curriculum_potential']) if 'curriculum_potential' in output else None,
                    'terminal': bool(output.get('curriculum_terminated', torch.tensor(False)).any())
                        or bool(kw['terminated'].any())})
            ra, rb = float(x["reward"]), float(y["reward"])
            if not math.isfinite(ra) or not math.isfinite(rb):
                raise ValueError("Non-finite actual learner reward")
            for stage in parent[task]["stages"]:
                sid = stage["id"]
                if not torch.equal(x["constraints"][sid]["complete"], y["constraints"][sid]["complete"]):
                    raise ValueError("Hard completion changed during replay")
            delta = abs(ra-rb)
            changed += delta > 1e-7; max_delta = max(max_delta, delta); count += 1; n += 1
            if first is None:
                first = (state, kw, rb)
            if bool(y.get("curriculum_terminated", torch.tensor(False)).any()) or bool(y.get("curriculum_truncated", torch.tensor(False)).any()) or row.get("terminated") or row.get("truncated"):
                break
        if first:
            b.reset(initial)
            again = float(b.step(first[0], **first[1])["reward"])
            if abs(again-first[2]) > 1e-6:
                raise ValueError("Reward reset did not reproduce first transition")
            resets += 1
        episodes.append({"path": filename, "steps_checked": n,
                         "initial_id": rows[0].get("init_index"), "update": rows[0].get("update"),
                         "signal_audit": {name: transition_summary(samples,
                             cfg['rsl_rl']['algorithm']['gamma'], phi)
                             for name, samples, phi in zip(('parent', 'candidate'), signals, initial_phi)}})
    if not count:
        raise ValueError("No executable trajectory coverage")
    return {"status": "passed" if changed else "insufficient_coverage", "device": "cpu",
        "actual_curriculum_wrapper": bool(cfg.get("curriculum", {}).get("enabled")),
        "course_index": course, "steps": count, "changed_reward_steps": changed,
        "maximum_absolute_reward_delta": max_delta, "reset_replays": resets, "episodes": episodes,
        "uncovered": ["Unvisited physical states", "Online learning effect", "New event semantics (unsupported)"],
        "signal_audit_scope": "Same recorded states and actual wrapper; variation/flat-potential diagnostics "
            "do not certify physical guidance, sensitivity at unobserved states, or learning benefit. "
            "Oscillation alone is not an automatic rejection threshold.",
        "note": "Identical sampled signals indicate insufficient coverage, not proof of global no-effect."}


def confirmed_candidate_defect(error, cfg, report, parent):
    """Distinguish an advertised interface defect from an invalid proposal."""
    if isinstance(error, FeedbackImplementationError):
        return error
    if report.get('level') != 4 or not str(error).startswith('Unavailable observation: '):
        return None
    import ast
    try:
        pointer = ast.literal_eval(str(error).removeprefix('Unavailable observation: '))
    except (ValueError, SyntaxError):
        return None
    if not isinstance(pointer, list) or not pointer or pointer[0] != 'initial':
        return None
    filename = Path(cfg.get('_agent_feedback_dir', ''))/'course_redesign'/'packet.json'
    if not filename.is_file():
        return None
    interfaces = read(filename).get('interfaces', {})
    if interfaces.get('initial_semantics') != 'Physical state at this episode reset; same measurement layout as state.':
        return None
    for descriptor in parent.values():
        for stage in descriptor['stages']:
            roles = stage['constraint']
            value = interfaces.get('state_schema_example')
            try:
                for key in pointer[1:]:
                    key = roles[key[1:]] if isinstance(key, str) and key.startswith('$') else key
                    value = value[key]
            except (KeyError, IndexError, TypeError):
                continue
            return FeedbackImplementationError(
                f'Advertised reset-state field is unavailable during candidate replay: {pointer}',
                kind='advertised_observation_interface')
    return None


def review_previous(cfg, destination, update, histories, packet=None):
    from .stage_skills import record
    record(cfg, destination, "trial-review")
    pending = cfg.get("_agent_diagnosis", {}).get("pending_trial")
    if not pending or pending.get("status") != "pending":
        return {"prior_trial_review_completed": False, "prior_trial_id": None}
    trial_id = pending["trial_id"]
    request = cfg["_agent_diagnosis"]
    early_stop = pending.get("context_changed") or request.get("final_budget")
    if update < pending["review_after_update"] and not early_stop:
        return {"prior_trial_review_completed": False, "prior_trial_id": trial_id,
                "pending_reason": "More training required before the original review boundary"}
    root = path(cfg["agent_runtime"]["run_root"])/"feedback"
    prior = [read(p) for p in sorted(root.glob("update_*/report.json")) if p.parent != Path(destination)]
    matches = [r for r in prior if r.get("trial_id") == trial_id]
    if len(matches) != 1 or not matches[0].get("trial_spec"):
        raise ValueError("Pending trial has no unique frozen TrialSpec")
    previous = matches[0]
    spec = previous["trial_spec"]
    current = histories[-1]["report"]
    baseline = spec["baseline_fixed_metrics"]
    measured = current.get("curriculum")
    same = bool(measured and baseline and measured["course"] == baseline["course"] and measured.get("reset") == baseline.get("reset"))
    result = {"trial_id": trial_id, "update": update, "status": "reviewed",
        "outcome": "inconclusive", "same_course_and_reset": same,
        "original_prediction": previous.get("expected_outcomes"), "trial_spec": spec,
        "criterion_review": (packet or {}).get("prior_trial_review"),
        "early_stop": bool(early_stop),
        "baseline_fixed_metrics": baseline, "current_fixed_metrics": measured,
        "source_report": str(path(cfg["agent_runtime"]["run_root"]) / "evaluations" / f"update_{update:06d}" / "report.json"),
        "interpretation": "Bounded observational review completed. Physical predictions remain in the diagnosis record; no controlled causal claim. Context changes and repeated initial states limit inference."}
    if same:
        target = spec["fixed_target"]
        old = baseline["tasks"][0]["success_rates"][target]
        new = measured["tasks"][0]["success_rates"][target]
        result["fixed_target_delta"] = new-old
        result["fixed_metric_evidence"] = "improved" if new-old >= spec["minimum_effect_delta"] else "regressed" if new-old <= -spec["regression_delta"] else "unchanged_or_small_delta"
        result["outcome"] = "inconclusive"  # A metric delta alone cannot resolve every original physical prediction.
    if cfg.get("agent_runtime", {}).get("escalation", {}).get("enabled", False):
        from .feedback_escalation import classify_trial_review
        assessment = classify_trial_review(cfg, result, histories,
            candidate_descriptor_hash=previous["descriptor_hash"])
        result["physical_prediction_outcome"] = result["outcome"]
        result["observable_trial_assessment"] = assessment
        result["outcome"] = assessment["outcome"]
        result["interpretation"] = ("The declared primary fixed metric is classified separately from physical "
            "hypotheses. no_improvement requires a comparable completed budget and sufficient post evaluations; "
            "insufficient_evidence is not a failed reward hypothesis. Outcomes are observational, not causal.")
    write(Path(destination)/"agent_trial_review.json", result, immutable=True)
    return {"prior_trial_review_completed": True, "prior_trial_id": trial_id,
            "prior_trial_review": result}


def _block_escalation(cfg, destination, report, status, reason):
    """Persist a recoverable action, without completing the scheduler boundary."""
    from .feedback_escalation import EscalationPendingAction
    report["diagnosis_completed"] = False
    pending = {"schema": "cadre.agent_escalation_pending.v1", "update": report["update"],
        "request_id": cfg["_agent_diagnosis"]["request_id"],
        "context_hash": report["agent_context_hash"],
        "policy_id": (cfg.get("_feedback_escalation") or {}).get("policy_id"),
        "escalation_level": report.get("escalation_level"), "status": status,
        "report_status": report.get("status"), "plan": copy.deepcopy(report.get("escalation_plan")),
        "admission_receipt": report.get("admission_receipt"),
        "admission_receipt_hash": report.get("admission_receipt_hash"),
        "executed": False, "diagnosis_completed": False, "training_may_continue": False,
        "reason": reason}
    write(Path(destination)/"escalation_action_pending.json", pending, immutable=True)
    raise EscalationPendingAction(f"{status}: {reason}", action=pending)


def _measurement(report, pointer):
    """Read an existing fixed evaluation field, never invent a new interface."""
    if not isinstance(pointer, str) or not pointer.startswith(('/curriculum/', '/tasks/')):
        raise ValueError('Evidence measurement must name an existing fixed evaluation field')
    value = report
    for component in pointer.split('/')[1:]:
        key = component.replace('~1', '/').replace('~0', '~')
        value = value[int(key)] if isinstance(value, list) else value[key]
    return copy.deepcopy(value)


def review_evidence_action(cfg, evaluation):
    """Deliver frozen-deadline measurements before the next Agent decision."""
    from .feedback_escalation import EscalationPendingAction
    pending = cfg.get('_agent_diagnosis', {}).get('pending_evidence_action')
    if not pending:
        return None
    result = {'action_id': pending['action_id'], 'spec': copy.deepcopy(pending),
              'status': 'pending', 'review_completed': False}
    update, end = evaluation['update'], pending['review_after_update']
    if evaluation.get('descriptor_hash') != pending['reward_hash']:
        raise EscalationPendingAction('Evidence collection reward changed before its review', action=pending)
    if update < end:
        result['remaining_updates'] = end - update
        return result
    from .feedback_errors import FeedbackIntegrityError
    validated = cfg['_agent_diagnosis'].get('pending_evidence_evaluation')
    if (not validated or validated.get('update') != end
            or validated.get('context_id') != pending['context_id']
            or validated.get('descriptor_hash') != pending['reward_hash']):
        raise EscalationPendingAction('Evidence deadline has no valid consumed evaluation; its budget cannot extend', action=pending)
    filename = path(cfg['agent_runtime']['run_root'])/'evaluations'/f'update_{end:06d}'/'report.json'
    measured = evaluation if update == end else read(filename) if filename.exists() else None
    if not measured or measured.get('update') != end or measured.get('descriptor_hash') != pending['reward_hash']:
        raise EscalationPendingAction('Evidence deadline has no matching fixed evaluation; its budget cannot extend', action=pending)
    if digest(measured) != validated['report_hash']:
        raise FeedbackIntegrityError('Evidence deadline report differs from its consumed evaluation receipt')
    try:
        value = _measurement(measured, pending['measurement_path'])
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        raise EscalationPendingAction('The frozen evidence interface is unavailable at its deadline', action=pending) from exc
    result.update(status='measured', review_completed=True, measured_value=value,
        evaluation_update=end, evaluation_sha256=digest(measured),
        evaluation_receipt=copy.deepcopy(validated),
        review_delayed=update > end,
        measurement_cutoff_update=end, excluded_later_training_updates=max(0, update-end),
        availability_continuation='Later last-admitted-reward training is outside this evidence action; never substitute later measurements.',
        interpretation='The requested measurement is available; the Agent must review competing predictions. No automatic causal conclusion.')
    return result


def schedule_evidence_collection(cfg, destination, report, parent, evaluation):
    """Admit a bounded unchanged-reward measurement action; no trial is extended."""
    from .feedback_escalation import validate_collection_budget
    request = report['escalation_plan']['evidence_request']
    context = {**cfg['_feedback_escalation'], 'current_update': report['update'],
               'evaluation_every': cfg['eval_every']}
    validate_collection_budget(request, context)
    end = request['review_after_update']
    if end > cfg['updates'] or cfg['_agent_diagnosis'].get('final_budget'):
        raise ValueError('Evidence collection exceeds the remaining training budget')
    if request['task_id'] not in cfg['tasks']:
        raise ValueError('Evidence collection task differs from the current run')
    try:
        _measurement(evaluation, request['measurement_path'])
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        _block_escalation(cfg, destination, report, 'blocked_profile_validation',
            'Requested measurement is absent from the existing fixed evaluation interface: '+str(exc))
    old = cfg['_agent_diagnosis'].get('pending_evidence_action')
    if old:
        _block_escalation(cfg, destination, report, 'pending_evidence',
            'An evidence collection action already exists; review it without replacing its deadline')
    pending_trial = cfg['_agent_diagnosis'].get('pending_trial')
    if (pending_trial and not report.get('prior_trial_review_completed')
            and end > pending_trial['review_after_update']):
        _block_escalation(cfg, destination, report, 'pending_evidence',
            'Evidence collection cannot postpone the pending trial review deadline')
    action = {'schema': 'cadre.agent_evidence_action.v1', 'status': 'pending',
        'created_update': report['update'], 'review_after_update': end,
        'max_training_updates': request['max_training_updates'],
        'measurement_path': request['measurement_path'], 'task_id': request['task_id'],
        'reward_hash': digest(parent), 'context_id': cfg['_agent_diagnosis']['context_id'],
        'request_id': cfg['_agent_diagnosis']['request_id'],
        'escalation_level': report.get('escalation_level', 0),
        'plan': copy.deepcopy(report['escalation_plan']),
        'plan_sha256': digest(report['escalation_plan']),
        'max_collection_windows_per_context': 1,
        'availability_at_deadline': 'Defer unavailable feedback under F15 without extending the measurement cutoff or replacing deadline evidence.',
        'trial_review_after_update': pending_trial.get('review_after_update') if pending_trial else None}
    action['action_id'] = digest(action)
    write(Path(destination)/'evidence_collection.json', action, immutable=True)
    report.update(status='no_change', decision='collect_evidence', admission_status='not_requested',
        parent_descriptor_hash=digest(parent), descriptor_hash=digest(parent), trial_id=None,
        pending_evidence_action=action, training_may_continue=True)
    return report


def finish_round(cfg, destination, report, parent, reward, trajectories, histories, packet):
    if report.get('status') == 'multilevel_proposed':
        from .multilevel_feedback import admit
        return admit(cfg, destination, report, parent, reward, trajectories, histories, packet)
    destination = Path(destination)
    request = cfg["_agent_diagnosis"]
    update = report["update"]
    report.update(diagnosis_completed=True, diagnosis_request_id=request["request_id"],
        evidence_cutoff_update=max(h["report"]["update"] for h in histories),
        agent_profile=PROFILE, agent_context=str(destination/"agent_context.json"),
        agent_context_hash=cfg["_agent_context"]["context_hash"],
        online_learning_validated=False, activation_status="not_activated")
    if cfg.get("_feedback_escalation") is not None:
        report["feedback_escalation"] = cfg["_feedback_escalation"]
    report.update(review_previous(cfg, destination, update, histories, packet))
    evidence_review = cfg['_agent_context'].get('pending_evidence_review')
    if evidence_review:
        report['prior_evidence_review'] = copy.deepcopy(evidence_review)
    pending_status = report.get("escalation_status")
    if pending_status in ("pending_evidence", "blocked_profile_validation"):
        plan = report.get("escalation_plan")
        expected_action = {"pending_evidence": "request_specific_evidence",
                           "blocked_profile_validation": "request_profile_revision"}[pending_status]
        if not isinstance(plan, dict) or plan.get("action") != expected_action:
            raise ValueError("Pending escalation action is missing its typed plan")
        if pending_status == 'pending_evidence' and (plan.get('evidence_request') or {}).get('execution') == 'new_training':
            return schedule_evidence_collection(cfg, destination, report, parent, histories[-1]['report'])
        _block_escalation(cfg, destination, report, pending_status,
            "The requested evidence or profile validation has no completed execution receipt")
    if not request.get("allow_activation", False):
        report.update(status="no_change", decision="collect_evidence", admission_status="not_requested",
            reason="Diagnosis completed; scheduler forbids a new trial at this boundary")
        return report
    if report.get("status") != "accepted_for_trial":
        report.update(decision="keep", admission_status="not_requested")
        return report
    candidate = read(report["descriptors"])
    checks, implementation_error = [], None
    try:
        if report["parent_descriptor_hash"] != digest(parent) or report["descriptor_hash"] != digest(candidate):
            raise ValueError("Candidate/parent hash mismatch")
        checks.append({"name": "fixed_semantics_and_scope", **check_scope(parent, candidate, cfg["_agent_context"])})
        if report.get('level') == 4:
            from .course_reward import check_locality
            checks.append({'name': 'other_course_reward_preservation',
                **check_locality(parent, candidate, cfg['_agent_context']['current_course'])})
        check = execution_check(cfg, parent, candidate, reward, trajectories)
        checks.append({"name": "actual_learner_replay", **check})
        if check["status"] != "passed":
            report.update(status="insufficient_coverage", decision="collect_evidence", admission_status="insufficient_coverage")
        else:
            limits = cfg["_agent_context"]["trial_limits"]
            remaining = cfg["updates"]-update
            if remaining < limits["updates"]:
                raise ValueError("Insufficient remaining budget for the declared trial")
            evaluation = histories[-1]["report"]
            course = cfg.get("_curriculum_feedback") or {}
            report["trial_spec"] = {"schema": "cadre.agent_trial.v1", "activation_update": update,
                "review_after_update": update+limits["updates"], "max_updates": limits["updates"],
                "max_environment_steps": limits["environment_steps"],
                "fixed_target": course.get("target", "native_success"),
                "baseline_fixed_metrics": evaluation.get("curriculum"),
                "minimum_evaluation_episodes": cfg["curriculum"]["min_evaluation_episodes"],
                "minimum_effect_delta": cfg["curriculum"].get("min_effect_delta", .1),
                "regression_delta": cfg["curriculum"].get("min_effect_delta", .1),
                "predictions": report.get("expected_outcomes"),
                "stop_rules": ["non-finite learner signals abort training", "course/reset change ends same-context attribution", "budget expiry requires review before another trial"],
                "rollback": limits["rollback"], "evidence_design": "observational repeated-reset evaluation"}
            declared = (report.get("escalation_plan") or {}).get("trial")
            if declared is not None:
                report["trial_spec"]["declared_primary_criterion"] = copy.deepcopy(declared)
            report.update(decision="propose_reward_patch", admission_status="trial_permitted",
                execution_checked=True, offline_validation_performed=True,
                validation_scope=PROFILE, trial_status="checked_not_activated")
    except (ValueError, KeyError, TypeError, RuntimeError) as exc:
        checks.append({"name": "admission", "status": "failed", "error": str(exc)})
        report.update(status="rejected_agent_admission", decision="keep", admission_status="rejected", reason=str(exc))
        implementation_error = confirmed_candidate_defect(exc, cfg, report, parent)
    receipt = {"schema": "cadre.agent_admission.v1", "profile": PROFILE,
        "update": update, "request_id": request["request_id"], "context_hash": report["agent_context_hash"],
        "parent_hash": digest(parent), "candidate_hash": digest(candidate),
        "status": report["admission_status"], "checks": checks, "trial_spec": report.get("trial_spec"),
        "candidate_ref": file_ref(report["descriptors"]), "online_learning_validated": False}
    write(destination/"admission_receipt.json", receipt, immutable=True)
    report.update(admission_receipt=str(destination/"admission_receipt.json"), admission_receipt_hash=digest(receipt))
    if implementation_error:
        from .feedback_errors import record_candidate_incident
        report['diagnosis_completed'] = False
        incident = record_candidate_incident(cfg, path(cfg['agent_runtime']['run_root']),
            update, report.get('descriptors', str(destination)), implementation_error)
        report['maintenance_incident'] = incident
        write(destination/'failed_admission_report.json', report, immutable=True)
        raise implementation_error
    if (cfg.get("_feedback_escalation", {}).get("active")
            and report.get("escalation_status") == "structural_trial_proposed"
            and report.get("admission_status") != "trial_permitted"):
        _block_escalation(cfg, destination, report, "admission_failed",
            "The structural proposal failed admission; repair the candidate or obtain the missing execution evidence")
    return report


def verify_activation(cfg, output, update, report, current_descriptors):
    if report.get("status") != "accepted_for_trial" or report.get("admission_status") != "trial_permitted":
        raise ValueError("No agent activation permission")
    request = cfg.get("_agent_diagnosis", {})
    if not request.get("allow_activation") or request.get("request_id") != report.get("diagnosis_request_id"):
        raise ValueError("Stale or blocked diagnosis request")
    pending = request.get("pending_trial")
    if pending and pending.get("status") == "pending" and not (report.get("prior_trial_review_completed") and report.get("prior_trial_id") == pending["trial_id"]):
        raise ValueError("Previous trial has not been reviewed")
    receipt = read(report["admission_receipt"])
    context = read(report["agent_context"])
    if context["diagnosis_request"] != request or context["method_id"] != cfg["agent_runtime"].get("method_id"):
        raise ValueError("Activation request/context changed")
    copy_context = {k:v for k,v in context.items() if k != "context_hash"}
    if digest(copy_context) != context["context_hash"] or context["context_hash"] != report["agent_context_hash"]:
        raise ValueError("Frozen context changed")
    for ref in [*context["rules"].values(), *context.get("executor_sources", [])]:
        if file_ref(ref["path"])["sha256"] != ref["sha256"]:
            raise ValueError("Frozen rule file changed or executor source changed")
    candidate = read(report["descriptors"])
    if (digest(receipt) != report["admission_receipt_hash"] or receipt["status"] != "trial_permitted"
            or receipt["update"] != update or receipt["request_id"] != request["request_id"]
            or receipt["context_hash"] != context["context_hash"]
            or receipt["parent_hash"] != digest(current_descriptors)
            or receipt["candidate_hash"] != digest(candidate)
            or receipt["trial_spec"] != report["trial_spec"]):
        raise ValueError("Activation receipt, parent, candidate or trial changed")
    if file_ref(report["descriptors"]) != receipt["candidate_ref"]:
        raise ValueError("Candidate file changed")
    check_scope(current_descriptors, candidate, context)
    if report.get('level') == 4:
        from .course_reward import check_locality
        if not any(c.get('name') == 'other_course_reward_preservation' and c.get('status') == 'passed'
                   for c in receipt['checks']):
            raise ValueError('Course redesign lacks independent other-course preservation admission')
        check_locality(current_descriptors, candidate, context['current_course'])
    return candidate


def diagnosis_only_report(cfg, destination, descriptors, packet):
    return {"update": max(h["update"] for h in packet["learning_history"]), "status": "no_change",
        "decision": "collect_evidence", "parent_descriptor_hash": digest(descriptors),
        "descriptor_hash": digest(descriptors), "trial_id": None, "trial_status": "not_requested",
        "reason": "Pending trial or final budget boundary: diagnosis only, no stacked reward trial",
        "offline_validation_performed": False, "execution_checked": False, "online_learning_validated": False}


def export_trace(cfg, destination):
    """Optional presentation cannot block decisions or mask their exceptions.

    Admission, evidence integrity and required memory are checked by their
    owners outside this boundary. This exporter writes only derived views.
    """
    import sys
    import traceback
    destination = Path(destination).absolute()
    if destination.resolve() != destination:
        raise ValueError('Trace export directory cannot use symlinks')
    if not destination.exists():
        return
    receipt = {'schema': 'cadre.presentation_export.v1', 'source': str(destination),
        'updated_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'affects_admission': False, 'affects_activation': False}
    try:
        exported = _export_trace(cfg, destination)
        receipt['status'] = 'completed' if exported else 'not_ready'
        write(destination/'trace_export_status.json', receipt)
    except Exception as exc:
        receipt.update(status='failed', error_type=type(exc).__name__, error=str(exc),
            traceback=traceback.format_exc(), recovery='regenerate_derived_views_only')
        # Even a failed error-receipt write must not replace the actual feedback
        # outcome. The stderr warning remains observable to the supervisor.
        try:
            write(destination/'trace_export_failures'/(digest(receipt)+'.json'), receipt, immutable=True)
            write(destination/'trace_export_status.json', receipt)
        except Exception as record_error:
            receipt['receipt_error'] = str(record_error)
        print('Optional feedback presentation failed: '+json.dumps(receipt, ensure_ascii=False),
              file=sys.stderr, flush=True)
    return receipt


def _export_trace(cfg, destination):
    """Export only saved observations; provider events do not invent tool steps."""
    import fcntl
    destination = Path(destination)
    if not destination.exists():
        return
    steps = []
    for load_file in sorted(destination.rglob("skill_loads/*.json")):
        load = read(load_file)
        steps.append({"step_id": "skill-"+digest(str(load_file.relative_to(destination)))[:16],
            "parent_step_id": None, "layer": "framework", "kind": "skill.load",
            "name": load["stage"], "status": "loaded", "duration_ms": None,
            "started_at": None, "ended_at": None, "artifact_refs": [str(load_file)]})
    timing_path = destination/"phase_timings.json"
    if timing_path.exists():
        for index, value in enumerate(read(timing_path).get("phases", [])):
            steps.append({"step_id": f"phase-{index}", "parent_step_id": None, "layer": "framework",
                "kind": "framework.phase", "name": value["phase"], "status": value["status"],
                "duration_ms": value.get("wall_seconds", 0)*1000 if "wall_seconds" in value else None,
                "started_at": None, "ended_at": None, "artifact_refs": [str(timing_path)]})
    for timing in sorted(destination.rglob("attempt_*/timing.json")):
        if timing.is_symlink():
            continue
        value = read(timing); folder = timing.parent
        sid = "invoke-"+digest(str(folder.relative_to(destination)))[:16]
        usage = value.get("provider_usage", [])
        def total(key):
            return sum(v[key] for v in usage) if usage and all(type(v.get(key)) is int for v in usage) else None
        steps.append({"step_id": sid, "parent_step_id": None, "layer": "agent", "kind": "agent.invoke",
            "name": str(folder.relative_to(destination)), "status": value.get("status", "unknown"),
            "duration_ms": value.get("wall_seconds", 0)*1000 if "wall_seconds" in value else None,
            "started_at": value.get("started_at"), "ended_at": value.get("ended_at"),
            "usage": {"input_tokens": total("input_tokens"), "cached_input_tokens": total("cached_input_tokens"),
                "output_tokens": total("output_tokens"), "reasoning_output_tokens": None, "billing_amount": None},
            "image_count": value.get("image_count"), "artifact_refs": [str(timing), str(folder/"prompt.txt"), str(folder/"stdout.jsonl")]})
        raw = folder/"stdout.jsonl"
        if raw.exists():
            for index, line in enumerate(raw.read_text().splitlines()):
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    event = {"type": "unparsed_provider_output"}
                steps.append({"step_id": f"{sid}-event-{index}", "parent_step_id": sid, "layer": "provider",
                    "kind": "provider.event", "name": event.get("type", "unknown"), "status": "observed",
                    "source_sequence": index, "duration_ms": None, "started_at": None, "ended_at": None,
                    "artifact_refs": [str(raw)+f":{index+1}"], "raw_event_type": event.get("type"),
                    "private_reasoning": "not_exported; raw provider artifact retained"})
    if not steps:
        return
    context = read(destination/"agent_context.json") if (destination/"agent_context.json").exists() else cfg.get("_agent_context", {})
    trace = {"schema_version": "cadre.agent_steps.v1", "origin": "observed",
        "session_id": str(destination), "title": "Observed feedback round",
        "scope": "Framework timings and actual provider artifacts for this feedback round; not a complete IDE trace or private reasoning export.",
        "coverage": {"unknown_timestamps": "null", "usage_accounting": "agent.invoke only; provider children never added twice",
            "tool_discovery": "not inferred", "memory": "current new run only"}, "steps": steps,
        "versions": {"profile": PROFILE, "context_hash": context.get("context_hash")}}
    if (destination/"report.json").exists():
        report = read(destination/"report.json")
        trace["candidate"] = {k: report.get(k) for k in ("status", "admission_status", "admission_receipt", "trial_spec", "activation_status", "online_learning_validated")}
    from .feedback_summary import build as build_summary
    trace['feedback_summary'] = build_summary(destination)
    write(destination/"agent_steps.json", trace)
    journal = destination/"events.jsonl"
    with (destination/".events.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        seen = {json.loads(l)["event_id"] for l in journal.read_text().splitlines()} if journal.exists() else set()
        with journal.open("a") as stream:
            for step in steps:
                key = digest(step)
                if key not in seen:
                    stream.write(json.dumps({"event_id": key, "observation": step}, ensure_ascii=False)+"\n")
    renderer = cfg.get("agent_runtime", {}).get("trace_renderer_path")
    if renderer:
        spec = importlib.util.spec_from_file_location("agent_offline_viewer", path(renderer))
        module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        module.validate(trace)
        (destination/"agent_steps.html").write_text(module.render(trace, "agent_steps.json"))
    return True


def _ranges(steps):
    """Inclusive intervals, preserving exact control-step membership."""
    result = []
    for step in sorted(set(steps)):
        if result and step == result[-1][1]+1:
            result[-1][1] = step
        else:
            result.append([step, step])
    return result


class EvidenceFitError(ValueError):
    """Not even one evidence window fits the request budget at this evidence form."""


# Evidence forms, fullest first: every checkpoint of the window with its per-episode outcomes and every course.
FULL_EVIDENCE = {"checkpoints": None, "episodes": True, "courses": "all"}
# Fewest checkpoints kept before per-episode outcomes and other courses are removed.
MIN_REDUCED_CHECKPOINTS = 3


def evidence_reductions(count):
    """Smaller forms in a fixed order: fewer checkpoints (most recent kept), then fixed-evaluation
    aggregates without per-episode outcomes, then only the current and previous course, then fewer
    checkpoints again down to one."""
    floor = min(count, MIN_REDUCED_CHECKPOINTS)
    for kept in range(count-1, floor-1, -1):
        yield {"checkpoints": kept, "episodes": True, "courses": "all"}
    yield {"checkpoints": floor, "episodes": False, "courses": "all"}
    yield {"checkpoints": floor, "episodes": False, "courses": "current_and_previous"}
    for kept in range(floor-1, 0, -1):
        yield {"checkpoints": kept, "episodes": False, "courses": "current_and_previous"}


def describe_reduction(reduction, count):
    kept = count if reduction["checkpoints"] is None else reduction["checkpoints"]
    return {"checkpoints_supplied": kept, "checkpoints_in_window": count,
            "omitted": [text for text, applies in (
                (f"the {count-kept} earliest checkpoints of the window", kept < count),
                ("per-episode outcomes of the fixed evaluations (aggregate counts and rates remain)", not reduction["episodes"]),
                ("fixed-evaluation metrics of courses other than the current and previous course",
                 reduction["courses"] != "all")) if applies],
            "reason": "The complete evidence exceeds the request budget; omitted parts remain archived."}


def reduce_fixed_metrics(curriculum, reduction):
    if curriculum is None or (reduction["episodes"] and reduction["courses"] == "all"):
        return curriculum
    value = copy.deepcopy(curriculum)
    keep = None
    if reduction["courses"] != "all":
        keep = {value.get("target"), *(value.get("prior_targets") or [])[-1:], "native_success"}
    for cohort in ("tasks", "original_tasks"):
        for task in value.get(cohort) or []:
            if not reduction["episodes"]:
                task.pop("episodes", None)
            if keep is None:
                continue
            for field in ("success_counts", "success_rates", "event_counts", "conditional_event_rates"):
                if isinstance(task.get(field), dict):
                    task[field] = {k: v for k, v in task[field].items() if k in keep}
            signals = (task.get("population_statistics") or {}).get("signals")
            if isinstance(signals, dict):
                task["population_statistics"]["signals"] = {k: v for k, v in signals.items()
                                                            if k.split("/", 1)[-1] in keep}
    return value


def prepare_reviews(cfg, destination, descriptors, trajectories, before, episodes, histories, memory, *, preview_only=False):
    """Bounded summaries + explicit reads; no claim of complete numeric viewing."""
    from . import temporal_evidence as temporal
    from .bounded_evidence import TaskReader, PROMPT, summarize, event_positions
    from cadre.rewards.program import identity_program
    from . import trial_evidence
    trial_bundle = trial_evidence.load(cfg, destination, descriptors)
    if trial_bundle:
        trajectories.update(trial_bundle['trajectories'])
        before.update(trial_bundle['before'])

    class AgentReader(TaskReader):
        # Reuse the archive-read and criterion/provenance validators.
        def __init__(self, descriptor, folder, reduction=FULL_EVIDENCE):
            self.cfg, self.folder, self.descriptor = cfg, Path(folder), descriptor
            self.reduction = reduction
            used = histories if reduction['checkpoints'] is None else histories[-reduction['checkpoints']:]
            limits = context_limits(cfg)
            budget = limits["text_token_budget"]
            self.options = {"text_token_budget": budget,
                "initial_text_token_budget": min(budget, limits.get("initial_text_token_budget", INITIAL_TEXT_BUDGET)),
                "max_rounds": 4, "window_steps": 11, "max_windows_per_round": 3,
                "max_detail_reads_per_round": 4, "initial_windows": 15, "task_workers": 1}
            self.folder.mkdir(parents=True, exist_ok=True)
            self.trajectories, self.before = trajectories, before
            task = descriptor["task_id"]
            self.videos = {h["report"]["update"]: next(v for v in h["manifest"]["videos"] if v["task_id"] == task)
                for h in used}
            self.memory = temporal.compact_task_memory(memory, task, descriptor)
            self.prior = temporal.prior_issues_for_task(self.memory)
            self.prior_feedback = memory_context(cfg, [task])
            if self.prior_feedback is not None:
                memory_delivery(cfg, {"task_id":task, "prior_feedback":self.prior_feedback})
                self.prior = prior_feedback_issues(self.prior, self.prior_feedback[task], descriptor)
            self.programs = {s["id"]: s["constraint"].get("program", identity_program()) for s in descriptor["stages"]}
            self.evidence, self.windows, self.expansions, self.read_log, self.statuses = {}, {}, [], [], []
            self.evidence_programs = {}
            self.trial_sources = {}
            if trial_bundle:
                self.trial_sources = trial_bundle['receipt']['sources']
                for window, records in trial_bundle['windows']:
                    if window['task_id'] != task: continue
                    self.windows[window['window_id']] = window
                    self.evidence.update({r['evidence_ref']:r for r in records})
                    programs = self.trial_sources[window['source_id']]['programs'][task]
                    self.evidence_programs.update({r['evidence_ref']:programs for r in records})
            self.history, self.events, self.signals, self.event_runs, self.opportunities = [], {}, {}, {}, {}
            self.fixed_metrics = {}
            for h in used:
                update = h["report"]["update"]; video = self.videos[update]; rows = trajectories[video["trajectory"]]
                evaluation = next(t for t in h["report"]["tasks"] if t["task_id"] == task)
                self.history.append(summarize(rows, before, descriptor, evaluation))
                self.events[update] = event_positions(rows, before, descriptor)
                self.signals[update] = learner_signal_evidence(cfg, descriptor, rows)
                self.opportunities[update] = temporal.stage_opportunities(rows, before, descriptor)
                self.fixed_metrics[update] = reduce_fixed_metrics(h["report"].get("curriculum"), reduction)
                runs = {}
                for stage in descriptor["stages"]:
                    sid = stage["id"]
                    keys = stage["constraint"].get("program", {}).get("diagnostics", {})
                    for name in sorted(k for k in keys if k.startswith("event_")):
                        values = [before[r["evidence_ref"]]["stages"][sid]["program_diagnostics"]["diagnostics"][name] for r in rows[1:]]
                        true_steps = [r["control_step"] for r, v in zip(rows[1:], values) if v is True]
                        runs[sid+"."+name] = {"true_step_ranges": _ranges(true_steps), "true_steps": len(true_steps),
                            "false_steps": sum(v is False for v in values), "unknown_steps": sum(type(v) is not bool for v in values)}
                self.event_runs[update] = runs
            self.archive = {"schema": "cadre.agent_context_archive.v1", "descriptor": descriptor,
                "programs": self.programs, "event_index": {str(u): v for u, v in self.events.items()},
                "independent_success": used[-1]["report"].get("native_success_contracts", {}).get(task),
                "case_memory": self.memory, "prior_issues": self.prior,
                "sources": [{"update": u, "trajectory": v["trajectory"], "video": v["path"]} for u,v in self.videos.items()],
                "history_manifest_hashes": [digest(h["manifest"]) for h in used],
                "evidence_reduction": reduction}
            if self.prior_feedback is not None:
                self.archive["prior_feedback"] = self.prior_feedback
            if self.trial_sources:
                self.archive['post_trial_sources'] = self.trial_sources
            self.archive_hash = digest(self.archive)
            write(self.folder/"archive_index.json", self.archive, immutable=True)
            write(self.folder/"learner_signal_archive.json", self.signals, immutable=True)
            self.round_index, self.continuation, self.previous_packet = 0, None, None
            self.initializing = True
            self.initialize_windows()
            self.initializing = False

        def schema(self):
            schema = super().schema()
            schema["properties"]["details"]["items"]["properties"]["source"]["enum"].append("learner")
            if self.trial_sources:
                schema['properties']['details']['items']['properties']['source']['enum'].append('trial')
            schema["properties"]["diagnosis"]["anyOf"][0]["properties"]["physical_probes"]["maxItems"] = 0
            return schema

        def signal_summary(self, update):
            signals = self.signals[update]
            rows = signals["transitions"]
            result = {key: signals[key] for key in ("scope", "course_index", "excluded_tail_steps")}
            result["recorded_prefix_steps"] = len(rows)
            credit_names = tuple(rows[0]["credits"]) if rows else CREDITS
            for name in ("learner_reward", "potential", *credit_names):
                pairs = [(r["control_step"], r["credits"].get(name) if name in credit_names else r.get(name)) for r in rows]
                pairs = [(step, value) for step, value in pairs if type(value) in (int, float)]
                if pairs:
                    low, high = min(pairs, key=lambda x:x[1]), max(pairs, key=lambda x:x[1])
                    result[name] = {"minimum": low[1], "minimum_step": low[0], "maximum": high[1], "maximum_step": high[0],
                        "mean": sum(v for _,v in pairs)/len(pairs), "first": pairs[0][1], "last": pairs[-1][1]}
            return result

        def coverage(self):
            coverage = {"protocol": "agent_bounded_context_v1", "summary_only_for_all_checkpoints": True,
                "full_video_claimed_viewed": False,
                "delivered_state_fields": ["action", "native_success", "gripper.position/aperture", "robot.arm_joint_speed_max", "body.position", "bilateral contact", "joints", "stage score/complete/valid/dependency/hold/phase"],
                "other_state_fields": "Unread unless explicitly listed in expanded_sections; exact source states remain archived for independent replay.",
                "checkpoints": [{"update": update, "total_steps": video["frames"],
                    "read_step_ranges": _ranges(step for w in self.windows.values() if w["update"] == update for step in w["control_steps"]),
                    "unread_step_ranges": _ranges(set(range(1,video["frames"]+1)) - {step for w in self.windows.values() if w["update"] == update for step in w["control_steps"]})}
                    for update,video in self.videos.items()],
                "expanded_sections": [{k:v for k,v in e.items() if k != "value"} for e in self.expansions],
                "archive_index": {"path": str(self.folder/"archive_index.json"), "sha256": self.archive_hash},
                "read_rounds": self.options["max_rounds"], "maximum_images": 24,
                "physical_probes_executed": 0}
            if self.prior_feedback is not None:
                coverage["memory_delivery"] = memory_delivery(cfg,
                    {"task_id":self.descriptor["task_id"], "prior_feedback":self.prior_feedback})
            if self.trial_sources:
                coverage['post_trial_evidence'] = {'policy_id':trial_evidence.POLICY,
                    'sources':[{k:v for k,v in s.items() if k!='programs'} for s in self.trial_sources.values()],
                    'required_sources_delivered':sorted(self.trial_sources),
                    'window_ids':[k for k,w in self.windows.items() if w.get('evidence_role')=='post_trial']}
            return coverage

        def packet(self, round_index=0):
            packet = super().packet(round_index)
            packet["reading_protocol"] = "agent_bounded_context_v1"
            if cfg.get("_feedback_escalation") is not None:
                packet["feedback_escalation"] = copy.deepcopy(cfg["_feedback_escalation"])
            if self.prior_feedback is not None:
                packet["prior_feedback"] = self.prior_feedback
                packet["memory_delivery"] = memory_delivery(cfg, packet)
                packet["prior_issues"] = [{k:p[k] for k in ("case_id", "stage_id", "template_id",
                    "selected_at_update", "feedback_update", "prior_kind", "memory_record_id", "prior_criterion_delivery") if k in p}
                    for p in self.prior]
                packet["prior_criteria_access"] = "Completed-feedback criteria are supplied in prior_feedback, including keep decisions without a trial. Earlier trial criteria not present there still require memory/prior_issues reads. Review every listed case against current supplied windows; do not infer a trial from a keep case."
            packet["coverage"] = self.coverage()
            if self.reduction != FULL_EVIDENCE:
                packet["evidence_reduction"] = describe_reduction(self.reduction, len(histories))
            packet["current_event_runs"] = {str(u):v for u,v in self.event_runs.items()}
            packet["stage_opportunities"] = {str(u):v for u,v in self.opportunities.items()}
            packet["fixed_curriculum_metrics"] = {str(u):v for u,v in self.fixed_metrics.items()}
            packet["learner_signal_summaries"] = {str(u):self.signal_summary(u) for u in self.videos}
            packet["additional_read_sources"] = "source=learner,id=checkpoint update,pointer=JSON pointer reads exact actual-wrapper replay signals. Every requested read is framework executed and budget checked. Initial windows are deterministic anchors, not diagnoses."
            for window in packet["windows"]:
                update = window["update"]
                full = self.windows[window['window_id']]
                if full.get('evidence_role') == 'post_trial':
                    window.update(evidence_role='post_trial',source_id=full['source_id'],descriptor_hash=full['descriptor_hash'])
                    window['states'] = temporal.pack_evidence([trial_evidence.prompt_state(self.evidence[r]) for r in full['evidence_refs']])
                else:
                    window["learner_signals"] = [r for r in self.signals[update]["transitions"] if window["start_step"] <= r["control_step"] <= window["end_step"]]
            if self.trial_sources:
                packet['post_trial_evidence_contract'] = ('Post-trial windows are actual observations from distinct tested rewards/policies. '
                    'They are not the restored learning-origin policy or one longitudinal policy timeline. '
                    'Compare predictions with these outcomes; checkpoint_updates remains the parent-policy history. '
                    'Use source=trial,id=source_id,pointer=/programs/STAGE_ID for that branch program; '
                    'source=window reads exact archived measurements. Cite supplied trial window IDs for post-trial cases.')
            return packet

        def update(self, packet):
            """What changed since the previous round's packet, appended to its exact request."""
            previous = self.previous_packet
            appended, replaced = {}, {}
            for key, value in packet.items():
                old = previous.get(key)
                if key in ("windows", "expanded_sections") and isinstance(old, list) and value[:len(old)] == old:
                    if len(value) > len(old):
                        appended[key] = value[len(old):]
                elif value != old:
                    replaced[key] = value
            removed = sorted(set(previous) - set(packet))
            return {"read_round": self.round_index, "appended": appended, "replaced": replaced,
                    **({"removed": removed} if removed else {})}

        def measure(self, packet, schema):
            if self.continuation is None:
                return temporal.measure_agent_request(cfg, PROMPT, packet, schema)
            from .bounded_evidence import measure_request
            text = temporal.continuation_request(self.continuation, self.round_index,
                                                 temporal.table_transport(self.update(packet)))
            return {**measure_request(text, schema), "continued_request": True}

        def fits(self):
            if len(self.windows) > 24:
                return False
            try:
                packet, schema = self.packet(self.round_index), self.schema()
            except MemoryContextBudgetError:
                return False
            measurement = self.measure(packet, schema)
            limit = self.options["initial_text_token_budget"] if self.initializing else self.options["text_token_budget"]
            return measurement["text_tokens"] <= limit-2048 and measurement["text_characters"] <= 1048576-16384

        def initialize_windows(self):
            # Cover every checkpoint before allocating extra event/extremum reads.
            anchors = [(u, center, reason) for u,v in self.videos.items()
                for center,reason in ((1,"episode start"),(v["frames"],"episode terminal window"))]
            for update in reversed(list(self.videos)):
                transition = [r[0] for event in self.event_runs[update].values() for r in event["true_step_ranges"]]
                signal = self.signal_summary(update).get("learner_reward", {})
                anchors.extend((update, center, reason) for center,reason in (
                    (min(transition) if transition else 1, "earliest current-event true run, or start when none"),
                    (signal.get("minimum_step",1), "minimum actual learner replay reward"),
                    (signal.get("maximum_step",1), "maximum actual learner replay reward")))
            for update, center, reason in anchors:
                last = self.videos[update]["frames"]
                width = min(7,last); start = min(max(1,center-width//2), last-width+1)
                wid, supplied = self.add_window(update,start,start+width-1,"Deterministic anchor: "+reason)
                self.read_log.append({"kind":"initial_window", "window_id":wid, "update":update,
                    "reason":reason, "status":"supplied" if supplied else "not_supplied_budget"})
            if not self.windows:
                raise EvidenceFitError("CADRE budget cannot fit any continuous evidence window")
            write(self.folder/"initial_read_manifest.json", self.coverage(), immutable=True)

        def resolve_detail(self, request):
            if request['source'] == 'trial':
                source = self.trial_sources[request['id']]
                value = {**source,'programs':source['programs'][self.descriptor['task_id']]}
                return temporal._pointer_value(value,request['pointer'])
            if request["source"] == "learner":
                return temporal._pointer_value(self.signals[int(request["id"])], request["pointer"])
            return super().resolve_detail(request)

        def validate_response(self, response):
            super().validate_response(response)
            if response['decision']=='finish' and self.trial_sources:
                cited = {wid for case in response['diagnosis']['cases']+response['diagnosis']['prior_issue_reviews']
                         for wid in case['window_ids']}
                reviewed = {self.windows[wid]['source_id'] for wid in cited
                            if self.windows[wid].get('evidence_role')=='post_trial'}
                if reviewed != set(self.trial_sources):
                    raise ValueError('Diagnosis must cite supplied post-trial windows from every tested branch: '
                                     +str(sorted(set(self.trial_sources)-reviewed)))

        def covers(self, source, ident, pointer):
            if source == "memory" and ident == "prior_issues" and self.prior_feedback is not None:
                try:
                    index = int(pointer.removeprefix("/"))
                    issue = self.prior[index] if index >= 0 else {}
                except (ValueError, IndexError):
                    issue = {}
                context = self.prior_feedback[self.descriptor["task_id"]]
                if prior_criterion_is_delivered(issue, context):
                    return True  # The original criterion was delivered in the mandatory first packet.
            return super().covers(source, ident, pointer)

        def run(self):
            metrics = []
            for round_index in range(self.options["max_rounds"]):
                self.round_index = round_index
                packet, schema = self.packet(round_index), self.schema()
                measured = self.measure(packet, schema)
                if measured["text_tokens"] > self.options["text_token_budget"]:
                    raise FeedbackUnavailableError("CADRE reader exceeds exact transported text budget", kind='request_capacity')
                metrics.append({"round":round_index, **measured, "image_count":len(self.windows)})
                write(self.folder/"request_metrics.json", metrics)
                if preview_only:
                    write(self.folder/"preview_packet.json", packet)
                    write(self.folder/"preview_schema.json", schema)
                    return {"task_id":self.descriptor["task_id"], "preview_only":True,
                        **measured, "image_count":len(self.windows), "coverage":self.coverage()}
                folder = self.folder/f"read_{round_index:02d}"
                write(folder/"read_coverage.json", self.coverage(), immutable=True)
                images = [w["image_path"] for w in self.windows.values()]
                if self.continuation is None:
                    response = temporal.call_agent(cfg, folder, PROMPT, packet, schema, images,
                        self.validate_response, provider_cwd=self.folder)
                else:
                    delivered = len(self.continuation["images"])
                    if images[:delivered] != self.continuation["images"]:
                        raise ValueError("Earlier evidence windows changed between read rounds")
                    response = temporal.call_agent(cfg, folder, PROMPT, self.update(packet), schema,
                        images[delivered:], self.validate_response,
                        continuation={**self.continuation, "round": round_index}, provider_cwd=self.folder)
                # The packet shares lists with the reader state that process_reads extends.
                self.previous_packet = copy.deepcopy(packet)
                # The provider transport records the exact request it sent; later
                # rounds append to it. Without that record the next round sends the full packet.
                state = folder/"request_state.json"
                self.continuation = read(state) if state.is_file() else None
                self.validate_response(response)
                if response["decision"] == "finish":
                    diagnosis = self.canonical_diagnosis(response["diagnosis"])
                    break
                if round_index == self.options["max_rounds"]-1:
                    write(self.folder/"budget_exhausted.json", {"status":"no_final_diagnosis", "response":response})
                    raise FeedbackUnavailableError("CADRE evidence reading budget exhausted; no revision generated",
                                                   kind='evidence_read_budget_exhausted')
                self.process_reads(response)
            coverage = {**self.coverage(), "task_id":self.descriptor["task_id"],
                "reading_protocol":"agent_bounded_context_v1", "checkpoint_updates":list(self.videos),
                "unique_exact_states":len(self.evidence), "windows":list(self.windows.values()),
                "summarized_recorded_steps":sum(h["recorded_steps"] for h in self.history),
                "request_metrics":metrics, "evidence_requests":self.read_log}
            review = {"task_id":self.descriptor["task_id"], "diagnosis":diagnosis,
                "coverage":coverage, "probe_requests":[], "evidence_requests":self.read_log}
            write(self.folder/"coverage.json", coverage)
            write(self.folder/"structured_review.json", review)
            return review,self.evidence,list(self.windows.values()),coverage

    def fitted_reader(descriptor, folder):
        """The fullest evidence form that fits the request budget; the choice is kept for resumption."""
        choice = folder.parent/(folder.name+"_evidence_reduction.json")
        if choice.exists():
            return AgentReader(descriptor, folder, read(choice)["reduction"])
        try:
            return AgentReader(descriptor, folder)
        except EvidenceFitError:
            shutil.rmtree(folder, ignore_errors=True)
        for reduction in evidence_reductions(len(histories)):
            with tempfile.TemporaryDirectory() as probe:
                try:
                    AgentReader(descriptor, Path(probe)/folder.name, reduction)
                except EvidenceFitError:
                    continue
            write(choice, {"reduction": reduction, "description": describe_reduction(reduction, len(histories))},
                  immutable=True)
            return AgentReader(descriptor, folder, reduction)
        from .feedback_errors import FeedbackCapacityError
        raise FeedbackCapacityError("Even the smallest evidence form exceeds the request budget")

    reviews, evidence, images, coverages = [], {}, [], []
    for index, descriptor in enumerate(descriptors.values()):
        reader = fitted_reader(descriptor, Path(destination)/"temporal_reviews"/f"task_{index:03d}")
        if preview_only:
            reviews.append(reader.run())
            continue
        review, records, visual, coverage = reader.run()
        reviews.append(review); evidence.update(records); images.extend(visual); coverages.append(coverage)
    if preview_only:
        write(Path(destination)/"context_preview.json", reviews)
        return reviews
    write(Path(destination)/"temporal_review.json", {"diagnosis_mode":"structured_v1", "reading_protocol":"agent_bounded_context_v1", "reviews":reviews})
    return reviews,evidence,images,coverages
