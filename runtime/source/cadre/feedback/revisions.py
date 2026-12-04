"""Validate declarative proposals and materialize immutable candidate bundles.

Candidates are reviewable experiment inputs, not accepted improvements. This
version supports shared numerical settings and existing descriptor binding/
constraint fields. Executable operator patches require a future explicit API.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import re
import shutil
import tempfile

import jsonschema

from ..rewards.constraints import OPERATORS
from ..tasks import ROOT, content_hash, project_path, read_json, resolve_output
from .diagnose import _check_scope


SHARED_PARAMETERS = {
    "potential_weight", "stage_bonus_total", "task_bonus", "stable_steps",
    "position_scale_m", "position_tolerance_m", "joint_tolerance_fraction",
    "aperture_release_fraction", "release_opening_delta_fraction",
    "active_joint_min_fraction", "support_normal_min_z", "lift_height_fraction",
    "lift_height_floor_m", "settled_speed_m_s", "region_margin_fraction",
    "direction_separation_fraction",
}
FRACTIONS = {key for key in SHARED_PARAMETERS if key.endswith("_fraction")}
DISALLOWED_DESCRIPTOR_KEYS = SHARED_PARAMETERS | {
    "weight", "weights", "reward_weights", "reward_code", "reward_config",
    "gamma", "true_terminal_potential", "task_bonus", "stage_bonus",
}


def _finite(value):
    if isinstance(value, dict):
        for item in value.values():
            _finite(item)
    elif isinstance(value, list):
        for item in value:
            _finite(item)
    elif isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Non-finite proposal value")


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False,
                               default=_json_scalar) + "\n", encoding="utf-8")


def _json_scalar(value):
    """Physical replay can produce numpy scalar booleans; retain JSON types."""
    import numpy as np
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f'Unsupported evidence type: {type(value).__name__}')


def _shared_config(base, patch, version):
    if not isinstance(patch, dict) or not set(patch) <= SHARED_PARAMETERS:
        raise ValueError("Revision supports only whitelisted shared reward parameters; gamma/evaluator fields are frozen")
    result = copy.deepcopy(base)
    for key, value in patch.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"Invalid shared numerical parameter: {key}")
        if key == "stable_steps":
            if not isinstance(value, int) or value < 1:
                raise ValueError("stable_steps must be a positive integer")
        elif key in FRACTIONS:
            if not 0 <= value <= 1:
                raise ValueError(f"Fraction outside [0,1]: {key}")
        elif key == "support_normal_min_z":
            if not -1 <= value <= 1:
                raise ValueError("support_normal_min_z outside [-1,1]")
        elif value < 0 or (key in {"position_scale_m", "lift_height_floor_m"} and value == 0):
            raise ValueError(f"Invalid nonnegative scale: {key}")
        result[key] = value
    result["version"] = version
    return result


def _changed_paths(base, revised, prefix=()):
    if isinstance(base, dict) and isinstance(revised, dict):
        if set(base) != set(revised):
            raise ValueError("Descriptor revisions may not add or remove fields")
        return [path for key in base for path in _changed_paths(base[key], revised[key], prefix + (key,))]
    if isinstance(base, list) and isinstance(revised, list):
        if len(base) != len(revised):
            return [prefix]
        return [path for i, (before, after) in enumerate(zip(base, revised)) for path in _changed_paths(before, after, prefix + (i,))]
    return [] if base == revised else [prefix]


def _binding_or_constraint(path):
    if len(path) >= 3 and path[0] == "bindings" and path[2] in {"instances", "candidates"}:
        return True
    if len(path) >= 4 and path[0] == "stages" and isinstance(path[1], int) and path[2] == "constraint":
        return True
    return len(path) >= 3 and path[0] == "final_constraints" and isinstance(path[1], int)


def _validate_descriptor(descriptor):
    schema = read_json(Path(__file__).resolve().parents[1] / "configs/descriptor.schema.json")
    jsonschema.Draft202012Validator(schema).validate(descriptor)
    _finite(descriptor)
    if descriptor["status"] != "compiled":
        raise ValueError("Candidate descriptor must be compiled")
    if descriptor["provenance"]["goal_section_used"] or descriptor["provenance"]["obj_of_interest_used"]:
        raise ValueError("Excluded goal information used in descriptor")
    ids, seen = {s["id"] for s in descriptor["stages"]}, set()
    if len(ids) != len(descriptor["stages"]) or not ids or not descriptor["final_constraints"]:
        raise ValueError("Missing/duplicate stages or final constraints")
    for stage in descriptor["stages"]:
        if not set(stage["depends_on"]) <= seen:
            raise ValueError("Non-topological stage dependencies")
        seen.add(stage["id"])

    def no_parameters(value):
        if isinstance(value, dict):
            if set(value) & DISALLOWED_DESCRIPTOR_KEYS:
                raise ValueError("Per-task reward parameters or code are disallowed")
            for key, item in value.items():
                if key == "phase_contract":
                    from ..rewards.constraints import validate_phase_contract
                    validate_phase_contract(item, operator=value.get("operator"))
                    for contract_key, contract_value in item.items():
                        if contract_key in DISALLOWED_DESCRIPTOR_KEYS and contract_key not in CONTRACT_NUMERIC_BOUNDS:
                            raise ValueError("Reward parameters cannot be hidden inside a phase contract")
                        if contract_key not in CONTRACT_NUMERIC_BOUNDS:
                            no_parameters(contract_value)
                else:
                    no_parameters(item)
        elif isinstance(value, list):
            for item in value:
                no_parameters(item)

    no_parameters(descriptor)
    entities = descriptor["entities"]
    site_owners, joint_owners, joints = {}, {}, {}
    interaction_bodies = set(entities)
    for entity, metadata in entities.items():
        for site in metadata.get("sites", {}):
            if site in site_owners and site_owners[site] != entity:
                raise ValueError("Ambiguous recorded site ownership")
            site_owners[site] = entity
        for joint, geometry in metadata.get("joints", {}).items():
            if joint in joint_owners and joint_owners[joint] != entity:
                raise ValueError("Ambiguous recorded joint ownership")
            joint_owners[joint], joints[joint] = entity, geometry
            if geometry.get("body_name"):
                interaction_bodies.add(geometry["body_name"])
    for binding in descriptor["bindings"].values():
        if isinstance(binding, str):
            # The decomposition schema also allows a phrase bound directly to one entity ID (or the gripper).
            if binding != "gripper" and binding not in entities:
                raise ValueError("Binding references an unknown entity")
            continue
        for field in ("instances", "candidates"):
            if not set(binding.get(field, [])) <= set(entities):
                raise ValueError("Binding references an unknown entity")
    for constraint in [s["constraint"] for s in descriptor["stages"]] + descriptor["final_constraints"]:
        if constraint["operator"] not in OPERATORS or constraint["subject"] not in entities:
            raise ValueError("Unknown constraint operator or subject")
        if constraint["reference"] != "gripper" and constraint["reference"] not in entities:
            raise ValueError("Unknown constraint reference")
        if "support" in constraint and constraint["support"] not in entities:
            raise ValueError("Unknown support entity")
        site = constraint.get("site")
        if site:
            if site not in site_owners:
                raise ValueError("Unknown constraint site")
            # Directional regions can be reconstructed in a neighbour's frame;
            # their recorded source site belongs to the supporting table.
            owner = constraint.get("support") if constraint["operator"] == "directional_region" and constraint.get("reference_local_region") else constraint["reference"]
            if owner != "gripper" and site_owners[site] != owner:
                raise ValueError("Constraint site belongs to a different reference/support entity")
        if "interaction_body" in constraint and constraint["interaction_body"] not in interaction_bodies:
            raise ValueError("Unknown interaction body or articulation alias")
        if constraint["operator"] == "joint_target":
            joint = constraint.get("joint")
            if joint not in joints:
                raise ValueError("Unknown constraint joint")
            if joint_owners[joint] != constraint["subject"]:
                raise ValueError("Constraint joint belongs to a different subject")
            geometry = joints[joint]
            if constraint.get("interaction_body") != geometry.get("body_name"):
                raise ValueError("Interaction body does not match the selected joint")
            if constraint["joint_range"] != geometry["range"]:
                raise ValueError("Joint range differs from frozen physical geometry")
            low, high = constraint["joint_range"]
            if low >= high:
                raise ValueError("Invalid joint range")
            interval = constraint.get("target_interval")
            if interval and not low <= interval[0] <= interval[1] <= high:
                raise ValueError("Invalid target interval")
            if not interval and not low <= constraint["target_value"] <= high:
                raise ValueError("Joint target outside physical range")


def _revised_descriptor(base, revised, version):
    changes = _changed_paths(base, revised)
    if any(not _binding_or_constraint(path) for path in changes):
        raise ValueError("Only existing bindings and constraint fields can change; instruction/source/provenance/geometry are frozen")
    _validate_descriptor(revised)
    revised = copy.deepcopy(revised)
    revised["reward_version"] = version
    return revised


def _scope(base_cfg, catalog):
    tasks = tuple(base_cfg["tasks"])
    feedback = tuple(base_cfg.get("feedback_tasks", ()))
    transfer = tuple(base_cfg.get("transfer_tasks", ()))
    if not feedback or not set(feedback) <= set(tasks) or set(feedback) & set(transfer):
        raise ValueError("Explicit disjoint feedback/transfer scope is required")
    for task in tasks:
        if task not in catalog.tasks:
            raise ValueError("Unknown experiment task")
    return tasks, feedback, transfer


def materialize_revision(proposal, base_cfg, catalog, output):
    """Write a candidate bundle under trace/; no training or acceptance occurs."""
    proposal = read_json(proposal) if isinstance(proposal, (str, Path)) else copy.deepcopy(proposal)
    schema = read_json(Path(__file__).resolve().parents[1] / "configs/feedback_revision.schema.json")
    jsonschema.Draft202012Validator(schema).validate(proposal)
    _finite(proposal)
    tasks, feedback, transfer = _scope(base_cfg, catalog)
    _check_scope(proposal, set(catalog.tasks) - set(feedback))
    base = read_json(project_path(base_cfg["reward_config"]))
    if proposal["base_reward_version"] != base["version"]:
        raise ValueError("Proposal base reward version is stale")
    if proposal["scope"] not in {"grounding_correction", "shared_constraint", "shared_reward"}:
        raise ValueError("Diagnostic observation/exploration reports cannot alter rewards")
    if not proposal["required_validation"]:
        raise ValueError("Candidate must declare required validation")
    if any(not evidence.strip() for evidence in proposal["evidence"]):
        raise ValueError("Candidate evidence references must be nonempty")
    change = proposal["proposed_change"]
    if not change or not set(change) <= {"reward_config", "descriptors"}:
        raise ValueError("Only declarative reward_config and descriptor changes are supported; executable patches are unsupported")
    patch = change.get("reward_config", {})
    corrections = change.get("descriptors", {})
    if not isinstance(corrections, dict) or not set(corrections) <= set(feedback):
        raise ValueError("Descriptor corrections must be confined to feedback tasks")
    if not patch and not corrections:
        raise ValueError("Empty candidate change")
    match = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)", base["version"])
    if match is None:
        raise ValueError("Automatic candidate versioning requires major.minor.patch")
    version = f"{match[1]}.{match[2]}.{int(match[3]) + 1}"
    config = _shared_config(base, patch, version)
    descriptors, hashes = {}, {}
    for task in tasks:
        before = catalog.tasks[task].descriptor
        hashes[task] = content_hash(before)
        revised = corrections.get(task, before)
        descriptors[task] = _revised_descriptor(before, revised, version)
    output = resolve_output(output)
    if output.exists():
        raise ValueError("Candidate output already exists; use a fresh versioned directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=".revision-", dir=output.parent))
    try:
        paths = {task: str(output / "descriptors" / f"{i:03d}.json") for i, task in enumerate(tasks)}
        bundle = {
            "schema_version": "cadre.revision_bundle.v1", "status": "candidate",
            "base_reward_hash": content_hash(base), "base_descriptor_hashes": hashes,
            "reward_config": str(output / "reward.json"), "descriptors": paths,
            "proposal": str(output / "proposal.json"),
            "feedback_task_ids": list(feedback), "reward_version": version,
        }
        for i, task in enumerate(tasks):
            _write(temporary / "descriptors" / f"{i:03d}.json", descriptors[task])
        _write(temporary / "reward.json", config)
        _write(temporary / "proposal.json", proposal)
        _write(temporary / "revision_bundle.json", bundle)
        temporary.rename(output)
        return bundle
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def load_revision(bundle, base_cfg, catalog):
    """Validate candidate integrity and scope, returning config + descriptors."""
    bundle = read_json(resolve_output(bundle)) if isinstance(bundle, (str, Path)) else bundle
    if bundle.get("schema_version") != "cadre.revision_bundle.v1" or bundle.get("status") != "candidate":
        raise ValueError("Unsupported candidate bundle")
    tasks, feedback, transfer = _scope(base_cfg, catalog)
    base = read_json(project_path(base_cfg["reward_config"]))
    if bundle["base_reward_hash"] != content_hash(base):
        raise ValueError("Candidate base reward hash mismatch")
    if set(bundle["descriptors"]) != set(tasks) or set(bundle["base_descriptor_hashes"]) != set(tasks):
        raise ValueError("Candidate task catalog differs")
    if set(bundle["feedback_task_ids"]) != set(feedback):
        raise ValueError("Candidate feedback scope differs")
    proposal = read_json(resolve_output(bundle["proposal"]))
    schema = read_json(Path(__file__).resolve().parents[1] / "configs/feedback_revision.schema.json")
    jsonschema.Draft202012Validator(schema).validate(proposal)
    _finite(proposal)
    _check_scope(proposal, set(catalog.tasks) - set(feedback))
    if proposal["base_reward_version"] != base["version"]:
        raise ValueError("Candidate proposal base version mismatch")
    if proposal["scope"] not in {"grounding_correction", "shared_constraint", "shared_reward"} or not proposal["required_validation"]:
        raise ValueError("Candidate has no valid reward-revision diagnosis")
    if any(not evidence.strip() for evidence in proposal["evidence"]):
        raise ValueError("Candidate evidence references must be nonempty")
    change = proposal["proposed_change"]
    if not change or not set(change) <= {"reward_config", "descriptors"}:
        raise ValueError("Unsupported candidate change")
    corrections = change.get("descriptors", {})
    if not isinstance(corrections, dict) or not set(corrections) <= set(feedback):
        raise ValueError("Candidate descriptor changes exceed feedback scope")
    reward = read_json(resolve_output(bundle["reward_config"]))
    _finite(reward)
    if reward["version"] == base["version"] or reward["version"] != bundle["reward_version"]:
        raise ValueError("Candidate version was not updated")
    expected_reward = _shared_config(base, change.get("reward_config", {}), reward["version"])
    if reward != expected_reward:
        raise ValueError("Candidate config differs from validated proposal")
    descriptors = {}
    for task in tasks:
        before = catalog.tasks[task].descriptor
        if bundle["base_descriptor_hashes"][task] != content_hash(before):
            raise ValueError("Candidate base descriptor hash mismatch")
        revised = read_json(resolve_output(bundle["descriptors"][task]))
        expected = _revised_descriptor(before, corrections.get(task, before), reward["version"])
        if revised != expected:
            raise ValueError("Candidate descriptor differs from validated proposal")
        descriptors[task] = revised
    return reward, descriptors


# The online constraint workflow deliberately has a narrower edit surface than
# the manually reviewed reward-revision API above.
CONTRACT_NUMERIC_BOUNDS = {
    "open_min_fraction": (0.5, 1.0),
    "close_max_fraction": (0.1, 0.95),
    "align_tolerance_m": (0.002, 0.08),
    "approach_scale_m": (0.01, 0.20),
    "stable_grasp_steps": (2, 10),
    "relative_motion_tolerance_m": (0.002, 0.05),
    "lift_min_m": (0.005, 0.05),
    "lift_fraction": (0.10, 0.50),
    "footprint_tolerance_m": (0.001, 0.03),
    "height_tolerance_m": (0.002, 0.05),
    "region_margin_fraction": (0.0, 0.15),
    "release_min_fraction": (0.5, 1.0),
    "settled_speed_m_s": (0.01, 0.10),
}
CONTRACT_BOOLEAN_FIELDS = {"carry_requires_hold", "full_footprint", "requires_completed_dependencies"}
# The only optional contract field; absent, it keeps its documented False default.
CONTRACT_OPTIONAL_DEFAULTS = {"requires_completed_dependencies": False}


def validate_contract_patch(patch, *, profile=None):
    """Validate one evidence-backed, bounded shared-template field edit.

    This does not establish that the proposal improves a policy. Executable
    replay validation is a separate acceptance gate in the feedback workflow.
    """
    required = {"template_id", "field", "old", "new", "evidence_refs", "reason"}
    if not isinstance(patch, dict) or set(patch) != required:
        raise ValueError("A constraint patch must contain exactly the declared template field edit")
    _finite(patch)
    if not isinstance(patch["template_id"], str) or not patch["template_id"]:
        raise ValueError("Constraint patch requires an existing template_id")
    if not isinstance(patch["reason"], str) or not patch["reason"].strip():
        raise ValueError("Constraint patch requires a diagnosis")
    if not isinstance(patch["evidence_refs"], list) or not patch["evidence_refs"] or any(
        not isinstance(ref, str) or not ref.strip() for ref in patch["evidence_refs"]
    ):
        raise ValueError("Constraint patch requires explicit source evidence references")
    field, old, new = patch["field"], patch["old"], patch["new"]
    if old == new:
        raise ValueError("Empty constraint patch")
    if profile == 'cadre.feedback.typed.v1':
        from .rules import OPERATIONS
        if field not in {field for operation in OPERATIONS.values() for field in operation.fields}:
            raise ValueError('Field has no implemented typed operation')
        booleans = CONTRACT_BOOLEAN_FIELDS | {'requires_grasp', 'require_open_before_close',
                                              'preserve_completed_if_terminal_relation_valid'}
        if field in booleans:
            if type(old) is not bool or type(new) is not bool:
                raise ValueError('Condition parameters must be booleans')
        else:
            if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in (old, new)):
                raise ValueError('Constraint parameters must be finite numbers')
            if field.endswith('_fraction') and not 0 <= new <= 1:
                raise ValueError('Fraction must be in [0, 1]')
            if not field.endswith('_fraction') and new <= 0:
                raise ValueError('Physical scales and persistence must be positive')
            if field == 'stable_grasp_steps' and (type(new) is not int or type(old) is not int):
                raise ValueError('Persistence must be an integer')
        return  # No percentage-step or one-way-boolean policy in typed edits.
    if profile is not None:
        raise ValueError('Unknown constraint edit profile')
    if field in CONTRACT_BOOLEAN_FIELDS:
        # Removing an existing physical safety/retention condition cannot be
        # justified by observing failure alone.
        if old is not False or new is not True:
            raise ValueError("Only adding a missing hold/footprint/dependency requirement is supported")
    elif field in CONTRACT_NUMERIC_BOUNDS:
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in (old, new)):
            raise ValueError("Constraint parameters must be finite numbers")
        low, high = CONTRACT_NUMERIC_BOUNDS[field]
        if not low <= new <= high:
            raise ValueError(f"Constraint parameter outside physical review bounds: {field}")
        if field == "stable_grasp_steps":
            if type(old) is not int or type(new) is not int or abs(new - old) > 1:
                raise ValueError("Stable grasp persistence can change by only one control step")
        elif abs(new - old) > max(abs(old) * 0.25, 0.005 if field.endswith("fraction") else 0.001) + 1e-12:
            raise ValueError("Constraint parameter change exceeds the bounded 25 percent revision limit")
    else:
        raise ValueError(f"Unsupported constraint-only field: {field}")


def apply_contract_patches(descriptors, patches, *, source_tasks, evidence_refs, profile=None):
    """Apply shared edits by template identity, without inspecting target data.

    Existing phase_contract leaves and the one defaulted dependency flag may
    change. Task text, binding, geometry, topology and final goals stay frozen.
    """
    if not patches or (profile is None and len(patches) > 3):
        raise ValueError("A revision must contain between one and three minimal constraint edits")
    if profile is None and any(patch.get("field") == "requires_completed_dependencies" for patch in patches) and any(
        patch.get("field") != "requires_completed_dependencies" for patch in patches
    ):
        raise ValueError("Dependency-order repairs cannot be mixed with numeric or other physical edits")
    sources, allowed_evidence = set(source_tasks), set(evidence_refs)
    revised, deltas, seen = copy.deepcopy(descriptors), [], set()
    for patch in patches:
        validate_contract_patch(patch, profile=profile)
        identity = (patch["template_id"], patch["field"])
        if identity in seen:
            raise ValueError("Duplicate edits to the same template field")
        seen.add(identity)
        if not set(patch["evidence_refs"]) <= allowed_evidence:
            raise ValueError("Constraint patch references unavailable or non-source evidence")
        source_has_template = any(
            stage["constraint"].get("phase_contract", {}).get("template_id") == patch["template_id"]
            for task, descriptor in descriptors.items() if task in sources
            for stage in descriptor["stages"]
        )
        if not source_has_template:
            raise ValueError("A shared edit must be grounded in a feedback-source template")
        matched = 0
        for task, descriptor in revised.items():
            for index, stage in enumerate(descriptor["stages"]):
                contract = stage["constraint"].get("phase_contract", {})
                if contract.get("template_id") != patch["template_id"]:
                    continue
                if stage["constraint"].get("semantics_version") != "phase_contract.v2":
                    raise ValueError("Candidate targets a phase contract that the runtime does not execute")
                present = patch["field"] in contract
                if not present and patch["field"] not in CONTRACT_OPTIONAL_DEFAULTS:
                    raise ValueError("Only the explicit defaulted dependency field may be added")
                old_value = contract.get(patch["field"], CONTRACT_OPTIONAL_DEFAULTS.get(patch["field"]))
                if old_value != patch["old"]:
                    raise ValueError("Shared template instances disagree or proposal is stale")
                contract[patch["field"]] = patch["new"]
                deltas.append({"task_id": task, "stage_id": stage["id"],
                               "path": ["stages", index, "constraint", "phase_contract", patch["field"]],
                               "old": patch["old"], "new": patch["new"],
                               "old_field_present": present, "template_id": patch["template_id"]})
                matched += 1
        if not matched:
            raise ValueError("Shared template edit matched no descriptor")
    for task, descriptor in revised.items():
        normalized_before = copy.deepcopy(descriptors[task])
        for previous, changed in zip(normalized_before["stages"], descriptor["stages"]):
            old_contract = previous["constraint"].get("phase_contract", {})
            new_contract = changed["constraint"].get("phase_contract", {})
            for field, default in CONTRACT_OPTIONAL_DEFAULTS.items():
                if field not in old_contract and field in new_contract:
                    if new_contract[field] is not True:
                        raise ValueError("The optional dependency condition can only be added as True")
                    old_contract[field] = default
        changes = _changed_paths(normalized_before, descriptor)
        if any(len(path) != 5 or path[0] != "stages" or path[2:4] != ("constraint", "phase_contract")
               for path in changes):
            raise ValueError("Candidate changed fields outside stage phase contracts")
        _validate_descriptor(descriptor)
    return revised, deltas
