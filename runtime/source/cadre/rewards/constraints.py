"""Numerical constraint operators over a simulator-independent state dictionary.

World coordinates are metres; rotation matrices map local to world. Bodies carry
world collision-bound corners, sites carry world pose and local half extents.
Missing physical evidence is an error, never silently a successful constraint.
"""

from __future__ import annotations

import numpy as np

OPERATORS = {"grasp_lift", "in_region", "on_support", "directional_region", "joint_target"}
PRECISE_SEMANTICS = "phase_contract.v2"


def ordered_prerequisites(constraint):
    """Opt-in execution semantics; independent final predicates stay physical."""
    return (constraint.get("evaluation_scope") != "final_goal" and
            constraint.get("phase_contract", {}).get("requires_phase_prerequisites", False))


def placement_witness_key(constraint):
    return "|".join(str(constraint.get(k, "")) for k in ("operator", "reference", "site", "support"))


def validate_phase_contract(contract, operator=None):
    """Validate editable physical thresholds separately from reward parameters."""
    if not isinstance(contract, dict) or not contract.get("template_id"):
        raise ValueError("A phase contract needs a template_id")
    release = contract.get('release_sequence', 'support_then_release_v1')
    if release not in ('support_then_release_v1', 'aligned_or_supported_v1'):
        raise ValueError('Unknown release sequence')
    if release == 'aligned_or_supported_v1':
        if operator != 'in_region' or not contract.get('requires_phase_prerequisites'):
            raise ValueError('Aligned release requires an ordered in_region contract')
        if not isinstance(contract.get('release_alignment_site'), str) or not contract['release_alignment_site']:
            raise ValueError('Aligned release needs an explicit live site')
        for key in ('release_alignment_margin_m', 'release_max_height_above_site_m',
                    'release_max_horizontal_speed_m_s'):
            value = contract.get(key)
            if type(value) not in (int, float) or not np.isfinite(value) or value <= 0:
                raise ValueError('Invalid aligned-release bound: ' + key)
    closure = contract.get('closure_model')
    if closure is not None:
        if closure != 'contact_verified.v1' or operator != 'grasp_lift':
            raise ValueError('Unsupported closure model/operator')
        if 'close_max_fraction' in contract:
            raise ValueError('Contact-verified closure does not use an absolute close aperture threshold')
        for name in ('jaw_max_opening_m', 'closure_min_travel_m', 'enclosure_tolerance_m'):
            value = contract.get(name)
            if isinstance(value, bool) or not isinstance(value, (float, int)) or not np.isfinite(value) or value <= 0:
                raise ValueError(f'Invalid contact-verified closure parameter: {name}')
        if contract['closure_min_travel_m'] >= contract['jaw_max_opening_m']:
            raise ValueError('Closure travel must fit the gripper opening')
        if not contract.get('requires_phase_prerequisites'):
            raise ValueError('Contact-verified closure requires ordered prerequisites')
    fractions = ("open_min_fraction", "close_max_fraction", "release_min_fraction", "region_margin_fraction", "lift_fraction")
    positive = ("align_tolerance_m", "approach_scale_m", "relative_motion_tolerance_m", "lift_min_m", "footprint_tolerance_m", "height_tolerance_m", "settled_speed_m_s")
    for name in fractions:
        if name in contract and (isinstance(contract[name], bool) or not np.isfinite(contract[name]) or not 0 <= contract[name] <= 1):
            raise ValueError(f"Invalid fraction in phase contract: {name}")
    for name in positive:
        if name in contract and (isinstance(contract[name], bool) or not np.isfinite(contract[name]) or contract[name] <= 0):
            raise ValueError(f"Invalid physical tolerance in phase contract: {name}")
    if "stable_grasp_steps" in contract and (type(contract["stable_grasp_steps"]) is not int or contract["stable_grasp_steps"] < 1):
        raise ValueError("stable_grasp_steps must be a positive integer")
    for name in ("carry_requires_hold", "full_footprint", "requires_grasp", "require_open_before_close", "requires_completed_dependencies", "requires_phase_prerequisites"):
        if name in contract and type(contract[name]) is not bool:
            raise ValueError(f"Invalid boolean in phase contract: {name}")
    if contract.get("open_min_fraction", 1) <= contract.get("close_max_fraction", 0):
        raise ValueError("Approach-open threshold must exceed nominal close threshold")
    if contract.get("region_margin_fraction", 0) >= .5:
        raise ValueError("Region margin removes too much of the available footprint")
    for region in contract.get("interaction_regions", []):
        if not region.get("body"):
            raise ValueError("Interaction geometry must be bound to a body")
        for key, shape in (("position", (3,)), ("rotation", (3, 3)), ("half_size", (3,))):
            value = np.asarray(region.get(key), dtype=float)
            if value.shape != shape or not np.isfinite(value).all():
                raise ValueError(f"Invalid interaction region {key}")
            if key == "half_size" and np.any(value <= 0):
                raise ValueError("Interaction regions require positive extents")
    if operator in ("grasp_lift", "joint_target") and not contract.get("interaction_regions"):
        raise ValueError("Manipulation phase contracts require grounded interaction geometry")
    return contract


def aligned_release_ready(constraint, state):
    """A release opportunity, never a success or support measurement."""
    c = constraint['phase_contract']
    if c.get('release_sequence') != 'aligned_or_supported_v1':
        return False
    site = state['sites'][c['release_alignment_site']]
    body = state['bodies'][constraint['subject']]
    rotation = np.asarray(site['rotation'])
    offset = rotation.T @ (np.asarray(body['position']) - site['position'])
    velocity = rotation.T @ np.asarray(body['velocity'])
    half = np.asarray(site['half_size'])
    extent = half[:2] - c['release_alignment_margin_m']
    return bool(np.all(extent > 0) and np.all(np.abs(offset[:2]) <= extent)
                and -half[2] <= offset[2] <= half[2] + c['release_max_height_above_site_m']
                and np.linalg.norm(velocity[:2]) <= c['release_max_horizontal_speed_m_s'])


def interaction_alignment(constraint, state):
    """Distance to a CAD-grounded graspable volume, following its live body pose."""
    best = float("inf")
    for region in constraint["phase_contract"]["interaction_regions"]:
        body = state["bodies"][region["body"]]
        rotation = np.asarray(body["rotation"]) @ np.asarray(region["rotation"])
        position = np.asarray(body["position"]) + np.asarray(body["rotation"]) @ np.asarray(region["position"])
        local = rotation.T @ (np.asarray(state["gripper"]["position"]) - position)
        best = min(best, box_distance(local, -np.asarray(region["half_size"]), region["half_size"]))
    return best


def observe_phase_contract(constraint, state, initial, *, initialize=False):
    """Update physical grasp history once per control step, never from evaluate()."""
    contract = constraint["phase_contract"]
    if contract.get('closure_model'):
        raise ValueError('Contact-verified closure requires TensorRewardSession (CPU or CUDA), not the NumPy interpreter')
    strict = ordered_prerequisites(constraint)
    if strict and constraint['operator'] not in ('grasp_lift', 'joint_target'):
        measurement = evaluate_precise(constraint, state, {}, initial)['details']
        history = initial['bodies'][constraint['subject']]
        witnesses = history.setdefault('contract_support_witnesses', {})
        key = placement_witness_key(constraint)
        supported = measurement['geometry_valid'] and measurement['support_contact']
        acquisition = (history.get('contract_hold_valid', False) and history.get('contract_seen_acquisition', False)
                       if contract.get('carry_requires_hold', False) else measurement['push_contact_gate'])
        witnesses[key] = bool(not initialize and supported and (witnesses.get(key, False) or acquisition))
        if contract.get('release_sequence') == 'aligned_or_supported_v1':
            aligned = history.setdefault('contract_alignment_witnesses', {})
            aligned[key] = bool(not initialize and aligned_release_ready(constraint, state)
                                and (aligned.get(key, False) or acquisition))
        return
    if strict and constraint['operator'] == 'joint_target' and not contract.get('requires_grasp', False):
        _observe_joint_credit(constraint, state, initial, initialize=initialize)
        return
    if constraint["operator"] not in ("grasp_lift", "joint_target") or not contract.get("requires_grasp", True):
        return
    subject = constraint["subject"]
    history = initial["bodies"][subject]
    body_name = contract["interaction_regions"][0]["body"]
    body = state["bodies"][body_name]
    relative = np.asarray(body["rotation"]).T @ (np.asarray(state["gripper"]["position"]) - np.asarray(body["position"]))
    previous = history.get("contract_previous_relative", relative)
    motion_error = float(np.linalg.norm(relative - previous))
    aligned = interaction_alignment(constraint, state) <= contract["align_tolerance_m"]
    aperture = float(state["gripper"]["aperture_fraction"])
    contact = state["finger_contacts"][subject]
    touching = bool(contact["left"] or contact["right"])
    nominal_closed = aperture <= contract["close_max_fraction"]
    # A real object can arrest the fingers before the nominal closed aperture.
    compatible = nominal_closed or (touching and aperture < contract["open_min_fraction"])
    open_aligned = history.get("contract_open_aligned", False) or (aligned and aperture >= contract["open_min_fraction"])
    if not contract.get("require_open_before_close", True):
        open_aligned = True
    if strict:
        open_contact = aligned and touching and (history.get('contract_open_contact', False) or aperture >= contract['open_min_fraction'])
        history['contract_open_contact'] = bool(open_contact)
    valid = aligned and compatible and touching and open_aligned and motion_error <= contract["relative_motion_tolerance_m"]
    if strict:
        valid = valid and open_contact
    count = 0 if initialize else (history.get("contract_grasp_steps", 0) + 1 if valid else 0)
    was_held = history.get("contract_hold_valid", False)
    held = count >= contract["stable_grasp_steps"]
    history.update(contract_previous_relative=relative.copy(), contract_relative_error_m=motion_error,
                   contract_open_aligned=open_aligned, contract_grasp_steps=count,
                   contract_hold_valid=held, contract_lost_hold=was_held and not held)
    if held:
        history["contract_seen_hold"] = True
        history["seen_grasp"] = True
        history["held_aperture_min"] = min(history.get("held_aperture_min", aperture), aperture)
        history["release_witness"] = False
    if constraint['operator'] == 'grasp_lift':
        required = max(contract['lift_min_m'], contract['lift_fraction'] * history['height'])
        lift = max(0., float(np.asarray(state['bodies'][subject]['corners'])[:, 2].min() - history['bottom_z']))
        history['contract_seen_acquisition'] = history.get('contract_seen_acquisition', False) or (held and lift >= required)
    if was_held and not touching:
        history["contract_open_aligned"] = False
    if strict and constraint['operator'] == 'joint_target':
        _observe_joint_credit(constraint, state, initial, initialize=initialize)


def _observe_joint_credit(constraint, state, initial, *, initialize=False):
    """Only motion under the interaction prerequisite earns joint progress."""
    contract = constraint['phase_contract']
    history = initial['bodies'][constraint['subject']]
    value = float(state['joints'][constraint['joint']])
    key = (constraint['joint'], constraint['target_value'])
    joint_history = initial.setdefault('joint_contracts', {}).setdefault(key, {'previous': value, 'credit': 0.})
    previous = joint_history['previous']
    finger = state['finger_contacts'][constraint['subject']]
    contact = bool(finger['left'] or finger['right'])
    # A push may contact the drawer panel, not its handle grasp volume.
    valid = bool(history.get('contract_hold_valid', False)) if contract.get('requires_grasp', False) else contact
    target = constraint['target_value']
    delta = abs(previous - target) - abs(value - target)
    credit = joint_history['credit']
    joint_history['credit'] = 0. if initialize else max(0., credit + (delta if valid or delta < 0 else 0.))
    joint_history['previous'] = value


def _precise_grasp(constraint, state, config, initial):
    contract = constraint["phase_contract"]
    subject, body = constraint["subject"], state["bodies"][constraint["subject"]]
    history = initial["bodies"][subject]
    distance = interaction_alignment(constraint, state)
    aligned = distance <= contract["align_tolerance_m"]
    near = 1 / (1 + distance / contract["approach_scale_m"])
    aperture = float(state["gripper"]["aperture_fraction"])
    open_score = min(1., aperture / contract["open_min_fraction"])
    open_seen = bool(history.get("contract_open_aligned", False))
    touching = bool(state["finger_contacts"][subject]["left"] or state["finger_contacts"][subject]["right"])
    compatible = aperture <= contract["close_max_fraction"] or (touching and aperture < contract["open_min_fraction"])
    hold = bool(history.get("contract_hold_valid", False))
    required = max(contract["lift_min_m"], contract["lift_fraction"] * history["height"])
    lift = max(0., float(np.asarray(body["corners"])[:, 2].min() - history["bottom_z"]))
    lifted = min(1., lift / required)
    closed_score = min(1., (1 - aperture) / (1 - contract["close_max_fraction"]))
    # Contact is rewarded after an open alignment witness; there is no pressure
    # to touch with both fingers during approach. Completion needs held + lifted.
    ready = aligned and open_seen
    phase = 3 if hold else 2 if ready and touching and compatible else 1 if ready else 0
    score = .25 * near * open_score if not ready else .25 + .25 * closed_score + .25 * float(touching and compatible) + .25 * lifted * float(hold)
    if hold:
        score = .75 + .25 * lifted
    extra = {}
    if ordered_prerequisites(constraint):
        closure_gate = ready and touching and bool(history.get('contract_open_contact', False))
        closed_score = float(np.clip((contract['open_min_fraction'] - aperture) /
                                    (contract['open_min_fraction'] - contract['close_max_fraction']), 0, 1))
        approach = .25 if closure_gate else .25 * near * open_score
        closure = .25 * closed_score if closure_gate else 0.
        stability = .25 if hold and closure_gate else 0.
        lifting = .25 * lifted if hold and closure_gate else 0.
        score = approach + closure + stability + lifting
        phase = 3 if hold else 2 if closure_gate and compatible else 1 if ready else 0
        extra = dict(closure_gate=closure_gate, hold_gate=closure_gate and compatible, lift_gate=hold and closure_gate,
                     open_contact_seen=bool(history.get('contract_open_contact', False)),
                     premature_closure=not closure_gate and aperture < contract['open_min_fraction'],
                     approach_reward=approach, closure_reward=closure, hold_reward=stability, lift_reward=lifting)
    aperture_ready = closure_gate if ordered_prerequisites(constraint) else ready
    aperture_error = max(0., contract["open_min_fraction"] - aperture) if not aperture_ready else (0. if compatible else max(0., aperture - contract["close_max_fraction"]))
    return {"score": float(np.clip(score, 0, 1)), "complete": hold and lift >= required,
            "details": {"phase_index": phase, "alignment_error_m": distance, "distance_m": distance,
                        "aperture_error_fraction": aperture_error, "open_aligned_seen": open_seen,
                        "premature_closure": not ready and aperture < contract["open_min_fraction"],
                        "grasp_contact": touching, "grasp_stable": hold, "hold_valid": hold,
                        "stable_grasp_steps_observed": history.get("contract_grasp_steps", 0),
                        "relative_motion_error_m": history.get("contract_relative_error_m", 0.),
                        "lost_hold": bool(history.get("contract_lost_hold", False)),
                        "lift_m": lift, "required_lift_m": required, **extra}}


def _precise_region(constraint, state):
    if constraint.get("site"):
        return state["sites"][constraint["site"]]
    saved, ref = constraint.get("reference_local_region"), state["bodies"][constraint["reference"]]
    if saved:
        rotation = np.asarray(ref["rotation"])
        return {"position": np.asarray(ref["position"]) + rotation @ saved["position"], "rotation": rotation @ saved["rotation"], "half_size": saved["half_size"]}
    rotation = np.asarray(ref["rotation"])
    local = (np.asarray(ref["corners"]) - ref["position"]) @ rotation
    lower, upper = local.min(axis=0), local.max(axis=0)
    return {"position": np.asarray(ref["position"]) + rotation @ ((lower + upper) / 2), "rotation": rotation, "half_size": (upper - lower) / 2}


def evaluate_precise(constraint, state, config, initial):
    """Versioned phase conditions and complete object footprints in local frames."""
    contract, op = constraint["phase_contract"], constraint["operator"]
    if contract.get('closure_model'):
        raise ValueError('Contact-verified closure requires TensorRewardSession (CPU or CUDA), not the NumPy interpreter')
    if op == "grasp_lift":
        return _precise_grasp(constraint, state, config, initial)
    if op == "joint_target":
        distance = interaction_alignment(constraint, state)
        low, high = constraint["joint_range"]
        value = float(state["joints"][constraint["joint"]])
        lower, upper = constraint.get("target_interval", [constraint["target_value"], constraint["target_value"]])
        error = max(lower - value, value - upper, 0.) / (high - low)
        complete = error <= config["joint_tolerance_fraction"] if not constraint.get("target_interval") else error <= 1e-8
        aperture = float(state["gripper"]["aperture_fraction"])
        near = 1 / (1 + distance / contract["approach_scale_m"])
        history = initial["bodies"][constraint["subject"]]
        hold = bool(history.get("contract_hold_valid", False))
        joint_satisfied = complete
        initial_value = initial.get('joints', {}).get(constraint['joint'], 0.)
        initial_satisfied = lower <= initial_value <= upper
        if contract.get('requires_grasp', False) and constraint.get('evaluation_scope') != 'final_goal':
            complete = complete and (history.get('contract_seen_hold', False) or initial_satisfied)
        ready = distance <= contract["align_tolerance_m"] and history.get("contract_open_aligned", False)
        progress = max(0., 1 - abs(value - constraint["target_value"]) / max(abs(constraint["target_value"] - initial.get("joints", {}).get(constraint["joint"], 0.)), high - low))
        if contract.get("requires_grasp", False):
            closed = min(1., (1 - aperture) / (1 - contract["close_max_fraction"]))
            score = .25 * near * min(1., aperture / contract["open_min_fraction"]) if not ready else .25 + .25 * closed + .5 * progress * float(hold)
            phase = 3 if hold else 1 if ready else 0
        else:
            # Pushing a drawer closed has no compulsory grip or closure term.
            score = .25 * near + .75 * progress
            phase = 3 if progress > 0 else 0
        extra = {}
        if ordered_prerequisites(constraint):
            finger = state['finger_contacts'][constraint['subject']]
            contact = bool(finger['left'] or finger['right'])
            aligned = distance <= contract['align_tolerance_m']
            closure_gate = bool(ready and contact and history.get('contract_open_contact', False))
            motion_gate = hold if contract.get('requires_grasp', False) else contact
            credit = initial.get('joint_contracts', {}).get((constraint['joint'], constraint['target_value']), {}).get('credit', 0.)
            required = max(lower - initial_value, initial_value - upper, 0.)
            progress = min(1., credit / max(abs(constraint['target_value'] - initial_value), 1e-8))
            complete = bool(joint_satisfied and required > 1e-8 and credit >= required - 1e-8)
            if contract.get('requires_grasp', False):
                closed = float(np.clip((contract['open_min_fraction'] - aperture) /
                                      (contract['open_min_fraction'] - contract['close_max_fraction']), 0, 1))
                approach = .25 if closure_gate else .25 * near * min(1., aperture / contract['open_min_fraction'])
                closure = .25 * closed if closure_gate else 0.
                motion = .5 * progress if motion_gate else 0.
            else:
                approach, closure = .25 * near, 0.
                motion = .75 * progress if motion_gate else 0.
            score = approach + closure + motion
            phase = 3 if motion_gate else 1 if aligned else 0
            extra = dict(closure_gate=closure_gate, motion_gate=motion_gate, interaction_contact=contact,
                         premature_closure=bool(contract.get('requires_grasp', False) and not closure_gate and aperture < contract['open_min_fraction']),
                         authorized_joint_motion=credit, approach_reward=approach, closure_reward=closure,
                         joint_motion_reward=motion, terminal_reward=(1. - score) if complete else 0.)
        if complete:
            score, phase = 1., 4
        return {"score": float(np.clip(score, 0, 1)), "complete": complete,
                "details": {"phase_index": phase, "alignment_error_m": distance, "interaction_distance_m": distance,
                            "joint_error_fraction": error, "joint_progress": progress, "joint_target_satisfied": joint_satisfied, "hold_valid": hold,
                            "premature_closure": bool(contract.get("requires_grasp", False) and not ready and aperture < contract["open_min_fraction"]),
                            "lost_hold": bool(history.get("contract_lost_hold", False)), **extra}}
    body, target = state["bodies"][constraint["subject"]], constraint["reference"]
    points = np.asarray(body["corners"])
    region = _precise_region(constraint, state)
    rotation, half = np.asarray(region["rotation"]), np.asarray(region["half_size"])
    local = (points - region["position"]) @ rotation
    vertical = int(np.argmax(np.abs(rotation[2, :])))
    horizontal = [i for i in range(3) if i != vertical]
    margin = half * contract["region_margin_fraction"]
    lower, upper = local.min(axis=0), local.max(axis=0)
    if not contract.get("full_footprint", True):
        lower = upper = local.mean(axis=0)
    spill = np.maximum(np.maximum(-half[horizontal] + margin[horizontal] - lower[horizontal], upper[horizontal] - half[horizontal] + margin[horizontal]), 0.)
    footprint_error = float(np.linalg.norm(spill))
    normal_sign = 1 if rotation[2, vertical] >= 0 else -1
    bottom, top = (float(local[:, vertical].min()), float(local[:, vertical].max())) if normal_sign > 0 else (-float(local[:, vertical].max()), -float(local[:, vertical].min()))
    contact_target = constraint.get("support", target)
    if op == "in_region":
        contact = tuple(sorted((constraint["subject"], target))) in state["contacts"]
        height_error = max(0., -half[vertical] - bottom)
        if constraint.get("closed_volume", False):
            height_error += max(0., top - half[vertical])
        else:
            height_error += max(0., bottom - half[vertical])
    else:
        contact = (constraint["subject"], contact_target) in state["support_contacts"]
        # A site marks a target footprint, while CAD collision bounds mark its
        # physical support height. Both are measured in the same local frame.
        support_points = (np.asarray(state["bodies"][contact_target]["corners"]) - region["position"]) @ rotation
        surface = float((support_points[:, vertical] * normal_sign).max())
        # An upward collision normal is direct physical evidence of support;
        # CAD top extrema may be a rim/knob rather than the contacted surface.
        height_error = 0. if contact else abs(bottom - surface)
    history = initial["bodies"][constraint["subject"]]
    finger = state["finger_contacts"][constraint["subject"]]
    free = not (finger["left"] or finger["right"])
    aperture = float(state["gripper"]["aperture_fraction"])
    release_witness = history.get("release_witness", False) or (not history.get("seen_grasp", False) and aperture >= contract["release_min_fraction"])
    released = free and release_witness if constraint.get("require_release", True) else True
    settled = float(np.linalg.norm(body["velocity"])) <= contract["settled_speed_m_s"]
    geometric = footprint_error <= contract["footprint_tolerance_m"] and height_error <= contract["height_tolerance_m"]
    held = bool(history.get("contract_hold_valid", False))
    valid_transport = held or (geometric and contact) or not contract.get("carry_requires_hold", False)
    position_score = 1 / (1 + (footprint_error + height_error) / contract["approach_scale_m"])
    score = position_score * (1 if valid_transport else .25)
    if constraint.get("require_release", True) and geometric:
        score *= .75 + .25 * float(released)
    extra = {}
    complete = geometric and contact and released and settled
    if ordered_prerequisites(constraint):
        supported = bool(geometric and contact)
        witnessed = bool(history.get('contract_support_witnesses', {}).get(placement_witness_key(constraint), False))
        carry_required = contract.get('carry_requires_hold', False)
        push_distance = box_distance(state['gripper']['position'], points.min(axis=0), points.max(axis=0))
        push_contact = not free and push_distance <= contract['align_tolerance_m']
        release_gate = supported and witnessed
        alignment_ready = aligned_release_ready(constraint, state)
        alignment_witness = bool(history.get('contract_alignment_witnesses', {}).get(placement_witness_key(constraint), False))
        release_gate = release_gate or (alignment_ready and alignment_witness)
        valid_transport = (held if carry_required else push_contact) or release_gate
        settling_gate = release_gate and released
        approach_reward = 0. if carry_required else .25 / (1 + push_distance / contract['approach_scale_m'])
        position_reward = (.75 if carry_required else .5) * position_score if valid_transport else 0.
        release_reward = .125 if settling_gate else 0.
        settling_reward = .125 if settling_gate and settled and supported else 0.
        score = approach_reward + position_reward + release_reward + settling_reward
        complete = bool(complete and release_gate)
        extra = dict(geometry_valid=geometric, support_witness=witnessed, transport_gate=valid_transport,
                     alignment_release_ready=alignment_ready, alignment_release_witness=alignment_witness,
                     push_contact_gate=push_contact, approach_reward=approach_reward,
                     release_gate=release_gate, settling_gate=settling_gate, position_reward=position_reward,
                     release_reward=release_reward, settling_reward=settling_reward)
    return {"score": float(np.clip(score, 0, 1)), "complete": complete,
            "details": {"phase_index": 4 if geometric and contact and released else 3 if geometric else 2,
                        "position_error_m": footprint_error + height_error, "footprint_error_m": footprint_error,
                        "height_error_m": height_error, "support_contact": contact, "released": released,
                        "settled": settled, "hold_valid": held, "transport_valid": valid_transport,
                        "lost_hold": bool(history.get("contract_lost_hold", False)), **extra}}


def box_distance(point, lower, upper):
    point, lower, upper = map(lambda a: np.asarray(a, dtype=float), (point, lower, upper))
    if np.any(lower > upper):
        raise ValueError("Infeasible target box")
    return float(np.linalg.norm(np.maximum.reduce([lower - point, point - upper, np.zeros_like(point)])))


def evaluate(constraint, state, config, initial):
    """Return a bounded dense score plus a separate physical completion flag."""
    if constraint.get("semantics_version") == PRECISE_SEMANTICS:
        return evaluate_precise(constraint, state, config, initial)
    op = constraint["operator"]
    if op not in OPERATORS:
        raise ValueError(f"Unsupported constraint operator: {op}")
    scale, tol = config["position_scale_m"], config["position_tolerance_m"]
    subject = constraint["subject"]
    details = {}
    if op == "joint_target":
        value = float(state["joints"][constraint["joint"]])
        low, high = constraint["joint_range"]
        span = high - low
        if span <= 0:
            raise ValueError("Invalid joint range")
        if constraint.get('target_interval'):
            lower, upper = constraint['target_interval']
            error = max(lower - value, value - upper, 0.0) / span
            complete = error <= 1e-8
        else:
            error = abs(value - constraint["target_value"]) / span
            complete = error <= config["joint_tolerance_fraction"]
        # Accessing the correct interaction geometry supplies early learning signal.
        body = state["bodies"][constraint["interaction_body"]]
        distance = float(np.min(np.linalg.norm(np.asarray(body["corners"]) - state["gripper"]["position"], axis=1)))
        proximity = 1.0 / (1.0 + distance / scale)
        joint_score = 1.0 / (1.0 + error)
        score = joint_score if complete else 0.8 * joint_score + 0.2 * proximity
        details.update(joint_error_fraction=error, interaction_distance_m=distance)
    elif op == "grasp_lift":
        body = state["bodies"][subject]
        corners = np.asarray(body["corners"])
        lo, hi = corners.min(axis=0), corners.max(axis=0)
        distance = box_distance(state["gripper"]["position"], lo, hi)
        near = 1.0 / (1.0 + distance / scale)
        contacts = state["finger_contacts"][subject]
        bilateral = bool(contacts["left"] and contacts["right"])
        initial_height = initial["bodies"][subject]["bottom_z"]
        required_lift = max(config["lift_height_floor_m"], config["lift_height_fraction"] * initial["bodies"][subject]["height"])
        lift = max(0.0, float(lo[2] - initial_height))
        lift_score = min(1.0, lift / required_lift) if bilateral else 0.0
        closure = 1.0 - float(state["gripper"]["aperture_fraction"])
        # Closing remotely cannot replace approaching. Contact + lift dominates.
        score = 0.5 * near + 0.2 * near * closure + 0.3 * lift_score
        complete = bilateral and lift >= required_lift
        details.update(distance_m=distance, bilateral_contact=bilateral, lift_m=lift, required_lift_m=required_lift)
    else:
        body = state["bodies"][subject]
        points = np.asarray(body["corners"])
        center = points.mean(axis=0)
        target = constraint["reference"]
        contact = tuple(sorted((subject, target))) in state["contacts"]
        finger = state["finger_contacts"][subject]
        released = not (finger["left"] or finger["right"])
        if constraint.get("require_release", True):
            history = initial['bodies'][subject]
            released = released and (history.get('release_witness', False) or (not history.get('seen_grasp', False) and state["gripper"]["aperture_fraction"] >= config["aperture_release_fraction"]))
        else:
            released = True
        settled = float(np.linalg.norm(body["velocity"])) <= config["settled_speed_m_s"]
        if op == "directional_region":
            region = state["sites"][constraint["site"]]
            if constraint.get('reference_local_region'):
                saved = constraint['reference_local_region']
                reference_body = state['bodies'][target]
                reference_rotation = np.asarray(reference_body['rotation'])
                region = {'position': reference_body['position'] + reference_rotation @ saved['position'], 'rotation': reference_rotation @ saved['rotation'], 'half_size': saved['half_size']}
            local = np.asarray(region["rotation"]).T @ (center - region["position"])
            error = box_distance(local, -np.asarray(region["half_size"]), region["half_size"])
            # A support surface, not the neighbouring object, carries the object.
            support = constraint["support"]
            contact = tuple(sorted((subject, support))) in state["contacts"]
            geometric = error <= tol
        elif op == "in_region":
            if constraint.get('site'):
                region = state["sites"][constraint["site"]]
            else:
                saved = constraint['reference_local_region']
                reference_body = state['bodies'][target]
                reference_rotation = np.asarray(reference_body['rotation'])
                region = {'position': reference_body['position'] + reference_rotation @ saved['position'], 'rotation': reference_rotation @ saved['rotation'], 'half_size': saved['half_size']}
            rotation = np.asarray(region["rotation"])
            local = (points - region["position"]) @ rotation
            half = np.asarray(region["half_size"])
            vertical = int(np.argmax(np.abs(rotation[2, :])))
            horizontal = [axis for axis in range(3) if axis != vertical]
            margin = half * config["region_margin_fraction"]
            # Require the footprint to fit; open containers permit protrusion.
            spill = np.maximum(np.maximum(-half[horizontal] + margin[horizontal] - local[:, horizontal].min(axis=0), local[:, horizontal].max(axis=0) - half[horizontal] + margin[horizontal]), 0.0)
            region_corners = np.array([[a, b, c] for a in [-half[0], half[0]] for b in [-half[1], half[1]] for c in [-half[2], half[2]]]) @ rotation.T + region["position"]
            floor = float(region_corners[:, 2].min())
            height_error = max(0.0, floor - float(points[:, 2].min()))
            if constraint.get("closed_volume", False):
                height_error += max(0.0, float(points[:, 2].max() - region_corners[:, 2].max()))
            error = float(np.linalg.norm(spill)) + height_error
            geometric = error <= tol
        else:
            if constraint.get("site"):
                region = state["sites"][constraint["site"]]
                rotation = np.asarray(region["rotation"])
                local_center = rotation.T @ (center - region["position"])
                horizontal = [i for i in range(3) if i != int(np.argmax(np.abs(rotation[2, :])))]
                half = np.asarray(region["half_size"])
                xy_error = float(np.linalg.norm(np.maximum(np.abs(local_center[horizontal]) - half[horizontal], 0.0)))
                surface_z = float(region["position"][2])
            else:
                ref_points = np.asarray(state["bodies"][target]["corners"])
                # Target-relative coordinates ensure the support follows its body.
                rotation = np.asarray(state["bodies"][target]["rotation"])
                ref_position = np.asarray(state["bodies"][target]["position"])
                ref_local = (ref_points - ref_position) @ rotation
                local = rotation.T @ (center - ref_position)
                vertical = int(np.argmax(np.abs(rotation[2, :])))
                horizontal = [i for i in range(3) if i != vertical]
                xy_error = box_distance(local[horizontal], ref_local[:, horizontal].min(axis=0), ref_local[:, horizontal].max(axis=0))
                surface_z = float(ref_points[:, 2].max())
            # Actual upward support contact determines height. A body's nominal
            # origin/site centre need not coincide with its physical support top.
            height_error = max(0.0, float(points[:, 2].min()) - surface_z)
            error = xy_error + (0.0 if (subject, target) in state['support_contacts'] else height_error)
            geometric = xy_error <= tol
            contact = (subject, target) in state['support_contacts']
        score = 1.0 / (1.0 + error / scale)
        # Release is encouraged only when geometry is already good.
        if constraint.get("require_release", True):
            score *= 1.0 if released else 0.8 + 0.2 * float(state["gripper"]["aperture_fraction"])
        complete = geometric and contact and released and settled
        details.update(position_error_m=error, support_contact=contact, released=released, settled=settled)
    if not np.isfinite(score):
        raise ValueError("Non-finite constraint score")
    return {"score": float(np.clip(score, 0.0, 1.0)), "complete": bool(complete), "details": details}
