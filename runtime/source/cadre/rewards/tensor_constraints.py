"""Batched Torch equivalents of the physical constraint operators.

Every numerical state field has a leading environment dimension. Collision
corners may have a different count for each named body. Contacts are dictionaries
of pair -> boolean tensor; absent pairs mean no contact. Body/finger geometry
is required, just as in the CPU interpreter. No environment is visited in Python.
"""

from __future__ import annotations

import torch

from .constraints import OPERATORS, PRECISE_SEMANTICS, ordered_prerequisites, placement_witness_key


def box_distance(point, lower, upper):
    """Distance to an axis-aligned box, reducing the last coordinate dimension."""
    torch._assert_async((lower <= upper).all(), "Infeasible target box")
    return torch.linalg.vector_norm(torch.maximum(lower - point, point - upper).clamp_min(0), dim=-1)


def _vector(value, like):
    """Broadcast a static descriptor vector or a state tensor over the batch."""
    return torch.as_tensor(value, device=like.device, dtype=like.dtype).expand(like.shape[0], -1)


def _region(constraint, state, *, reference_local=False):
    if constraint.get("site") and not reference_local:
        return state["sites"][constraint["site"]]
    saved = constraint["reference_local_region"]
    reference = state["bodies"][constraint["reference"]]
    rotation = reference["rotation"]
    saved_position = _vector(saved["position"], reference["position"])
    saved_rotation = torch.as_tensor(saved["rotation"], device=rotation.device, dtype=rotation.dtype)
    return {
        "position": reference["position"] + torch.bmm(rotation, saved_position.unsqueeze(-1)).squeeze(-1),
        "rotation": rotation @ saved_rotation,
        "half_size": _vector(saved["half_size"], reference["position"]),
    }


def _horizontal(rotation):
    vertical = rotation[:, 2, :].abs().argmax(dim=-1)
    axes = torch.arange(3, device=rotation.device)
    return axes.unsqueeze(0) != vertical.unsqueeze(1)


def _contact(state, key, like, *, support=False):
    pairs = state["support_contacts"] if support else state["contacts"]
    return pairs.get(key, torch.zeros_like(like, dtype=torch.bool))


def interaction_alignment(constraint, state):
    distances = []
    gripper = state["gripper"]["position"]
    for region in constraint["phase_contract"]["interaction_regions"]:
        body = state["bodies"][region["body"]]
        rotation = body["rotation"] @ torch.as_tensor(region["rotation"], device=gripper.device, dtype=gripper.dtype)
        position = body["position"] + torch.bmm(body["rotation"], _vector(region["position"], gripper).unsqueeze(-1)).squeeze(-1)
        local = torch.bmm(rotation.transpose(1, 2), (gripper - position).unsqueeze(-1)).squeeze(-1)
        half = _vector(region["half_size"], gripper)
        distances.append(box_distance(local, -half, half))
    return torch.stack(distances, dim=1).amin(dim=1)


def _closure_geometry(constraint, state):
    """Jaw segment intersects a grounded grasp volume (a collision-bound proxy).

    Centre: measured end-effector; axis: measured finger separation; length:
    physical opening. Missing finger poses never fall back to centre distance.
    This is NOT a mesh-level enclosure or force-closure test.
    """
    gripper, contract = state['gripper'], constraint['phase_contract']
    direction = gripper['left_finger_body_position'] - gripper['right_finger_body_position']
    length = torch.linalg.vector_norm(direction, dim=-1)
    axis = direction / length.clamp_min(1e-8).unsqueeze(-1)
    half_gap = gripper['aperture_fraction'] * contract['jaw_max_opening_m'] / 2
    enclosed = torch.zeros_like(half_gap, dtype=torch.bool)
    for region in contract['interaction_regions']:
        body = state['bodies'][region['body']]
        rotation = body['rotation'] @ torch.as_tensor(region['rotation'], device=axis.device, dtype=axis.dtype)
        center = body['position'] + torch.bmm(body['rotation'], _vector(region['position'], axis).unsqueeze(-1)).squeeze(-1)
        origin = torch.bmm(rotation.transpose(1, 2), (gripper['position'] - center).unsqueeze(-1)).squeeze(-1)
        local_axis = torch.bmm(rotation.transpose(1, 2), axis.unsqueeze(-1)).squeeze(-1)
        half = _vector(region['half_size'], axis) + contract['enclosure_tolerance_m']
        parallel = local_axis.abs() < 1e-8
        safe_axis = torch.where(parallel, torch.ones_like(local_axis), local_axis)
        t1, t2 = (-half - origin) / safe_axis, (half - origin) / safe_axis
        lo = torch.where(parallel, torch.full_like(t1, -1e9), torch.minimum(t1, t2)).amax(-1)
        hi = torch.where(parallel, torch.full_like(t1, 1e9), torch.maximum(t1, t2)).amin(-1)
        parallel_inside = (~parallel | (origin.abs() <= half)).all(-1)
        enclosed |= parallel_inside & (torch.maximum(lo, -half_gap) <= torch.minimum(hi, half_gap))
    return enclosed & (length > 1e-8) & (half_gap > 1e-6)


def _observe_contact_grasp(constraint, state, initial, mask, *, initialize=False):
    contract = constraint['phase_contract']
    subject = constraint['subject']
    history, body = initial['bodies'][subject], state['bodies'][subject]
    aperture = state['gripper']['aperture_fraction']
    relative = torch.bmm(body['rotation'].transpose(1, 2),
                         (state['gripper']['position'] - body['position']).unsqueeze(-1)).squeeze(-1)
    previous = relative if initialize else history['contract_previous_relative']
    error = torch.linalg.vector_norm(relative - previous, dim=-1)
    aligned = interaction_alignment(constraint, state) <= contract['align_tolerance_m']
    geometry = aligned & _closure_geometry(constraint, state)
    old_open = history['contract_open_aligned'] & (not initialize)
    old_aperture = history.setdefault('contract_closure_start_aperture', torch.zeros_like(aperture))
    # Permit closing after open alignment WITHOUT requiring prior contact.
    opened = geometry & (aperture >= contract['open_min_fraction'])
    continuing = geometry & old_open
    start_aperture = torch.where(opened, torch.maximum(old_aperture, aperture), old_aperture)
    if initialize:
        start_aperture = torch.where(opened, aperture, torch.zeros_like(aperture))
    else:
        start_aperture = torch.where(opened | continuing, start_aperture, torch.zeros_like(aperture))
    open_seen = opened | continuing
    travel = (start_aperture - aperture).clamp_min(0) * contract['jaw_max_opening_m']
    fingers = state['finger_contacts'][subject]
    bilateral = fingers['left'] & fingers['right']
    valid = geometry & open_seen & bilateral & (travel >= contract['closure_min_travel_m']) & (error <= contract['relative_motion_tolerance_m'])
    count = torch.zeros_like(history['contract_grasp_steps']) if initialize else torch.where(valid, history['contract_grasp_steps'] + 1, 0)
    held = count >= contract['stable_grasp_steps']
    was_held = history['contract_hold_valid'].clone()
    updates = {'contract_previous_relative': relative, 'contract_relative_error_m': error,
               'contract_open_aligned': open_seen, 'contract_closure_start_aperture': start_aperture,
               'contract_grasp_steps': count, 'contract_hold_valid': held,
               'contract_lost_hold': was_held & ~held, 'contract_open_contact': opened & (fingers['left'] | fingers['right'])}
    for key, value in updates.items():
        selected = mask.unsqueeze(-1) if value.ndim == 2 else mask
        history[key] = torch.where(selected, value, history[key])
    history['contract_seen_hold'] |= held & mask
    history['seen_grasp'] |= held & mask
    history['held_aperture_min'] = torch.where(held & mask, torch.minimum(history['held_aperture_min'], aperture), history['held_aperture_min'])
    history['release_witness'] &= ~(held & mask)
    required = (contract['lift_fraction'] * history['height']).clamp_min(contract['lift_min_m'])
    lift = (body['corners'][:, :, 2].amin(-1) - history['bottom_z']).clamp_min(0)
    history['contract_seen_acquisition'] |= held & (lift >= required) & mask


def _evaluate_contact_grasp(constraint, state, initial):
    contract = constraint['phase_contract']
    history = initial['bodies'][constraint['subject']]
    aperture = state['gripper']['aperture_fraction']
    distance = interaction_alignment(constraint, state)
    enclosed = _closure_geometry(constraint, state)
    ready = enclosed & (distance <= contract['align_tolerance_m']) & history['contract_open_aligned']
    opening = history['contract_closure_start_aperture']
    motion = ((opening - aperture) / opening.clamp_min(1e-8)).clamp(0, 1)
    fingers = state['finger_contacts'][constraint['subject']]
    bilateral = fingers['left'] & fingers['right']
    hold = history['contract_hold_valid']
    # Aperture reduction alone can NEVER earn full closure credit. Stable
    # bilateral contact earns it even when a wide object stops the jaws >75%.
    closure_score = torch.where(hold, torch.ones_like(aperture), .5 * motion)
    approach = torch.where(ready, .25, .25 / (1 + distance / contract['approach_scale_m']) * (aperture / contract['open_min_fraction']).clamp(0, 1))
    closure = .25 * closure_score * ready
    stability = .25 * hold * ready
    required = (contract['lift_fraction'] * history['height']).clamp_min(contract['lift_min_m'])
    lift = (state['bodies'][constraint['subject']]['corners'][:, :, 2].amin(-1) - history['bottom_z']).clamp_min(0)
    lifting = .25 * (lift / required).clamp(0, 1) * hold * ready
    phase = torch.where(hold, 3, torch.where(ready & (motion > 0), 2, torch.where(ready, 1, 0)))
    return {'score': approach + closure + stability + lifting, 'complete': hold & (lift >= required),
            'details': {'phase_index': phase, 'alignment_error_m': distance, 'distance_m': distance,
                'enclosure_valid': enclosed, 'closure_gate': ready, 'open_aligned_seen': history['contract_open_aligned'],
                'closure_start_aperture': opening, 'closure_motion_fraction': motion,
                'closure_travel_m': (opening - aperture).clamp_min(0) * contract['jaw_max_opening_m'],
                'bilateral_contact': bilateral, 'grasp_contact': fingers['left'] | fingers['right'],
                'grasp_stable': hold, 'hold_valid': hold, 'hold_gate': ready & bilateral, 'lift_gate': ready & hold,
                'stable_grasp_steps_observed': history['contract_grasp_steps'],
                'relative_motion_error_m': history['contract_relative_error_m'], 'lost_hold': history['contract_lost_hold'],
                'premature_closure': ~ready & (aperture < contract['open_min_fraction']),
                'lift_m': lift, 'required_lift_m': required, 'approach_reward': approach,
                'closure_reward': closure, 'hold_reward': stability, 'lift_reward': lifting}}


@torch.no_grad()
def aligned_release_ready(constraint, state):
    """Batched counterpart of the scalar release-opportunity predicate."""
    c = constraint['phase_contract']
    like = state['gripper']['aperture_fraction']
    if c.get('release_sequence') != 'aligned_or_supported_v1':
        return torch.zeros_like(like, dtype=torch.bool)
    site = state['sites'][c['release_alignment_site']]
    body = state['bodies'][constraint['subject']]
    rotation = site['rotation'].transpose(-1, -2)
    offset = torch.matmul(rotation, (body['position'] - site['position']).unsqueeze(-1)).squeeze(-1)
    velocity = torch.matmul(rotation, body['velocity'].unsqueeze(-1)).squeeze(-1)
    half = torch.as_tensor(site['half_size'], device=like.device, dtype=like.dtype)
    extent = half[..., :2] - c['release_alignment_margin_m']
    return ((extent > 0).all(-1) & (offset[..., :2].abs() <= extent).all(-1)
            & (offset[..., 2] >= -half[..., 2])
            & (offset[..., 2] <= half[..., 2] + c['release_max_height_above_site_m'])
            & (torch.linalg.vector_norm(velocity[..., :2], dim=-1) <= c['release_max_horizontal_speed_m_s']))


@torch.no_grad()
def observe_phase_contract(constraint, state, initial, mask, *, initialize=False):
    contract = constraint["phase_contract"]
    if contract.get('closure_model') == 'contact_verified.v1':
        return _observe_contact_grasp(constraint, state, initial, mask, initialize=initialize)
    strict = ordered_prerequisites(constraint)
    if strict and constraint['operator'] not in ('grasp_lift', 'joint_target'):
        detail = evaluate_precise(constraint, state, {}, initial)['details']
        history = initial['bodies'][constraint['subject']]
        witnesses = history.setdefault('contract_support_witnesses', {})
        key = placement_witness_key(constraint)
        previous = witnesses.get(key, torch.zeros_like(mask))
        supported = detail['geometry_valid'] & detail['support_contact']
        acquisition = (history['contract_hold_valid'] & history['contract_seen_acquisition']
                       if contract.get('carry_requires_hold', False) else detail['push_contact_gate'])
        value = torch.zeros_like(mask) if initialize else supported & (previous | acquisition)
        witnesses[key] = torch.where(mask, value, previous)
        if contract.get('release_sequence') == 'aligned_or_supported_v1':
            aligned = history.setdefault('contract_alignment_witnesses', {})
            previous = aligned.get(key, torch.zeros_like(mask))
            value = torch.zeros_like(mask) if initialize else aligned_release_ready(constraint, state) & (previous | acquisition)
            aligned[key] = torch.where(mask, value, previous)
        return
    if strict and constraint['operator'] == 'joint_target' and not contract.get('requires_grasp', False):
        _observe_joint_credit(constraint, state, initial, mask, initialize=initialize)
        return
    if constraint["operator"] not in ("grasp_lift", "joint_target") or not contract.get("requires_grasp", True):
        return
    subject = constraint["subject"]
    history = initial["bodies"][subject]
    body = state["bodies"][contract["interaction_regions"][0]["body"]]
    relative = torch.bmm(body["rotation"].transpose(1, 2), (state["gripper"]["position"] - body["position"]).unsqueeze(-1)).squeeze(-1)
    previous = torch.where(mask.unsqueeze(1), relative, history["contract_previous_relative"]) if initialize else history["contract_previous_relative"]
    error = torch.linalg.vector_norm(relative - previous, dim=-1)
    aligned = interaction_alignment(constraint, state) <= contract["align_tolerance_m"]
    aperture = state["gripper"]["aperture_fraction"]
    finger = state["finger_contacts"][subject]
    touching = finger["left"] | finger["right"]
    compatible = (aperture <= contract["close_max_fraction"]) | (touching & (aperture < contract["open_min_fraction"]))
    open_aligned = history["contract_open_aligned"] | (aligned & (aperture >= contract["open_min_fraction"]))
    if not contract.get("require_open_before_close", True):
        open_aligned = torch.ones_like(mask)
    if strict:
        open_contact = aligned & touching & (history['contract_open_contact'] | (aperture >= contract['open_min_fraction']))
        history['contract_open_contact'] = torch.where(mask, open_contact, history['contract_open_contact'])
    valid = aligned & compatible & touching & open_aligned & (error <= contract["relative_motion_tolerance_m"])
    if strict:
        valid &= open_contact
    count = torch.zeros_like(history["contract_grasp_steps"]) if initialize else torch.where(valid, history["contract_grasp_steps"] + 1, torch.zeros_like(history["contract_grasp_steps"]))
    was_held = history["contract_hold_valid"].clone()
    held = count >= contract["stable_grasp_steps"]
    for name, value in (("contract_previous_relative", relative), ("contract_relative_error_m", error), ("contract_grasp_steps", count),
                        ("contract_open_aligned", open_aligned), ("contract_hold_valid", held), ("contract_lost_hold", was_held & ~held)):
        history[name] = torch.where(mask.unsqueeze(1) if value.ndim == 2 else mask, value, history[name])
    history["contract_seen_hold"] |= held & mask
    history["seen_grasp"] |= held & mask
    history["held_aperture_min"] = torch.where(held & mask, torch.minimum(history["held_aperture_min"], aperture), history["held_aperture_min"])
    history["release_witness"] &= ~(held & mask)
    history["contract_open_aligned"] &= ~(was_held & ~touching & mask)
    if constraint['operator'] == 'grasp_lift':
        required = (contract['lift_fraction'] * history['height']).clamp_min(contract['lift_min_m'])
        lift = (state['bodies'][subject]['corners'][:, :, 2].amin(dim=1) - history['bottom_z']).clamp_min(0)
        history['contract_seen_acquisition'] |= held & (lift >= required) & mask
    if strict and constraint['operator'] == 'joint_target':
        _observe_joint_credit(constraint, state, initial, mask, initialize=initialize)


def _observe_joint_credit(constraint, state, initial, mask, *, initialize=False):
    contract = constraint['phase_contract']
    history = initial['bodies'][constraint['subject']]
    value = state['joints'][constraint['joint']]
    key = (constraint['joint'], constraint['target_value'])
    histories = initial.setdefault('joint_contracts', {})
    if key not in histories:
        histories[key] = {'previous': value.clone(), 'credit': torch.zeros_like(value)}
    joint_history = histories[key]
    previous = joint_history['previous']
    finger = state['finger_contacts'][constraint['subject']]
    contact = finger['left'] | finger['right']
    valid = history['contract_hold_valid'] if contract.get('requires_grasp', False) else contact
    target = constraint['target_value']
    delta = (previous - target).abs() - (value - target).abs()
    credit = joint_history['credit']
    updated = torch.zeros_like(value) if initialize else (credit + torch.where(valid | (delta < 0), delta, torch.zeros_like(delta))).clamp_min(0)
    joint_history['credit'] = torch.where(mask, updated, credit)
    joint_history['previous'] = torch.where(mask, value, previous)


def _precise_region(constraint, state):
    if constraint.get("site"):
        return state["sites"][constraint["site"]]
    if constraint.get("reference_local_region"):
        return _region(constraint, state)
    reference = state["bodies"][constraint["reference"]]
    rotation = reference["rotation"]
    local = torch.bmm(reference["corners"] - reference["position"].unsqueeze(1), rotation)
    lower, upper = local.amin(dim=1), local.amax(dim=1)
    return {"position": reference["position"] + torch.bmm(rotation, ((lower + upper) / 2).unsqueeze(-1)).squeeze(-1), "rotation": rotation, "half_size": (upper - lower) / 2}


def evaluate_precise(constraint, state, config, initial):
    contract, op = constraint["phase_contract"], constraint["operator"]
    if contract.get('closure_model') == 'contact_verified.v1':
        return _evaluate_contact_grasp(constraint, state, initial)
    aperture = state["gripper"]["aperture_fraction"]
    history = initial["bodies"][constraint["subject"]]
    false = torch.zeros_like(aperture, dtype=torch.bool)
    hold = history.get("contract_hold_valid", false)
    lost = history.get("contract_lost_hold", false)
    if op in ("grasp_lift", "joint_target"):
        distance = interaction_alignment(constraint, state)
        aligned = distance <= contract["align_tolerance_m"]
        near = 1 / (1 + distance / contract["approach_scale_m"])
        open_seen = history.get("contract_open_aligned", false)
        ready = aligned & open_seen
        closed_score = ((1 - aperture) / (1 - contract["close_max_fraction"])).clamp(0, 1)
        open_score = (aperture / contract["open_min_fraction"]).clamp(0, 1)
        premature = ~ready & (aperture < contract["open_min_fraction"])
        if op == "grasp_lift":
            finger = state["finger_contacts"][constraint["subject"]]
            touching = finger["left"] | finger["right"]
            compatible = (aperture <= contract["close_max_fraction"]) | (touching & (aperture < contract["open_min_fraction"]))
            required = (contract["lift_fraction"] * history["height"]).clamp_min(contract["lift_min_m"])
            lift = (state["bodies"][constraint["subject"]]["corners"][:, :, 2].amin(dim=1) - history["bottom_z"]).clamp_min(0)
            lifted = (lift / required).clamp_max(1)
            phase = torch.where(hold, 3, torch.where(ready & touching & compatible, 2, torch.where(ready, 1, 0)))
            score = torch.where(ready, .25 + .25 * closed_score + .25 * (touching & compatible).to(aperture.dtype) + .25 * lifted * hold.to(aperture.dtype), .25 * near * open_score)
            score = torch.where(hold, .75 + .25 * lifted, score)
            extra = {}
            if ordered_prerequisites(constraint):
                closure_gate = ready & touching & history.get('contract_open_contact', false)
                closed_score = ((contract['open_min_fraction'] - aperture) /
                                (contract['open_min_fraction'] - contract['close_max_fraction'])).clamp(0, 1)
                approach = torch.where(closure_gate, .25, .25 * near * open_score)
                closure = .25 * closed_score * closure_gate.to(aperture.dtype)
                stability = .25 * (hold & closure_gate).to(aperture.dtype)
                lifting = .25 * lifted * (hold & closure_gate).to(aperture.dtype)
                score = approach + closure + stability + lifting
                phase = torch.where(hold, 3, torch.where(closure_gate & compatible, 2, torch.where(ready, 1, 0)))
                extra = dict(closure_gate=closure_gate, hold_gate=closure_gate & compatible, lift_gate=hold & closure_gate,
                             open_contact_seen=history.get('contract_open_contact', false),
                             premature_closure=~closure_gate & (aperture < contract['open_min_fraction']),
                             approach_reward=approach, closure_reward=closure, hold_reward=stability, lift_reward=lifting)
            aperture_ready = closure_gate if ordered_prerequisites(constraint) else ready
            error = torch.where(aperture_ready, torch.where(compatible, torch.zeros_like(aperture), (aperture - contract["close_max_fraction"]).clamp_min(0)), (contract["open_min_fraction"] - aperture).clamp_min(0))
            details = {"phase_index": phase, "alignment_error_m": distance, "distance_m": distance,
                       "aperture_error_fraction": error, "open_aligned_seen": open_seen, "premature_closure": premature,
                       "grasp_contact": touching, "grasp_stable": hold, "hold_valid": hold,
                       "stable_grasp_steps_observed": history.get("contract_grasp_steps", torch.zeros_like(aperture, dtype=torch.long)),
                       "relative_motion_error_m": history.get("contract_relative_error_m", torch.zeros_like(aperture)),
                       "lost_hold": lost, "lift_m": lift, "required_lift_m": required, **extra}
            return {"score": score.clamp(0, 1), "complete": hold & (lift >= required), "details": details}
        low, high = constraint["joint_range"]
        value = state["joints"][constraint["joint"]]
        lower, upper = constraint.get("target_interval", [constraint["target_value"], constraint["target_value"]])
        error = torch.maximum(lower - value, value - upper).clamp_min(0) / (high - low)
        complete = error <= (1e-8 if constraint.get("target_interval") else config["joint_tolerance_fraction"])
        origin = initial.get("joints", {}).get(constraint["joint"], torch.zeros_like(value))
        joint_satisfied = complete.clone()
        if contract.get('requires_grasp', False) and constraint.get('evaluation_scope') != 'final_goal':
            initial_satisfied = (origin >= lower) & (origin <= upper)
            complete &= history.get('contract_seen_hold', false) | initial_satisfied
        span = (constraint["target_value"] - origin).abs().clamp_min(high - low)
        progress = (1 - (value - constraint["target_value"]).abs() / span).clamp_min(0)
        if contract.get("requires_grasp", False):
            score = torch.where(ready, .25 + .25 * closed_score + .5 * progress * hold.to(aperture.dtype), .25 * near * open_score)
            phase = torch.where(hold, 3, torch.where(ready, 1, 0))
        else:
            score = .25 * near + .75 * progress
            phase = torch.where(progress > 0, 3, 0)
            premature = false
        extra = {}
        if ordered_prerequisites(constraint):
            finger = state['finger_contacts'][constraint['subject']]
            contact = finger['left'] | finger['right']
            closure_gate = ready & contact & history.get('contract_open_contact', false)
            motion_gate = hold if contract.get('requires_grasp', False) else contact
            credit = initial['joint_contracts'][(constraint['joint'], constraint['target_value'])]['credit']
            required = torch.maximum(lower - origin, origin - upper).clamp_min(0)
            progress = (credit / (constraint['target_value'] - origin).abs().clamp_min(1e-8)).clamp_max(1)
            complete = joint_satisfied & (required > 1e-8) & (credit >= required - 1e-8)
            if contract.get('requires_grasp', False):
                closed = ((contract['open_min_fraction'] - aperture) /
                          (contract['open_min_fraction'] - contract['close_max_fraction'])).clamp(0, 1)
                approach = torch.where(closure_gate, .25, .25 * near * open_score)
                closure = .25 * closed * closure_gate.to(aperture.dtype)
                motion = .5 * progress * motion_gate.to(aperture.dtype)
            else:
                approach, closure = .25 * near, torch.zeros_like(aperture)
                motion = .75 * progress * motion_gate.to(aperture.dtype)
            score = approach + closure + motion
            phase = torch.where(motion_gate, 3, torch.where(aligned, 1, 0))
            extra = dict(closure_gate=closure_gate, motion_gate=motion_gate, interaction_contact=contact,
                         premature_closure=(~closure_gate & (aperture < contract['open_min_fraction'])) if contract.get('requires_grasp', False) else false,
                         authorized_joint_motion=credit, approach_reward=approach, closure_reward=closure,
                         joint_motion_reward=motion, terminal_reward=torch.where(complete, 1. - score, torch.zeros_like(score)))
        score, phase = torch.where(complete, torch.ones_like(score), score), torch.where(complete, 4, phase)
        return {"score": score.clamp(0, 1), "complete": complete,
                "details": {"phase_index": phase, "alignment_error_m": distance, "interaction_distance_m": distance,
                            "joint_error_fraction": error, "joint_progress": progress, "joint_target_satisfied": joint_satisfied, "hold_valid": hold,
                            "premature_closure": premature, "lost_hold": lost, **extra}}
    body, target = state["bodies"][constraint["subject"]], constraint["reference"]
    region = _precise_region(constraint, state)
    rotation = region["rotation"]
    local = torch.bmm(body["corners"] - region["position"].unsqueeze(1), rotation)
    half = _vector(region["half_size"], body["position"])
    margin = half * contract["region_margin_fraction"]
    lower, upper = local.amin(dim=1), local.amax(dim=1)
    if not contract.get("full_footprint", True):
        lower = upper = local.mean(dim=1)
    spill = torch.maximum(-half + margin - lower, upper - half + margin).clamp_min(0)
    horizontal = _horizontal(rotation)
    footprint_error = torch.linalg.vector_norm(torch.where(horizontal, spill, torch.zeros_like(spill)), dim=-1)
    vertical = rotation[:, 2, :].abs().argmax(dim=-1)
    sign = torch.where(rotation[:, 2, :].gather(1, vertical.unsqueeze(1)).squeeze(1) >= 0, 1., -1.)
    height_values = local.gather(2, vertical[:, None, None].expand(-1, local.shape[1], 1)).squeeze(2) * sign.unsqueeze(1)
    bottom, top = height_values.amin(dim=1), height_values.amax(dim=1)
    half_height = half.gather(1, vertical.unsqueeze(1)).squeeze(1)
    support = constraint.get("support", target)
    if op == "in_region":
        contact = _contact(state, tuple(sorted((constraint["subject"], target))), aperture)
        height_error = (-half_height - bottom).clamp_min(0)
        height_error += (top - half_height).clamp_min(0) if constraint.get("closed_volume", False) else (bottom - half_height).clamp_min(0)
    else:
        contact = _contact(state, (constraint["subject"], support), aperture, support=True)
        support_points = torch.bmm(state["bodies"][support]["corners"] - region["position"].unsqueeze(1), rotation)
        surface = (support_points.gather(2, vertical[:, None, None].expand(-1, support_points.shape[1], 1)).squeeze(2) * sign.unsqueeze(1)).amax(dim=1)
        height_error = torch.where(contact, torch.zeros_like(aperture), (bottom - surface).abs())
    finger = state["finger_contacts"][constraint["subject"]]
    free = ~(finger["left"] | finger["right"])
    witness = history.get("release_witness", false) | (~history.get("seen_grasp", false) & (aperture >= contract["release_min_fraction"]))
    released = free & witness if constraint.get("require_release", True) else torch.ones_like(free)
    settled = torch.linalg.vector_norm(body["velocity"], dim=-1) <= contract["settled_speed_m_s"]
    geometric = (footprint_error <= contract["footprint_tolerance_m"]) & (height_error <= contract["height_tolerance_m"])
    transport = hold | (geometric & contact)
    if not contract.get("carry_requires_hold", False):
        transport = torch.ones_like(transport)
    score = 1 / (1 + (footprint_error + height_error) / contract["approach_scale_m"])
    score *= torch.where(transport, 1., .25)
    if constraint.get("require_release", True):
        score *= torch.where(geometric, .75 + .25 * released.to(aperture.dtype), torch.ones_like(score))
    extra = {}
    complete = geometric & contact & released & settled
    if ordered_prerequisites(constraint):
        supported = geometric & contact
        witnessed = history.get('contract_support_witnesses', {}).get(placement_witness_key(constraint), false)
        carry_required = contract.get('carry_requires_hold', False)
        push_distance = box_distance(state['gripper']['position'], body['corners'].amin(dim=1), body['corners'].amax(dim=1))
        push_contact = ~free & (push_distance <= contract['align_tolerance_m'])
        release_gate = supported & witnessed
        alignment_ready = aligned_release_ready(constraint, state)
        alignment_witness = history.get('contract_alignment_witnesses', {}).get(placement_witness_key(constraint), false)
        release_gate = release_gate | (alignment_ready & alignment_witness)
        transport = (hold if carry_required else push_contact) | release_gate
        settling_gate = release_gate & released
        approach_reward = torch.zeros_like(aperture) if carry_required else .25 / (1 + push_distance / contract['approach_scale_m'])
        position_reward = (.75 if carry_required else .5) / (1 + (footprint_error + height_error) / contract['approach_scale_m']) * transport.to(aperture.dtype)
        release_reward = .125 * settling_gate.to(aperture.dtype)
        settling_reward = .125 * (settling_gate & settled & supported).to(aperture.dtype)
        score = approach_reward + position_reward + release_reward + settling_reward
        complete &= release_gate
        extra = dict(geometry_valid=geometric, support_witness=witnessed, transport_gate=transport,
                     alignment_release_ready=alignment_ready, alignment_release_witness=alignment_witness,
                     push_contact_gate=push_contact, approach_reward=approach_reward,
                     release_gate=release_gate, settling_gate=settling_gate, position_reward=position_reward,
                     release_reward=release_reward, settling_reward=settling_reward)
    return {"score": score.clamp(0, 1), "complete": complete,
            "details": {"phase_index": torch.where(geometric & contact & released, 4, torch.where(geometric, 3, 2)),
                        "position_error_m": footprint_error + height_error, "footprint_error_m": footprint_error,
                        "height_error_m": height_error, "support_contact": contact, "released": released,
                        "settled": settled, "hold_valid": hold, "transport_valid": transport, "lost_hold": lost, **extra}}


@torch.no_grad()
def evaluate(constraint, state, config, initial):
    """Return score[N], complete[N] and batched physical evidence metrics."""
    if constraint.get("semantics_version") == PRECISE_SEMANTICS:
        return evaluate_precise(constraint, state, config, initial)
    op = constraint["operator"]
    if op not in OPERATORS:
        raise ValueError(f"Unsupported constraint operator: {op}")
    scale, tolerance = config["position_scale_m"], config["position_tolerance_m"]
    subject = constraint["subject"]
    aperture = state["gripper"]["aperture_fraction"]
    details = {}
    if op == "joint_target":
        value = state["joints"][constraint["joint"]]
        low, high = constraint["joint_range"]
        span = high - low
        if span <= 0:
            raise ValueError("Invalid joint range")
        if constraint.get("target_interval"):
            lower, upper = constraint["target_interval"]
            error = torch.maximum(lower - value, value - upper).clamp_min(0) / span
            complete = error <= 1e-8
        else:
            error = (value - constraint["target_value"]).abs() / span
            complete = error <= config["joint_tolerance_fraction"]
        corners = state["bodies"][constraint["interaction_body"]]["corners"]
        distance = torch.linalg.vector_norm(corners - state["gripper"]["position"].unsqueeze(1), dim=-1).amin(dim=1)
        proximity = 1 / (1 + distance / scale)
        joint_score = 1 / (1 + error)
        score = torch.where(complete, joint_score, 0.8 * joint_score + 0.2 * proximity)
        details.update(joint_error_fraction=error, interaction_distance_m=distance)
    elif op == "grasp_lift":
        corners = state["bodies"][subject]["corners"]
        lower, upper = corners.amin(dim=1), corners.amax(dim=1)
        distance = box_distance(state["gripper"]["position"], lower, upper)
        near = 1 / (1 + distance / scale)
        finger = state["finger_contacts"][subject]
        bilateral = finger["left"] & finger["right"]
        history = initial["bodies"][subject]
        required = (config["lift_height_fraction"] * history["height"]).clamp_min(config["lift_height_floor_m"])
        lift = (lower[:, 2] - history["bottom_z"]).clamp_min(0)
        lift_score = torch.where(bilateral, (lift / required).clamp_max(1), torch.zeros_like(lift))
        score = 0.5 * near + 0.2 * near * (1 - aperture) + 0.3 * lift_score
        complete = bilateral & (lift >= required)
        details.update(distance_m=distance, bilateral_contact=bilateral, lift_m=lift, required_lift_m=required)
    else:
        body = state["bodies"][subject]
        points = body["corners"]
        center = points.mean(dim=1)
        target = constraint["reference"]
        contact = _contact(state, tuple(sorted((subject, target))), aperture)
        finger = state["finger_contacts"][subject]
        released = ~(finger["left"] | finger["right"])
        if constraint.get("require_release", True):
            history = initial["bodies"][subject]
            witness = history.get("release_witness", torch.zeros_like(released))
            seen = history.get("seen_grasp", torch.zeros_like(released))
            released = released & (witness | (~seen & (aperture >= config["aperture_release_fraction"])))
        else:
            released = torch.ones_like(released)
        settled = torch.linalg.vector_norm(body["velocity"], dim=-1) <= config["settled_speed_m_s"]
        if op == "directional_region":
            region = _region(constraint, state, reference_local=bool(constraint.get("reference_local_region")))
            rotation = region["rotation"]
            local = torch.bmm(rotation.transpose(1, 2), (center - region["position"]).unsqueeze(-1)).squeeze(-1)
            half = _vector(region["half_size"], center)
            error = box_distance(local, -half, half)
            contact = _contact(state, tuple(sorted((subject, constraint["support"]))), aperture)
            geometric = error <= tolerance
        elif op == "in_region":
            region = _region(constraint, state)
            rotation = region["rotation"]
            local = torch.bmm(points - region["position"].unsqueeze(1), rotation)
            half = _vector(region["half_size"], center)
            margin = half * config["region_margin_fraction"]
            spill = torch.maximum(-half + margin - local.amin(dim=1), local.amax(dim=1) - half + margin).clamp_min(0)
            spill = torch.where(_horizontal(rotation), spill, torch.zeros_like(spill))
            # The z extent of a rotated box equals sum(abs(R[z,:]) * half).
            z_extent = (rotation[:, 2, :].abs() * half).sum(dim=-1)
            floor = region["position"][:, 2] - z_extent
            height_error = (floor - points[:, :, 2].amin(dim=1)).clamp_min(0)
            if constraint.get("closed_volume", False):
                top = region["position"][:, 2] + z_extent
                height_error = height_error + (points[:, :, 2].amax(dim=1) - top).clamp_min(0)
            error = torch.linalg.vector_norm(spill, dim=-1) + height_error
            geometric = error <= tolerance
        else:
            if constraint.get("site"):
                region = state["sites"][constraint["site"]]
                rotation = region["rotation"]
                local = torch.bmm(rotation.transpose(1, 2), (center - region["position"]).unsqueeze(-1)).squeeze(-1)
                half = _vector(region["half_size"], center)
                spill = (local.abs() - half).clamp_min(0)
                xy_error = torch.linalg.vector_norm(torch.where(_horizontal(rotation), spill, torch.zeros_like(spill)), dim=-1)
                surface_z = region["position"][:, 2]
            else:
                reference = state["bodies"][target]
                rotation = reference["rotation"]
                ref_local = torch.bmm(reference["corners"] - reference["position"].unsqueeze(1), rotation)
                local = torch.bmm(rotation.transpose(1, 2), (center - reference["position"]).unsqueeze(-1)).squeeze(-1)
                spill = torch.maximum(ref_local.amin(dim=1) - local, local - ref_local.amax(dim=1)).clamp_min(0)
                xy_error = torch.linalg.vector_norm(torch.where(_horizontal(rotation), spill, torch.zeros_like(spill)), dim=-1)
                surface_z = reference["corners"][:, :, 2].amax(dim=1)
            contact = _contact(state, (subject, target), aperture, support=True)
            height_error = (points[:, :, 2].amin(dim=1) - surface_z).clamp_min(0)
            error = xy_error + torch.where(contact, torch.zeros_like(height_error), height_error)
            geometric = xy_error <= tolerance
        score = 1 / (1 + error / scale)
        if constraint.get("require_release", True):
            score = score * torch.where(released, torch.ones_like(aperture), 0.8 + 0.2 * aperture)
        complete = geometric & contact & released & settled
        details.update(position_error_m=error, support_contact=contact, released=released, settled=settled)
    torch._assert_async(torch.isfinite(score).all(), "Non-finite constraint score")
    return {"score": score.clamp(0, 1), "complete": complete, "details": details}
