"""Pinned MuJoCo LIBERO goals on Isaac states, independent of editable rewards.

The predicate arithmetic is shared with cadre.envs.goals.
Only frame/contact/joint bindings are supplied here; PhysX is still a different
simulator and the metadata deliberately does not claim benchmark equivalence.
"""
from __future__ import annotations

import hashlib
import math

import torch

from cadre.envs.goals import GoalTerm, NativeGoalEvaluator
from cadre.framework.config import path, read, digest

NAMESPACE = "LIBERO MuJoCo predicates v1 on Isaac PhysX states"
# The subject must also be at rest, so a release while it falls through the
# region does not count. Instantaneous, so repeated evaluation of a step agrees.
SETTLED_RELEASE = "released_settled_v1"


def validate_release_requirement(definition):
    if "release_requirement" not in definition:
        return
    requirement = definition["release_requirement"]
    fields = {"policy_id", "subject", "min_aperture_fraction", "require_no_finger_contact", "max_subject_speed"}
    if not isinstance(requirement, dict) or set(requirement) != fields:
        raise ValueError("Release requirement needs an explicit subject, aperture, contact and speed rule")
    threshold, speed = requirement["min_aperture_fraction"], requirement["max_subject_speed"]
    subjects = {term["subject"] for term in definition["terms"]}
    if (requirement["policy_id"] != SETTLED_RELEASE
            or not isinstance(requirement["subject"], str)
            or requirement["subject"] not in subjects
            or requirement["require_no_finger_contact"] is not True
            or type(threshold) not in (int, float) or not math.isfinite(threshold) or not 0 < threshold <= 1
            or type(speed) not in (int, float) or not math.isfinite(speed) or not 0 < speed <= 1):
        raise ValueError("Invalid gripper-release requirement")


def released(state, requirement):
    """Measured opening, bilateral contact loss and a subject at rest; commands alone do not count."""
    aperture = state["gripper"]["aperture_fraction"]
    fingers = state["finger_contacts"][requirement["subject"]]
    speed = state["bodies"][requirement["subject"]]["velocity"].norm(dim=-1)
    return ((aperture >= requirement["min_aperture_fraction"]) & ~fingers["left"] & ~fingers["right"]
            & (speed <= requirement["max_subject_speed"]))


def contract(cfg):
    value = read(cfg["success"]["contract"])
    schema = value["schema_version"]
    if schema not in {"cadre.isaac_native_success.v1", "cadre.isaac_native_success.v2"}:
        raise ValueError("Unsupported native success contract")
    if schema == "cadre.isaac_native_success.v2":
        if not isinstance(value.get("namespace"), str) or value["namespace"] in ("", NAMESPACE):
            raise ValueError("Extended success needs a distinct evaluation namespace")
        if not any("release_requirement" in task for task in value["tasks"].values()):
            raise ValueError("Extended success contract has no additional requirement")
    for definition in value["tasks"].values():
        if "release_requirement" in definition and schema != "cadre.isaac_native_success.v2":
            raise ValueError("Gripper release requires a new versioned success contract")
        validate_release_requirement(definition)
    for filename, expected in value["source_sha256"].items():
        if hashlib.sha256(path(filename).read_bytes()).hexdigest() != expected:
            raise ValueError("Pinned native predicate source changed: " + filename)
    for task in cfg["tasks"]:
        if task not in value["tasks"]:
            raise ValueError("No native goal binding for " + task)
    return value


def native_state(state, definition):
    """Build evaluation-only sites; never use the reward's approximate regions."""
    sites = {}
    for name, binding in definition["sites"].items():
        body = state["bodies"][binding["body"]]
        p, r = body["position"], body["rotation"]
        local = torch.as_tensor(binding["position"], dtype=p.dtype, device=p.device)
        rotation = torch.as_tensor(binding["rotation"], dtype=p.dtype, device=p.device)
        sites[name] = {"position": p + (r @ local[..., None]).squeeze(-1),
                       "rotation": r @ rotation}
    return {**state, "sites": sites}


class IsaacNativeGoals:
    def __init__(self, cfg, group):
        self.contract = contract(cfg)
        self.definition = self.contract["tasks"][group.task["task_id"]]
        self.evaluator = NativeGoalEvaluator([GoalTerm(**t) for t in self.definition["terms"]])
        self.group = group
        self.sensors = {}
        for a, b in self.evaluator.contact_pairs:
            names = [f"contact_{a}_{b}", f"contact_{b}_{a}"]
            found = [group.scene.sensors[n] for n in names if n in group.scene.sensors]
            if len(found) != 1:
                raise ValueError(f"Native contact pair has no unique sensor: {a}, {b}")
            self.sensors[(a, b)] = found[0]

    def contacts(self):
        result = {}
        for pair, sensor in self.sensors.items():
            # Use contact occurrence, as robosuite.check_contact does, instead
            # of conflating a force threshold with the existence of contact.
            _, _, _, _, counts, _ = sensor.contact_physx_view.get_contact_data(dt=self.group.physics_dt)
            result[pair] = (counts.reshape(self.group.num_envs, -1) > 0).any(-1)
        return result

    def evaluate(self, state):
        contacts = state["native_contacts"] if "native_contacts" in state else self.contacts()
        success = self.evaluator.evaluate(native_state(state, self.definition), contacts)
        requirement = self.definition.get("release_requirement")
        if requirement is not None:
            success &= released(state, requirement)
        return success

    def metadata(self):
        return {"namespace": self.contract["namespace"], "contract_sha256": digest(self.contract),
                "definition": self.definition, "contact_semantics": self.contract["contact_semantics"],
                "full_simulator_parity_validated": False}


def apply_joint_limits(cfg, group):
    """Opt-in original range: WhiteCabinet.close requires strictly positive q.

    The imported USD's upper stop at zero would make that predicate unreachable.
    Restore the original XML range for the selected joint, without changing USD
    files on disk.
    """
    definition = contract(cfg)["tasks"][group.task["task_id"]]
    for owner, joints in definition["joint_limits"].items():
        asset = group.scene[owner]
        for name, interval in joints.items():
            ids = asset.find_joints(name)[0]
            if len(ids) != 1:
                raise ValueError("Ambiguous native limit joint: " + name)
            limits = torch.tensor(interval, device=group.device).expand(group.num_envs, 1, 2).clone()
            asset.write_joint_position_limit_to_sim(limits, joint_ids=ids)
