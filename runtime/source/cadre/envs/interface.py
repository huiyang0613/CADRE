"""The interface between CADRE and a simulator: what a backend must provide.

Nothing in the learner, curriculum, reward programs or feedback names a simulator. They see a backend
module, a runtime with task groups, and per group a state bridge, a native-success evaluator, a reward
session and a reset curriculum. This module states that contract, and
tools/check_environment.py checks an implementation against it.

N is the number of parallel worlds of a group; every tensor below is batched over them on the group's device.

Action convention (all backends): a [N, 7] float tensor in [-1, 1]: end-effector translation (3) and
rotation (3) deltas in the robot base frame, then the gripper command, negative = open, positive = close.
"""
from __future__ import annotations

from typing import Any, Mapping, Protocol, Sequence, TypedDict, runtime_checkable

# --------------------------------------------------------------------------- the physical state

Tensor = Any  # torch.Tensor; kept untyped so this module imports without torch


class Body(TypedDict):
    position: Tensor   # [N, 3] world (environment-local) metres
    rotation: Tensor   # [N, 3, 3] body-to-world rotation matrix
    corners: Tensor    # [N, K, 3] the body's collision-bound points in world coordinates
    velocity: Tensor   # [N, 3] linear velocity, m/s


class Site(TypedDict):
    position: Tensor   # [N, 3] region centre
    rotation: Tensor   # [N, 3, 3]
    half_size: Tensor  # [N, 3] box half extents in the site frame


class Gripper(TypedDict, total=False):
    position: Tensor                     # [N, 3] tool centre point (required)
    rotation: Tensor                     # [N, 3, 3] (required)
    aperture_fraction: Tensor            # [N] opening in [0, 1], 1 = fully open (required)
    left_finger_body_position: Tensor    # [N, 3]
    right_finger_body_position: Tensor   # [N, 3]
    left_finger_body_rotation: Tensor    # [N, 3, 3]
    right_finger_body_rotation: Tensor   # [N, 3, 3]


class Robot(TypedDict):
    arm_joint_position: Tensor     # [N, J] arm joint positions, rad
    arm_joint_velocity: Tensor     # [N, J] arm joint velocities, rad/s (a static robot has all near 0)
    finger_joint_position: Tensor  # [N, F] finger joint positions in their native unit
    finger_joint_velocity: Tensor  # [N, F]


class State(TypedDict):
    """What StateBridge.snapshot() returns; reward and target programs read only this."""
    bodies: Mapping[str, Body]                 # every registry entity; may add the moving link of a registry joint
    sites: Mapping[str, Site]                  # every registry site
    joints: Mapping[str, Tensor]               # every registry joint: [N] position in its native unit
    gripper: Gripper
    robot: Robot
    finger_contacts: Mapping[str, Mapping[str, Tensor]]  # entity -> {"left","right": [N] bool, optional "<side>_force": [N, 3]}
    contacts: Mapping[tuple, Tensor]           # (entity_a, entity_b) -> [N] bool, for the declared contact pairs
    support_contacts: Mapping[tuple, Tensor]   # (subject, support) -> [N] bool: subject rests on support


# During training the framework also attaches state["action"] = {"raw", "applied"}: the [N, 7] policy command
# that produced the state, before and after clipping (cadre/framework/state.py). Backends do not provide it.
STATE_KEYS = ("bodies", "sites", "joints", "gripper", "robot", "finger_contacts", "contacts", "support_contacts")
BODY_KEYS = ("position", "rotation", "corners", "velocity")
SITE_KEYS = ("position", "rotation", "half_size")
GRIPPER_KEYS = ("position", "rotation", "aperture_fraction")
ROBOT_KEYS = ("arm_joint_position", "arm_joint_velocity", "finger_joint_position", "finger_joint_velocity")

# --------------------------------------------------------------------------- per-group components


@runtime_checkable
class StateBridge(Protocol):
    descriptor: dict   # the task's scene registry (entities, sites, joints) bound to this simulator

    def snapshot(self) -> State: ...                             # cached until invalidate()
    def observations(self, spec, state: State | None = None) -> Tensor: ...  # [N, spec.dimension]
    def invalidate(self, **kwargs) -> None: ...                  # after a step or a reset


@runtime_checkable
class NativeGoals(Protocol):
    def evaluate(self, state: State | None = None) -> Tensor: ...  # [N] bool: the task's own success
    def contacts(self) -> Mapping: ...
    def metadata(self) -> dict: ...                                 # namespace, definition, contract hash


@runtime_checkable
class TaskGroup(Protocol):
    """One task's batch of worlds. The backend attaches bridge, native_goals, reward and reset_curriculum."""
    task: dict                 # the task definition (task_id, instruction, ...)
    num_envs: int
    device: str
    step_dt: float             # seconds per control step
    episode_length_buf: Tensor  # [N] long: control steps since each world's reset

    def reset(self, ids=None) -> None: ...                # reset the given worlds (all when None)
    def native_success(self, state=None) -> Tensor: ...   # [N] bool


# Optional TaskGroup methods (the learner checks hasattr):
#   initial_id(index) -> str          identity of a world's current start state, recorded with every episode
#   failure_mask(state) -> [N] bool   worlds to end early as failed (e.g. an object fell off the table)
#   physical_snapshot() -> flat dict  full simulator state, stored with archived successes for replay


@runtime_checkable
class Runtime(Protocol):
    cfg: dict
    groups: Sequence[TaskGroup]

    def advance(self, actions: Tensor) -> None: ...   # apply [N, 7] actions for one control step
    def close(self) -> None: ...


# --------------------------------------------------------------------------- the backend module
#
# cadre/framework/backends/<name>.py provides the functions the framework calls:
#   preflight(cfg) -> dict                     no simulator: packages, data_errors, observation_spec, ...
#   initialize(cfg, descriptors=None) -> (Runtime, ObservationSpec)
#                                              opens the worlds, attaches bridge/native_goals/reward
#   render_frame(group) -> uint8 [H, W, 3]     one RGB frame of world 0, or None when the camera
#                                              produced no image this step
#   blank_frame(group) -> uint8 [H, W, 3]      a black frame of the video camera's resolution
# (Most backends also keep a task(cfg) helper that reads the task definition from the taskpack.)
#
# and its environment package provides, as the existing ones do:
#   initial_states.validate(cfg)               validation/test pools: hash-pinned, restored by state
#   reset_curriculum.validate(cfg), make(group, cfg) and STATE_BANK
#                                              the near-to-far reset bank; make() returns an object with
#                                              reset(ids, bank_indices=None), initial_id(index), level
#   native.contract(cfg)                       the hash-pinned native-success contract
#   replay.render_pending(cfg, selection)      renders archived successes (optional)
BACKEND_FUNCTIONS = ("preflight", "initialize", "render_frame", "blank_frame")


def validate_state(state, num_envs, descriptor=None):
    """Check a snapshot against the contract; return a list of problems (empty when it conforms)."""
    import torch
    problems = []

    def tensor(value, shape, name, dtype=None):
        """shape lists each dimension; None leaves that dimension's size free."""
        if not torch.is_tensor(value):
            problems.append(f"{name} is not a tensor")
            return
        if value.ndim != len(shape) or any(want is not None and got != want for got, want in zip(value.shape, shape)):
            problems.append(f"{name} has shape {tuple(value.shape)}, expected {tuple('K' if d is None else d for d in shape)}")
            return
        if dtype is not None and value.dtype != dtype:
            problems.append(f"{name} has dtype {value.dtype}, expected {dtype}")
        elif value.is_floating_point() and not bool(torch.isfinite(value).all()):
            problems.append(f"{name} is not finite")

    missing = [key for key in STATE_KEYS if key not in state]
    if missing:
        return [f"state is missing {', '.join(missing)}"]
    n = num_envs
    for name, body in state["bodies"].items():
        for key in BODY_KEYS:
            if key not in body:
                problems.append(f"bodies.{name} is missing {key}")
        tensor(body.get("position"), (n, 3), f"bodies.{name}.position")
        tensor(body.get("rotation"), (n, 3, 3), f"bodies.{name}.rotation")
        tensor(body.get("velocity"), (n, 3), f"bodies.{name}.velocity")
        tensor(body.get("corners"), (n, None, 3), f"bodies.{name}.corners")
    for name, site in state["sites"].items():
        tensor(site.get("position"), (n, 3), f"sites.{name}.position")
        tensor(site.get("rotation"), (n, 3, 3), f"sites.{name}.rotation")
        tensor(site.get("half_size"), (n, 3), f"sites.{name}.half_size")
    for name, value in state["joints"].items():
        tensor(value, (n,), f"joints.{name}")
    gripper = state["gripper"]
    for key in GRIPPER_KEYS:
        if key not in gripper:
            problems.append(f"gripper is missing {key}")
    tensor(gripper.get("position"), (n, 3), "gripper.position")
    tensor(gripper.get("rotation"), (n, 3, 3), "gripper.rotation")
    tensor(gripper.get("aperture_fraction"), (n,), "gripper.aperture_fraction")
    aperture = gripper.get("aperture_fraction")
    if torch.is_tensor(aperture) and bool(((aperture < 0) | (aperture > 1)).any()):
        problems.append("gripper.aperture_fraction leaves [0, 1]")
    robot = state["robot"]
    for key in ROBOT_KEYS:
        if key not in robot:
            problems.append(f"robot is missing {key}")
        else:
            tensor(robot[key], (n, None), f"robot.{key}")
    for entity, sides in state["finger_contacts"].items():
        for side in ("left", "right"):
            tensor(sides.get(side), (n,), f"finger_contacts.{entity}.{side}", dtype=torch.bool)
    for kind in ("contacts", "support_contacts"):
        for pair, value in state[kind].items():
            if not (isinstance(pair, tuple) and len(pair) == 2):
                problems.append(f"{kind} key {pair!r} is not an entity pair")
            tensor(value, (n,), f"{kind}.{pair}", dtype=torch.bool)
    if descriptor is not None:
        entities = set(descriptor.get("entities", {}))
        sites = {s for e in descriptor.get("entities", {}).values() for s in e.get("sites", {})}
        joints = {j for e in descriptor.get("entities", {}).values() for j in e.get("joints", {})}
        links = {j.get("body_name") for e in descriptor.get("entities", {}).values()
                 for j in e.get("joints", {}).values()} - {None}
        if not entities <= set(state["bodies"]) <= entities | links:
            problems.append(f"bodies {sorted(state['bodies'])} are not the registry entities {sorted(entities)}"
                            f" plus links of registry joints {sorted(links)}")
        if not sites <= set(state["sites"]):
            problems.append(f"registry sites {sorted(sites - set(state['sites']))} are missing from the state")
        if set(state["joints"]) != joints:
            problems.append(f"joints {sorted(state['joints'])} differ from the registry joints {sorted(joints)}")
        if not entities <= set(state["finger_contacts"]):
            problems.append("finger_contacts does not cover every entity")
    return problems
