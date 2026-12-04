"""Versioned policy layouts, independent of reward and evidence snapshots."""

from __future__ import annotations

from dataclasses import asdict, dataclass

JOINT_PROFILE = "task_entity_sites_joints_v1"
JOINT_VERSION = "cadre.task_entity_sites_joints.v1"


def validate_observation_config(configuration, task_ids):
    """Require explicit ordered entity bindings when a configuration is given."""
    if configuration is None:
        return {"profile": "full_scene_v1"}
    if not isinstance(configuration, dict):
        raise ValueError("Policy observation must be an object")
    profile = configuration.get("profile")
    if profile == "full_scene_v1" and set(configuration) == {"profile"}:
        return dict(configuration)
    fields = {"profile", "entities_by_task"}
    if profile in {"task_entity_sites_v1", JOINT_PROFILE}:
        fields.add("sites_by_task")
    if profile == JOINT_PROFILE:
        fields.add("joints_by_task")
    if profile not in {"task_entity_poses_v1", "task_entity_sites_v1", JOINT_PROFILE} or set(configuration) != fields:
        raise ValueError("Unknown policy observation profile or fields")
    bindings = configuration["entities_by_task"]
    if not isinstance(bindings, dict) or set(bindings) != set(task_ids):
        raise ValueError("Observation bindings must cover exactly the selected tasks")
    for task, names in bindings.items():
        if (not isinstance(names, list) or not names
                or any(not isinstance(name, str) or not name.strip() for name in names)
                or len(set(names)) != len(names)):
            raise ValueError(f"Observation entities must be distinct nonempty names: {task}")
    result = {"profile": profile, "entities_by_task": {k: list(v) for k, v in bindings.items()}}
    for kind in ("sites", "joints"):
        key = kind + "_by_task"
        if key not in fields:
            continue
        values = configuration[key]
        if not isinstance(values, dict) or set(values) != set(task_ids):
            raise ValueError(f"Observation {kind[:-1]} bindings must cover exactly the selected tasks")
        for task, names in values.items():
            if (not isinstance(names, list)
                    or any(not isinstance(name, str) or not name.strip() for name in names)
                    or len(set(names)) != len(names)):
                raise ValueError(f"Observation {kind} must be distinct nonempty names: {task}")
        result[key] = {k: list(v) for k, v in values.items()}
    return result


def decomposition_bindings(descriptor):
    """Entities, sites and joints the decomposition's constraints reference, in first-use order.

    The gripper is not an entity; the robot state is always observed.
    """
    entities, sites, joints = [], [], []
    def add(values, name):
        if name not in values:
            values.append(name)
    for constraint in [s["constraint"] for s in descriptor["stages"]] + descriptor["final_constraints"]:
        for key in ("subject", "reference"):
            if constraint.get(key) in descriptor["entities"]:
                add(entities, constraint[key])
        if constraint.get("site"):
            add(sites, constraint["site"])
        if constraint.get("joint"):
            add(joints, constraint["joint"])
    if not entities:
        raise ValueError("The decomposition references no scene entity: " + descriptor["task_id"])
    return entities, sites, joints


def decomposition_observation(descriptors):
    """One rule for every task: robot state plus what the shared decomposition references."""
    config = {"profile": JOINT_PROFILE, "entities_by_task": {}, "sites_by_task": {}, "joints_by_task": {}}
    for task, descriptor in descriptors.items():
        entities, sites, joints = decomposition_bindings(descriptor)
        config["entities_by_task"][task] = entities
        config["sites_by_task"][task] = sites
        config["joints_by_task"][task] = joints
    return config


def entity_order(descriptor):
    return sorted(descriptor["entities"], key=lambda name: (descriptor["entities"][name]["category"], name))


def observation_names(descriptor):
    entities = entity_order(descriptor)
    sites, joints = [], []
    for name in entities:
        metadata = descriptor["entities"][name]
        sites.extend(sorted(metadata.get("sites", {})))
        joints.extend(sorted(metadata.get("joints", {})))
    return entities, sites, joints


@dataclass(frozen=True)
class ObservationSpec:
    max_entities: int
    max_sites: int
    max_joints: int
    arm_joints: int = 7
    gripper_joints: int = 2
    version: str = "cadre.state_observation.v1"
    entity_bindings: tuple = ()
    site_bindings: tuple = ()
    joint_bindings: tuple = ()

    def __post_init__(self):
        if min(self.max_entities, self.max_sites, self.max_joints) < 0:
            raise ValueError("Observation capacities cannot be negative")
        if self.arm_joints != 7 or self.gripper_joints != 2:
            raise ValueError("The current action/control contract supports one Panda only")
        if self.entity_bindings and self.version not in {"cadre.task_entity_poses.v1", "cadre.task_entity_sites.v1", JOINT_VERSION}:
            raise ValueError("Unknown task observation schema")
        if self.version == JOINT_VERSION and (not self.entity_bindings or not (
                {t for t, _ in self.entity_bindings} == {t for t, _ in self.site_bindings} == {t for t, _ in self.joint_bindings})):
            raise ValueError("Task entity/site/joint observations require bindings for the same tasks")
        if self.joint_bindings and self.version != JOINT_VERSION:
            raise ValueError("Explicit joint bindings require the task entity/site/joint schema")
        if self.entity_bindings and self.version == "cadre.task_entity_poses.v1" and (
                self.max_sites or self.max_joints or self.site_bindings):
            raise ValueError("Task entity poses exclude site and articulation slots")
        if self.version == "cadre.task_entity_sites.v1" and (
                not self.entity_bindings or self.max_joints
                or {t for t, _ in self.entity_bindings} != {t for t, _ in self.site_bindings}):
            raise ValueError("Task entity/site observations require matching bindings and no articulation slots")
        if self.site_bindings and self.version not in {"cadre.task_entity_sites.v1", JOINT_VERSION}:
            raise ValueError("Explicit site bindings require the task entity/site schema")

    @classmethod
    def from_descriptors(cls, descriptors, configuration=None):
        descriptors = list(descriptors)
        if not descriptors:
            raise ValueError("Cannot construct an observation spec from an empty catalog")
        config = validate_observation_config(configuration, [d["task_id"] for d in descriptors])
        if config["profile"] in {"task_entity_poses_v1", "task_entity_sites_v1"}:
            bindings = tuple((task, tuple(names)) for task, names in sorted(config["entities_by_task"].items()))
            with_sites = config["profile"] == "task_entity_sites_v1"
            sites = tuple((task, tuple(names)) for task, names in sorted(config.get("sites_by_task", {}).items()))
            spec = cls(max(len(names) for _, names in bindings),
                       max((len(names) for _, names in sites), default=0), 0,
                       version="cadre.task_entity_sites.v1" if with_sites else "cadre.task_entity_poses.v1",
                       entity_bindings=bindings, site_bindings=sites)
            for descriptor in descriptors:
                spec.validate_descriptor(descriptor)
            return spec
        if config["profile"] == JOINT_PROFILE:
            bound = {kind: tuple((task, tuple(names)) for task, names in sorted(config[kind + "_by_task"].items()))
                     for kind in ("entities", "sites", "joints")}
            spec = cls(*(max((len(names) for _, names in bound[kind]), default=0) for kind in ("entities", "sites", "joints")),
                       version=JOINT_VERSION, entity_bindings=bound["entities"],
                       site_bindings=bound["sites"], joint_bindings=bound["joints"])
            for descriptor in descriptors:
                spec.validate_descriptor(descriptor)
            return spec
        sizes = [tuple(map(len, observation_names(d))) for d in descriptors]
        return cls(*(max(size[i] for size in sizes) for i in range(3)))

    def names(self, descriptor):
        if not self.entity_bindings:
            return observation_names(descriptor)
        names = dict(self.entity_bindings).get(descriptor["task_id"])
        if names is None:
            raise ValueError("No observation entity binding for task: " + descriptor["task_id"])
        missing = set(names) - set(descriptor["entities"])
        if missing:
            raise ValueError("Unknown observation entities: " + ", ".join(sorted(missing)))
        sites = list(dict(self.site_bindings).get(descriptor["task_id"], ()))
        available_sites = {site for metadata in descriptor["entities"].values()
                           for site in metadata.get("sites", {})}
        missing_sites = set(sites) - available_sites
        if missing_sites:
            raise ValueError("Unknown observation sites: " + ", ".join(sorted(missing_sites)))
        joints = list(dict(self.joint_bindings).get(descriptor["task_id"], ()))
        available_joints = {joint for metadata in descriptor["entities"].values()
                            for joint in metadata.get("joints", {})}
        missing_joints = set(joints) - available_joints
        if missing_joints:
            raise ValueError("Unknown observation joints: " + ", ".join(sorted(missing_joints)))
        return list(names), sites, joints

    @property
    def dimension(self):
        # q, qvel, end-effector xyz + rotation's first two columns, gripper q.
        robot = 2 * self.arm_joints + 9 + self.gripper_joints
        # Entity xyz, rotation6, valid; site xyz, rotation6, half-size, valid;
        # scalar articulation q normalized by model range, valid.
        return robot + 10 * self.max_entities + 13 * self.max_sites + 2 * self.max_joints

    def validate_descriptor(self, descriptor):
        actual = tuple(map(len, self.names(descriptor)))
        capacities = (self.max_entities, self.max_sites, self.max_joints)
        if any(n > cap for n, cap in zip(actual, capacities)):
            raise ValueError(f"Task observation {actual} exceeds checkpoint capacities {capacities}")

    def to_dict(self):
        result = asdict(self)
        result.pop("entity_bindings")  # Bindings are not part of the serialized checkpoint metadata.
        result.pop("site_bindings")
        result.pop("joint_bindings")
        result.update(dimension=self.dimension, entity_fields=["position_world_m:3", "rotation_columns:6", "valid:1"],
                      site_fields=["position_world_m:3", "rotation_columns:6", "half_size_m:3", "valid:1"],
                      joint_fields=["normalized_position:1", "valid:1"],
                      robot_fields=["arm_qpos:7", "arm_qvel:7", "eef_position_world_m:3", "eef_rotation_columns:6", "gripper_qpos:2"],
                      slot_order="entity_category_then_name; sites_and_joints_within_entity_sorted",
                      excluded_policy_fields=["contact_truth", "native_success", "reward_stage", "reward_terms"],
                      geometry_source="simulator_ground_truth; real deployment requires perception estimates",
                      sim_to_real_status="Geometric states are simulator observations; real perception/calibration not yet implemented.")
        if self.entity_bindings:
            with_sites = self.version == "cadre.task_entity_sites.v1"
            result.update(profile="task_entity_sites_v1" if with_sites else "task_entity_poses_v1",
                          entities_by_task={task: list(names) for task, names in self.entity_bindings},
                          joint_fields=[],
                          slot_order=("robot_then_explicit_task_entities_then_sites; zero_pad_with_valid_mask"
                                      if with_sites else "robot_then_explicit_task_entity_order; zero_pad_with_valid_mask"))
            if with_sites:
                result["sites_by_task"] = {task: list(names) for task, names in self.site_bindings}
            else:
                result["site_fields"] = []
            if self.version == JOINT_VERSION:
                result.update(profile=JOINT_PROFILE, joint_fields=["normalized_position:1", "valid:1"],
                              sites_by_task={task: list(names) for task, names in self.site_bindings},
                              joints_by_task={task: list(names) for task, names in self.joint_bindings},
                              site_fields=["position_world_m:3", "rotation_columns:6", "half_size_m:3", "valid:1"],
                              slot_order="robot_then_explicit_task_entities_then_sites_then_joints; zero_pad_with_valid_mask")
        return result


def rotation6(rotation):
    """First two rotation columns, in the same order for all tasks."""
    return rotation[..., :2].transpose(-1, -2).flatten(-2)
