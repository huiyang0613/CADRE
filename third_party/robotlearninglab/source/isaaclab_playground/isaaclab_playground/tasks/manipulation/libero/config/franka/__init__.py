# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
import gymnasium as gym
import os
from pathlib import Path
import threading


##
# Register Gym environments.
##


##
# Replay demo from Libero Dataset
# use JointPositionController
##
gym.register(
    id="Isaac-Libero-Franka-Replay-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.franka_libero_env_cfg:JointPositionLiberoEnvCfg",
    },
    disable_env_checker=True,
)


# Stable task-specific registrations.  The upstream environment selects its
# task through process environment variables, which makes a bare Gym ID
# ambiguous.  These zero-argument factories scope those variables to config
# construction and restore the caller's environment afterwards.
_SUITE_TOKENS = {
    "libero_10": "Libero10",
    "libero_goal": "LiberoGoal",
    "libero_object": "LiberoObject",
    "libero_spatial": "LiberoSpatial",
}
_TASK_CONFIG_LOCK = threading.RLock()
_VENDOR_ROOT = next(
    parent
    for parent in Path(__file__).resolve().parents
    if (parent / "benchmarks" / "datasets" / "libero" / "config").is_dir()
)
_PROJECT_ROOT = _VENDOR_ROOT.parent.parent
_CONFIG_DIR = _VENDOR_ROOT / "benchmarks" / "datasets" / "libero" / "config"
_ASSETS_DIR = _PROJECT_ROOT / "datasets" / "RobotLearningLab_Dataset" / "libero" / "USD"


def _make_task_cfg_factory(config_class_name: str, suite: str, task_id: int):
    def task_cfg_factory():
        from . import franka_libero_env_cfg

        scoped_values = {
            "LIBERO_CONFIG_DIR": str(_CONFIG_DIR),
            "LIBERO_ASSETS_DATA_DIR": str(_ASSETS_DIR),
            "LIBERO_TASK_SUITE": suite,
            "LIBERO_TASK_ID": str(task_id),
            "USE_RELATIVE_MODE": "False",
        }
        with _TASK_CONFIG_LOCK:
            previous = {key: os.environ.get(key) for key in scoped_values}
            os.environ.update(scoped_values)
            try:
                return getattr(franka_libero_env_cfg, config_class_name)()
            finally:
                for key, value in previous.items():
                    if value is None:
                        os.environ.pop(key, None)
                    else:
                        os.environ[key] = value

    task_cfg_factory.__name__ = f"make_{suite}_task{task_id}_{config_class_name}"
    task_cfg_factory.__qualname__ = task_cfg_factory.__name__
    return task_cfg_factory


REGISTERED_LIBERO_TASKS = {}
_CONTROLLER_CONFIGS = {
    "Replay": "JointPositionLiberoEnvCfg",
    "Replay-Camera": "JointPositionLiberoCameraEnvCfg",
    "IK-Abs-State": "AbsIKLiberoEnvCfg",
    "IK-Abs": "AbsIKLiberoCameraEnvCfg",
}
for _suite, _suite_token in _SUITE_TOKENS.items():
    for _task_id in range(10):
        _task_key = f"{_suite}/task{_task_id}"
        REGISTERED_LIBERO_TASKS[_task_key] = {}
        for _controller_token, _config_class_name in _CONTROLLER_CONFIGS.items():
            _env_id = f"Isaac-{_suite_token}-Task{_task_id}-Franka-{_controller_token}-v0"
            gym.register(
                id=_env_id,
                entry_point="isaaclab.envs:ManagerBasedRLEnv",
                kwargs={
                    "env_cfg_entry_point": _make_task_cfg_factory(
                        _config_class_name, _suite, _task_id
                    ),
                },
                disable_env_checker=True,
            )
            REGISTERED_LIBERO_TASKS[_task_key][_controller_token] = _env_id

##
# Replay demo from Libero Dataset
# use JointPositionController, with camera
##
gym.register(
    id="Isaac-Libero-Franka-Replay-Camera-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.franka_libero_env_cfg:JointPositionLiberoCameraEnvCfg",
    },
    disable_env_checker=True,
)


##
# Replay demo from Libero Dataset
# use DiffIKController
##
gym.register(
    id="Isaac-Libero-Franka-IK-Abs-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.franka_libero_env_cfg:AbsIKLiberoCameraEnvCfg",
    },
    disable_env_checker=True,
)

# Project integration variant: the same absolute IK controller and scene without
# the two 512x512 camera sensors.  CADRE observes canonical state,
# so this keeps replay/training headless and avoids unnecessary RTX allocation.
gym.register(
    id="Isaac-Libero-Franka-IK-Abs-State-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.franka_libero_env_cfg:AbsIKLiberoEnvCfg",
    },
    disable_env_checker=True,
)

##
# Replay demo from Libero Dataset
# use OperationalSpaceController
##
gym.register(
    id="Isaac-Libero-Franka-OscPose-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.franka_libero_env_cfg:OscPoseLiberoCameraEnvCfg",
    },
    disable_env_checker=True,
)
