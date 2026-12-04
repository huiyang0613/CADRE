"""Offline helpers for official Isaac Lab task scenes; no reward, policy, demonstrations or model calls."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT
os.environ.setdefault('CADRE_ROOT', str(PROJECT))
os.environ.setdefault('OMNI_KIT_ACCEPT_EULA', 'YES')
sys.path.insert(0, str(ROOT/'runtime/source'))
sys.path.insert(1, str(PROJECT/'third_party/robotlearninglab/source/isaaclab_playground'))
sys.path.insert(2, str(ROOT/'tools'))


def sha(filename):
    return hashlib.sha256(Path(filename).read_bytes()).hexdigest()


def rel(filename):
    return str(Path(filename).resolve().relative_to(PROJECT))


def write(filename, value):
    filename = Path(filename)
    filename.parent.mkdir(parents=True, exist_ok=True)
    filename.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def scene_config(output, envs, *, horizon, device='cuda:0', render=False, size=384, seed=42, physics=None, cubes=None):
    """The runtime fields the Isaac Lab adapter reads; no learner settings. cubes=None keeps all three."""
    from cadre_isaaclab.scene import TASK
    cfg = {'tasks': [TASK], 'envs_per_task': envs, 'device': device, 'seed': seed, 'horizon': horizon,
           'output': str(Path(output).resolve()), 'physics': physics or {},
           'render': {'enabled': render, 'width': size, 'height': size}}
    if cubes is not None:
        cfg['stack_cubes'] = list(cubes)
    return cfg


def contract_cubes(contract):
    """The cubes a frozen environment contract declares, in the official order."""
    from cadre_isaaclab.scene import ALL_CUBES
    return [cube for cube in ALL_CUBES if cube in contract['native']['objects']]


class NoReward:
    """Group resets refresh the reward session; offline tools have none."""
    def reset(self, *args, **kwargs):
        pass


def open_scene(cfg, descriptor=None, definition=None):
    """IsaacLabRuntime with a state bridge when a registry is given; reward and policy are not built."""
    from cadre_isaaclab.runtime import IsaacLabRuntime
    from cadre_isaaclab.scene import TASK
    runtime = IsaacLabRuntime(cfg, definition or {'task_id': TASK})
    group = runtime.groups[0]
    if descriptor is not None:
        from cadre_isaaclab.bridge import StateBridge
        group.bridge = StateBridge(group, descriptor)
        group.reward = NoReward()
    return runtime


def zero_action(group, *, gripper_open=True):
    """CADRE action: zero end-effector motion, gripper open (negative) or closed."""
    import torch
    action = torch.zeros((group.num_envs, 7), device=group.device)
    action[:, -1] = -1. if gripper_open else 1.
    return action
