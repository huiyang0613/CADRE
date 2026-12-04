"""Shared helpers for offline tools that open one task's Isaac scene.

The scene configuration starts from the method profile (configs/method/cadre_v1.json)
with the simulator settings tools/prepare_config.py freezes for a LIBERO taskpack
(controller, horizon, PhysX capacities from task_settings.json, render size); only the
task's taskpack paths, the world count and rendering change. No curriculum, feedback,
policy or reward runs.
"""
from __future__ import annotations

from contextlib import contextmanager
import copy
import json
import os
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
ROOT = Path(__file__).resolve().parents[1]
METHOD = ROOT/'configs/method/cadre_v1.json'
os.environ.setdefault('CADRE_ROOT', str(PROJECT))
os.environ.setdefault('OMNI_KIT_ACCEPT_EULA', 'YES')
for entry in (ROOT/'runtime/source', PROJECT/'third_party/robotlearninglab/source/isaaclab_playground'):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))


def rel(path):
    return str(Path(path).resolve().relative_to(PROJECT))


def scene_config(taskpack, output, envs, *, render=False, device='cuda:0'):
    taskpack = Path(taskpack).resolve()
    bundle = json.loads((taskpack/'inputs/task_bundle.json').read_text())
    settings = json.loads((taskpack/'inputs/task_settings.json').read_text())
    cfg = copy.deepcopy(json.loads(METHOD.read_text()))
    cfg.pop('_comment', None)
    cfg['schema_version'] = 'cadre.experiment.v3'
    # The same simulator settings tools/prepare_config.py freezes for a LIBERO taskpack.
    cfg.update(simulation_backend='isaac_physx', controller='osc_relative', horizon=settings['horizon'],
               physics=settings['physics'],
               dataset_root=os.environ.get('CADRE_DATA_ROOT', 'data') + '/RobotLearningLab_Dataset')
    cfg.update(tasks=[bundle['task_id']], task_config_root=rel(taskpack/'inputs/task_configs'),
               descriptor_root=rel(taskpack/'source/cadre_libero/configs/descriptors'),
               reward_config=rel(taskpack/'inputs/reward_config.json'), initial_descriptors=None,
               output=str(Path(output).resolve()), envs_per_task=envs, device=device, expected_world_size=1,
               supplemental_task_configs=[rel(taskpack/bundle['supplemental_task_config'])]
                                         if bundle.get('supplemental_task_config') else [])
    cfg['success'] = {'mode': 'mujoco_libero_v1', 'contract': rel(taskpack/'inputs/native_success.json')}
    cfg['render']['enabled'] = render
    cfg['curriculum'] = {'enabled': False}
    cfg['feedback']['enabled'] = False
    cfg['policy']['observation'] = None
    cfg.pop('agent_runtime', None)
    return cfg


@contextmanager
def isaac_app(cfg, *, cameras=False):
    """Headless Kit; outputs must be written before exit (fast shutdown skips flushes)."""
    from isaaclab.app import AppLauncher
    log = Path(cfg['output'])/'kit.log'
    log.parent.mkdir(parents=True, exist_ok=True)
    launcher = AppLauncher({'headless': True, 'device': cfg['device'], 'enable_cameras': cameras,
                            'distributed': False, 'multi_gpu': False, 'fast_shutdown': True,
                            'kit_args': f'--/validate/p2p/enabled=false --/validate/iommu/enabled=false --/log/file={log}'})
    try:
        yield launcher
    except BaseException:
        import traceback
        (Path(cfg['output'])/'failed.json').write_text(json.dumps({'traceback': traceback.format_exc()}, indent=2))
        traceback.print_exc(); sys.stderr.flush()
        os._exit(1)
    finally:
        launcher.app.close()


def open_scene(cfg):
    """IsaacRuntime with a state bridge per group; the reward and policy are not built."""
    from cadre_libero.runtime import IsaacRuntime
    from cadre_libero.bridge import StateBridge
    runtime = IsaacRuntime(cfg)
    for group in runtime.groups:
        group.bridge = StateBridge(group, cfg)
    return runtime
