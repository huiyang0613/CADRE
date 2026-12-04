# RobotLearningLab LIBERO environment snapshot

This directory contains the small, self-contained LIBERO environment extension
needed by CADRE.  It is vendored because the original GitHub repository is
currently not publicly cloneable.

## Provenance

- Original repository remote recorded in the recovered Git metadata:
  `git@github.com:nvidia-china-sae/RobotLearningLab.git`
- Upstream branch: `update/2.3.0`
- Upstream commit: `63c7283f6b987668014d32ec71ae80e096e42afd`
- Commit subject: `fixes bugs in libero TaskEnvCfg and .json config (#34)`
- Source snapshot recovered from the publicly pullable container image:
  `vemlp-cn-shanghai.cr.volces.com/preset-images/verl_vla:preview_vla_0.1`
- Container layer containing `/root/RobotLearningLab`:
  `sha256:ede7821c786ef6fb61a99ef38d01f038e9092fda733f356469c90a536722fb15`
- License: BSD-3-Clause; the upstream `LICENSE` is included unchanged.

The USD assets were checked against the public `NathanWu7/Isaaclab_Libero`
release used by Tabero and were byte-identical. CADRE ships the subset its tasks
load under `data/RobotLearningLab_Dataset/libero/USD` (see `data/README.md`).

## Included upstream paths

- `source/isaaclab_playground/`
- `benchmarks/datasets/libero/config/` (the four LIBERO suite configurations; the
  package locates its configuration directory through this path)
- `scripts/tools/replay_demos.py`

## Local compatibility changes

The task semantics, assets, reset logic, success predicate, controller type,
and action mapping are unchanged.  CADRE makes the following narrow,
documented integration changes:

1. OpenXR/keyboard/spacemouse imports and teleoperation device construction are
   lazy behind `ROBOTLEARNINGLAB_ENABLE_TELEOP=1`.  Headless replay and training
   therefore do not import optional OpenXR/Pinocchio dependencies.
2. `Isaac-Libero-Franka-IK-Abs-State-v0` is registered as a camera-free variant
   of the original absolute differential-IK environment.  It uses the same
   scene, action controller, reset logic, and success predicate.  The original
   camera environment `Isaac-Libero-Franka-IK-Abs-v0` remains registered.
3. The extension root registers only the included LIBERO task family instead
   of recursively importing unrelated packages.  It is used via `PYTHONPATH`,
   avoiding the upstream `setup.py` package-discovery limitation.
4. The upstream commit's microwave-door friction remains `0.2` by default but
   can be overridden with `LIBERO_MICROWAVE_DOOR_FRICTION` for replay-mismatch
   diagnosis.  The wrapper records the effective value in every report.
5. The LIBERO replay robot restores the dataset-production/Tabero high-PD
   profile (shoulder and forearm `8000/800`, hand `2000/100`).  The generic
   Isaac Lab 2.3 high-PD config otherwise supplies only `400/80` for the arm.
   The replay wrapper also requests PhysX CCD before environment construction
   and records the requested profile in its report; GPU PhysX may ignore the
   request, so runtime effectiveness is not inferred from the config value.
   The independent reference is Tabero commit
   `56a3b9055bfe7dc157583cc10e121c7a7781cf8f`.
6. All 40 suite/task pairs receive stable task-specific Gym IDs.  Their config
   factories scope the upstream environment-variable selection to configuration
   construction, then restore the caller's environment.  Four variants are
   registered per task: joint replay, joint replay with cameras, absolute IK
   state-only, and absolute IK with cameras.  This changes registration and
   configuration selection only; scene/task semantics remain upstream.

The public Tabero implementation at commit
`56a3b9055bfe7dc157583cc10e121c7a7781cf8f` is an independent reference for the
same Isaac-LIBERO task family and supports Isaac Sim 5.1 / Isaac Lab 2.3.
