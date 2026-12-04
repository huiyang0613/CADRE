# RobotLearningLab LIBERO environments (vendored)

This snapshot of the RobotLearningLab `isaaclab_playground` extension provides the 40 LIBERO environments
(`libero_10`, `libero_goal`, `libero_object` and `libero_spatial`) on Isaac Lab 2.3. CADRE loads it through
`PYTHONPATH`; it needs no installation. Provenance, the upstream commit and the local integration changes are
listed in `UPSTREAM.md`; the license is in `LICENSE`.

Each suite/task pair has stable Gym IDs that do not depend on the `LIBERO_TASK_SUITE` or `LIBERO_TASK_ID`
environment variables, for example:

- `Isaac-Libero10-Task9-Franka-Replay-v0`
- `Isaac-Libero10-Task9-Franka-Replay-Camera-v0`
- `Isaac-Libero10-Task9-Franka-IK-Abs-State-v0`
- `Isaac-Libero10-Task9-Franka-IK-Abs-v0`

Replace `Libero10` with `LiberoGoal`, `LiberoObject` or `LiberoSpatial`, and select `Task0` through `Task9`.
Importing `isaaclab_playground` after `AppLauncher` installs all registrations.

`benchmarks/datasets/libero/config/` holds the four suite configurations; the package locates its configuration
directory through this path. CADRE's runtime passes each task's frozen configuration and the USD asset directory
(`data/RobotLearningLab_Dataset/libero/USD`) explicitly.
