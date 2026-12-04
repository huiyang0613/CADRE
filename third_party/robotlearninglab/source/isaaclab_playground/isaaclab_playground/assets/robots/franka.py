# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration for the Franka Emika robots.

The following configurations are available:

* :obj:`FRANKA_PANDA_HIGH_PD_WITH_GSMINI_CFG`: Franka Emika Panda robot with Panda hand with stiffer PD control and Gelsight tactile sensor
* :obj:`FRANKA_PANDA_LIBERO_HIGH_PD_CFG`: Franka Emika Panda robot with Panda hand with stiffer PD control for LIBERO task

Reference: https://github.com/frankaemika/franka_ros
"""

from isaaclab_assets.robots.franka import FRANKA_PANDA_HIGH_PD_CFG

##
# Configuration
##

FRANKA_PANDA_LIBERO_HIGH_PD_CFG = FRANKA_PANDA_HIGH_PD_CFG.copy()
FRANKA_PANDA_LIBERO_HIGH_PD_CFG.spawn.activate_contact_sensors = True
FRANKA_PANDA_LIBERO_HIGH_PD_CFG.spawn.rigid_props.disable_gravity = True
FRANKA_PANDA_LIBERO_HIGH_PD_CFG.init_state.joint_pos = {
    "panda_joint1": 0.0,
    "panda_joint2": -0.569,
    "panda_joint3": 0.0,
    "panda_joint4": -2.810,
    "panda_joint5": 0.0,
    "panda_joint6": 3.037,
    "panda_joint7": 0.741,
    "panda_finger_joint.*": 0.04,
}
FRANKA_PANDA_LIBERO_HIGH_PD_CFG.init_state.pos = (-0.51, 0.0, 0.42)  # for libero_living_room_tabletop_manipulation task

# Dataset-compatible LIBERO replay profile.  The RobotLearningLab
# ``imitation_learning`` data-production branch and the public Tabero replay
# implementation both use these gains explicitly.  Isaac Lab 2.3's generic
# ``FRANKA_PANDA_HIGH_PD_CFG`` is only 400/80 for the arm, which is too soft to
# faithfully reproduce contact-rich source trajectories such as closing the
# microwave door.
FRANKA_PANDA_LIBERO_HIGH_PD_CFG.actuators["panda_shoulder"].stiffness = 8000.0
FRANKA_PANDA_LIBERO_HIGH_PD_CFG.actuators["panda_shoulder"].damping = 800.0
FRANKA_PANDA_LIBERO_HIGH_PD_CFG.actuators["panda_forearm"].stiffness = 8000.0
FRANKA_PANDA_LIBERO_HIGH_PD_CFG.actuators["panda_forearm"].damping = 800.0
FRANKA_PANDA_LIBERO_HIGH_PD_CFG.actuators["panda_hand"].stiffness = 2000.0
FRANKA_PANDA_LIBERO_HIGH_PD_CFG.actuators["panda_hand"].damping = 100.0

"""Configuration of Franka Emika Panda robot with stiffer PD control for LIBERO task."""
