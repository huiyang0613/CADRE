# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Package containing the playground utilities."""

import os
import toml


# Conveniences to other module directories via relative paths
ISAACLAB_PLAYGROUND_EXT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../"))
"""Path to the extension source directory."""

ISAACLAB_PLAYGROUND_METADATA = toml.load(os.path.join(ISAACLAB_PLAYGROUND_EXT_DIR, "config", "extension.toml"))
"""Extension metadata dictionary parsed from the extension.toml file."""

# Configure the module-level variables
__version__ = ISAACLAB_PLAYGROUND_METADATA["package"]["version"]


##
# Register the vendored LIBERO Gym environments.
##

# The upstream extension recursively imported every package.  This vendored
# snapshot is deliberately scoped to LIBERO, so register only that task family.
from isaaclab_playground.tasks.manipulation.libero.config import franka  # noqa: F401, E402
