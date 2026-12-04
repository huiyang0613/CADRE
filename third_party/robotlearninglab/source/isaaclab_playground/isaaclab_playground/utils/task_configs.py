# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import os
from pathlib import Path

# Task description dictionary for xhumanoid task_suite
xhumanoid_task_dict = {
    416: "Put the cup on the second shelf",
    425: "Put the blue bowl on the pink bowl",
    443: "Put the blue bowl on the pink plate",
    461: "Put the strawberry from the pink plate into the blue bowl",
    470: "Put the apple from the pink plate into the blue bowl",
    480: "Put the cup on the blue bowl",
}


# Object name dictionary for xhumanoid task_suite
xhumanoid_object_name_dict = {
    416: ["Custom_cup_holder", "Plate_rack"],
    425: ["Custom_blue_bowl", "Custom_pink_bowl"],
    443: ["Custom_blue_bowl", "Plate_dataset"],
    461: ["Strawberry", "Custom_blue_bowl", "Plate_dataset"],
    470: ["Apple", "Custom_blue_bowl", "Plate_dataset"],
    480: ["Custom_cup_no_handle", "Custom_blue_bowl"],
}

libero_path_dict = {
    "assembled_hdf5": "benchmarks/datasets/libero/assembled_hdf5",
    "replayed_demos": "benchmarks/datasets/libero/replayed_demos",
    "recorded_demos": "benchmarks/datasets/libero/recorded_demos",
}


def find_hdf5_file(hdf5_folder: Path, task_suite: str, task_id: int) -> Path | None:
    pattern = f"{task_suite}_task{task_id}_*_demo.hdf5"
    matching_files = list(hdf5_folder.glob(pattern))
    return matching_files[0] if matching_files else None


def setup_task_objects(task_suite, task_id):
    """Set up task-related object environment variables"""

    if task_suite == "xhumanoid":
        if task_id not in xhumanoid_object_name_dict:
            print(f"[ERROR] Task ID {task_id} not found in xhumanoid_object_name_dict")
            return

        objects = xhumanoid_object_name_dict[task_id]
        if len(objects) == 2:
            os.environ["OBJECT_A_NAME"] = objects[0]
            os.environ["OBJECT_B_NAME"] = objects[1]
        else:
            os.environ["OBJECT_A_NAME"] = objects[0]
            os.environ["OBJECT_B_NAME"] = objects[1]
            os.environ["OBJECT_C_NAME"] = objects[2]

    elif task_suite.startswith("libero"):
        os.environ["LIBERO_TASK_SUITE"] = task_suite
        os.environ["LIBERO_TASK_ID"] = str(task_id)
        # Find the file name from assembled_hdf5 folder
        assembled_file = find_hdf5_file(Path(libero_path_dict["assembled_hdf5"]), task_suite, task_id)

        # Reuse the same filename for other paths
        if assembled_file:
            os.environ["LIBERO_ASSEMBLED_HDF5_PATH"] = str(assembled_file)
            filename = assembled_file.name
            os.environ["LIBERO_REPLAYED_DEMOS_PATH"] = str(Path(libero_path_dict["replayed_demos"]) / filename)
            os.environ["LIBERO_RECORDED_DEMOS_PATH"] = str(Path(libero_path_dict["recorded_demos"]) / filename)

        if (task_suite == "libero_90" and task_id > 89) or (task_suite != "libero_90" and task_id > 9):
            print(f"[ERROR] Task ID {task_id} not found in {task_suite}.")
            return
    elif task_suite.startswith("robotwin"):
        os.environ["ROBOTWIN_TASK_SUITE"] = task_suite
        os.environ["ROBOTWIN_TASK_ID"] = str(task_id)

    else:
        print(f"[NOT IMPLEMENTED] Task suite {task_suite} not implemented.")
        return
