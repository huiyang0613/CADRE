---
license: apache-2.0
---

# RobotLearningLab Dataset

## Dataset Description


This dataset contains a group of assets and datasets for [RobotLearningLab](https://github.com/nvidia-china-sae/RobotLearningLab) manipulation tasks, application scenarios ranging from Sim2Lab, Real2Lab and manipulation benchmarking, etc.

Use this datset together with [RobotLearningLab](https://github.com/nvidia-china-sae/RobotLearningLab) for easy SMMG(synthetic manipulation motion generation), IL policy training, VLA post-training, close-loop evaluation and deployment.


## Data Fields

| Field Name | Type   | Description         |
|------------|--------|---------------------|
| data       | .usd  | USD assets to be used by IsaacLab envs.|
| libero/USD       | .usd  | Scene and object USD assets to be used for Libero2Lab envs.|
| libero/assembled_hdf5 | .hdf5  | Assembled demonstrations for trajectory replay in Isaac Lab.|
| libero/replayed_demos      | .hdf5  | Recorded successful demonstrations from libero task suites after replay in Isaac Lab.|
| libero/video_datasets     | .usd  | Recorded successful and failed videos from libero task suites replayed in Isaac Lab.|
| record_datasets  | .hdf5  | Expert demonstrations collected by teleoperation in Isaac Lab.   |
| usecase/*/Assets    | .usd  | Raw USD assets provided for demo replay in Isaac Sim.|
| usecase/*/Datasets  | .hdf5/.json  | Raw motion trajectories from Sim, and synthetic motion demos generated from Isaac Lab Mimic workflow.   |
| */lerobot_task_space  | lerobot  | LeRobot Dataset (action in task space) for GR00T-Nx post-training.   |

## Data Splits

```bash
data   # USD assets (robots, rigid_objects, and articulated_objects)
├── Robots
├── Objects
└── Articulated
libero # Assets and datasets for LIBERO benchmarks
record_datasets # expert demonstrations of various tasks by teleoperation in Isaac Lab, ready to be leveraged by mimic workflow for SMMG
usecase   # use case: synthetic motion demonstrations for Sim2Lab or Sim2Real best practices
├── Sim2Lab
│   ├── agibot
│   │   └── place_toytruck_into_box
│   └── xhumanoid
│       ├── place_a_from_c_onto_b
│       └── place_upright_mug
└── Sim2Real
    └── galbot_stack_cube

```

## Data Example

```bash
libero
├── USD  # scene and object USD assets for libero tasks
├── assembled_hdf5  # assembled demos for trajectory replay in Isaac Lab
├── replayed_demos  # recorded successful demos from libero task suites after replay in Isaac Lab
├── video_datasets  # recorded successful and failed videos (two cameras) from libero task suites replayed in Isaac Lab
└── lerobot_task_space  # Lerobot Dataset for GR00T-Nx post-training

xhumanoind_sim2lab
├── Assets
│   └── USD files    # raw usd files to replay demos
└── Datasets
    ├── h5           # raw expert demos in hdf5 format
    ├── assembled_dataset   # convert the demo data format to mimic workflow
    ├── combined_data      # combined all demos for the same task into a single hdf5, actions in JointPositionAction
    ├── replayed_data      # replay the combined_data in Isaac Lab, and save actions with AbsEEFPoseAction
    ├── annotated_data     # annotated demos from replayed_data with mimic workflow
    └── generated_data     # generated more demos based on annotated_data with mimic workflow

agibot_sim2lab
├── Assets
│   └── USD files        # raw usd files to replay demos
└── Datasets
    ├── traj_jsons          # raw expert demos in json format
    ├── sim2lab             # Sim2Lab: replay/annotate/generate with mimic workflow
    └── standard_workflow   # Standard mimic workflow: demos recorded in Isaac Lab with teleoperation

galbot_stack_cube
├── blocks_video       # assets and test dataset for FoundationPose
├── Datasets           # generated demos for IL policy training
└── lerobot_task_space      #  Lerobot Dataset (action in task space) for GR00T-Nx post-training
```

## Usage Example

Download the dataset and copy below folders to the local folder of [RobotLearningLab](https://github.com/nvidia-china-sae/RobotLearningLab).
- copy "data" to [source/isaaclab_assets/data](https://github.com/nvidia-china-sae/RobotLearningLab/tree/imitation_learning/source/isaaclab_assets/data).
- copy "usecase" to merge with [usecase](https://github.com/nvidia-china-sae/RobotLearningLab/tree/imitation_learning/usecase).
- copy "libero" to merge with [benchmarks/datasets/libero](https://github.com/nvidia-china-sae/RobotLearningLab/tree/imitation_learning/benchmarks/datasets/libero/).

Follow the [README](https://github.com/nvidia-china-sae/RobotLearningLab/blob/imitation_learning/README.md) for detailed usage.


## License

This dataset is distributed under the [Apache 2.0 License](https://www.apache.org/licenses/LICENSE-2.0).

## Source and Collection

**Acknowledgement**: the Sim2Lab expert demonstrations are provided by ecosystem partners X_Humanoid and Agibot.

Other synthetic motion demonstrations are generated through GR00T-mimic workflow with [RobotLearningLab](https://github.com/nvidia-china-sae/RobotLearningLab).

## Potential Uses and Limitations

- Potential uses: synthetic motion data generation, VLA post-training, policy model training, and close-loop evaluation, etc. 

