<div align="center">

# CADRE

**Diagnosis-Guided Recovery from Curriculum Stalls<br>in Agentic Robot Reinforcement Learning**

Hui Yang<sup>1,2</sup> · Wei Sun<sup>1</sup> · Licheng Zhong<sup>2</sup> · Gim Hee Lee<sup>2</sup>

<sup>1</sup>Hunan University &nbsp; <sup>2</sup>National University of Singapore

[Project page](https://huiyang0613.github.io/CADRE-page/) · [Videos](https://huiyang0613.github.io/CADRE-page/#recovery) · [Pretrained policies](checkpoints)

</div>

CADRE builds robot learning curricula with LLM agents, diagnoses stalled stages, and repairs rewards while keeping physical milestones fixed. This release includes the method, four Isaac Lab tasks, frozen initializations, and trained policies.

![CADRE: curriculum construction, stage-wise training, diagnosis, and recovery](assets/method.jpg)

## Demos

| Stack Two Cubes | Insert-Drawer | Insert-Microwave |
| :---: | :---: | :---: |
| [<img src="assets/stack.gif" width="240" alt="Stack Two Cubes">](https://huiyang0613.github.io/CADRE-page/#results) | [<img src="assets/insert-drawer.gif" width="240" alt="Insert-Drawer">](https://huiyang0613.github.io/CADRE-page/#results) | [<img src="assets/insert-microwave.gif" width="240" alt="Insert-Microwave">](https://huiyang0613.github.io/CADRE-page/#results) |

More [recovery examples](https://huiyang0613.github.io/CADRE-page/#recovery) and [real-robot experiments](https://huiyang0613.github.io/CADRE-page/#real).

## Results

Isaac Lab results from the [project page](https://huiyang0613.github.io/CADRE-page/#results): success rate (%) over 4,096 held-out initial states, averaged over three runs.

| Task | CurricuLLM | HARBOR | CADRE |
| --- | ---: | ---: | ---: |
| Close Drawer | 100.0 | 99.8 | **100.0** |
| Open Drawer | 99.6 | 100.0 | **100.0** |
| Pick and Place | 0.0 | 99.8 | **98.4** |
| Stack Two Cubes | 0.0 | 0.0 | **92.0** |
| Insert-Drawer | 0.0 | 0.0 | **98.1** |
| Insert-Microwave | 0.0 | 0.0 | **97.6** |

The four released checkpoints have their own per-state test results in `checkpoints/<task>/final_test.json`. See the evaluation command below to test a released policy.

## 1. Installation

Tested with Linux, Python 3.11, Isaac Sim 5.1.0, Isaac Lab 2.3.0, and PyTorch 2.7.0.

```bash
git clone https://github.com/huiyang0613/CADRE.git
cd CADRE
conda create -n cadre python=3.11 -y
conda activate cadre
pip install --upgrade pip
pip install "isaacsim[all,extscache]==5.1.0" --extra-index-url https://pypi.nvidia.com
pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128
(cd third_party/IsaacLab && ./isaaclab.sh --install rsl_rl)
pip install -r requirements.txt
```

Training uses three NVIDIA GPUs with about 24 GB each and a logged-in Claude Code (`claude`, the default) or Codex CLI. Accept the Isaac Sim EULA on first launch. Task assets are included in `data/RobotLearningLab_Dataset/libero/USD`; set `CADRE_DATA_ROOT` before preparing a configuration to use another asset location.

## 2. Evaluate a pretrained policy

```bash
python tools/final_test.py \
  --config configs/tasks/insert_drawer/config.json \
  --checkpoint checkpoints/insert_drawer/policy.pt \
  --batch-size 2048
```

Choose `open_drawer`, `stack_two_cubes`, `insert_drawer`, or `insert_microwave`. Each policy is evaluated once on all 4,096 held-out states. Add `--device cuda:1` to select a GPU.

## 3. Training

```bash
# Check the configuration and dependencies.
python tools/train.py --config configs/tasks/insert_drawer/config.json --check-only

# Train from the shipped initialization.
python tools/train.py --config configs/tasks/insert_drawer/config.json \
  --experiment-id insert_drawer_seed42
```

Outputs go to `runs/<experiment-id>/`, with a dashboard at `index.html`. The default GPU placement is 0 for the main learner and 1–2 for trials. Run `python tools/prepare_config.py --help` to change GPU placement, select Codex, or configure an ablation.

To stop a run, create `runs/<experiment-id>/attempts/attempt_0001/STOP`.

## Citation

```bibtex
@article{cadre,
  title   = {{CADRE}: Diagnosis-Guided Recovery from Curriculum Stalls
             in Agentic Robot Reinforcement Learning},
  author  = {Yang, Hui and Sun, Wei and Zhong, Licheng and Lee, Gim Hee},
  journal = {arXiv preprint},
  year    = {2026}
}
```

## Acknowledgements and license

Built on [Isaac Lab](https://github.com/isaac-sim/IsaacLab), [RobotLearningLab](https://github.com/nvidia-china-sae/RobotLearningLab), [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO), and [RSL-RL](https://github.com/leggedrobotics/rsl_rl).

CADRE is released under the [MIT License](LICENSE). Third-party components retain their respective licenses, including [Isaac Lab](third_party/IsaacLab/LICENSE) and [RobotLearningLab](third_party/robotlearninglab/LICENSE).
