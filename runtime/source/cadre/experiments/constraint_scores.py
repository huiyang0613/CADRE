"""Direct continuous constraint rewards, with the existing physical diagnostics.

For a descriptor with K stages, r_t = sum_i score_i(s_{t+1}, history_t).
Each stage contributes its interpreted score, including descriptor-selected
prerequisites. There is no stage-count normalization, potential difference or bonus.
Final constraints remain diagnostic predicates; they are not counted twice.
The constraint evaluator's grasp/release history and hard completion diagnostics
are owned by the versioned constraint interpreter, not by this aggregation.
"""
from __future__ import annotations

import torch

from cadre.rewards.tensor_reward import TensorRewardSession


MODE = "continuous_constraint_sum"


class ConstraintScoreSession(TensorRewardSession):
    def __init__(self, descriptor, config, *, device="cuda"):
        if config.get("aggregation") != MODE:
            raise ValueError(f"Constraint score entry requires aggregation={MODE}")
        if any(config[key] != 0 for key in ("potential_weight", "stage_bonus_total", "task_bonus")):
            raise ValueError("Direct constraint scores require zero potential and bonus weights")
        super().__init__(descriptor, config, device=device)

    @torch.no_grad()
    def step(self, next_state, *, terminated=None, truncated=None):
        result = super().step(next_state, terminated=terminated, truncated=truncated)
        total = result["stage_scores"].sum(dim=1)
        result["reward"] = total
        result["constraint_score_sum"] = total
        # The frozen runner transports three additive terms using fixed keys.
        # This alias carries the dense component, NOT potential shaping. The
        # experiment's writer renames it before persisting any reward records.
        result["shaping"] = total
        return result
