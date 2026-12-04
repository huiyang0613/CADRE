"""Classic clipped PPO for a shared task-conditioned Gaussian policy.

No behavior-cloning loss, demonstration reset, task-specific policy heads,
reward adaptation, or auxiliary objective is part of this optimizer. Reward
versions are managed by the orchestrator, outside a rollout/update pair.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import Tensor
from torch.nn import functional as F

from cadre.models import ActorCritic
from .buffer import RolloutBuffer


@dataclass(frozen=True)
class PPOConfig:
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    clip_range_vf: float | None = None
    entropy_coef: float = 0.0
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    num_epochs: int = 10
    minibatch_size: int = 256
    target_kl: float | None = None
    normalize_advantage: bool = True

    def __post_init__(self) -> None:
        if self.learning_rate <= 0 or self.clip_range <= 0 or self.max_grad_norm <= 0:
            raise ValueError("Learning rate, clip range and gradient norm must be positive.")
        if not 0 <= self.gamma <= 1 or not 0 <= self.gae_lambda <= 1:
            raise ValueError("gamma and gae_lambda must be between zero and one.")
        if self.clip_range_vf is not None and self.clip_range_vf <= 0:
            raise ValueError("Value clip range must be positive when enabled.")
        if self.value_coef < 0 or self.entropy_coef < 0:
            raise ValueError("Loss coefficients must be nonnegative.")
        if self.num_epochs <= 0 or self.minibatch_size <= 0:
            raise ValueError("Epoch and minibatch counts must be positive.")
        if self.target_kl is not None and self.target_kl <= 0:
            raise ValueError("target_kl must be positive when enabled.")
        numeric_values = (self.learning_rate, self.gamma, self.gae_lambda, self.clip_range,
                          self.entropy_coef, self.value_coef, self.max_grad_norm)
        if not all(math.isfinite(value) for value in numeric_values):
            raise ValueError("PPO parameters must be finite.")
        if self.clip_range_vf is not None and not math.isfinite(self.clip_range_vf):
            raise ValueError("Value clip range must be finite.")
        if self.target_kl is not None and not math.isfinite(self.target_kl):
            raise ValueError("KL target must be finite.")


class PPO:
    """PPO update interface shared by training and trial branches.

    ``update(buffer, task_embedding_table)`` requires a complete buffer and a
    ``[num_tasks, task_embedding_dim]`` frozen embedding table on the same device.
    It computes GAE from the supplied per-transition next values. The public
    ``optimizer`` state should be included with policy state in checkpoints, so
    reward comparison branches can start from identical optimizer state.
    """

    def __init__(self, agent: ActorCritic, config: PPOConfig | None = None):
        self.agent = agent
        self.config = config or PPOConfig()
        self.optimizer = torch.optim.Adam(agent.parameters(), lr=self.config.learning_rate,
                                          eps=1e-5)

    def update(self, buffer: RolloutBuffer, task_embedding_table: Tensor) -> dict[str, float]:
        cfg = self.config
        if buffer.device != self.agent.device or task_embedding_table.device != self.agent.device:
            raise ValueError("Buffer, task embeddings and agent must be on the same device.")
        if (task_embedding_table.ndim != 2
                or task_embedding_table.shape[1] != self.agent.task_embedding_dim):
            raise ValueError("Task embedding table has the wrong shape.")
        if buffer.observation_dim != self.agent.observation_dim or buffer.action_dim != self.agent.action_dim:
            raise ValueError("Rollout dimensions do not match the policy.")
        buffer.compute_returns_and_advantages(cfg.gamma, cfg.gae_lambda)
        data = buffer.flatten()
        if (data["task_ids"].min().item() < 0
                or data["task_ids"].max().item() >= task_embedding_table.shape[0]):
            raise ValueError("Rollout task IDs are outside the embedding table.")
        for name in ("observations", "actions", "log_probs", "values", "returns", "advantages"):
            if not torch.isfinite(data[name]).all():
                raise ValueError(f"Non-finite {name} in PPO rollout.")
        if not torch.isfinite(task_embedding_table).all():
            raise ValueError("Task embeddings must be finite.")
        task_embedding_table = task_embedding_table.detach()
        sample_count = data["task_ids"].numel()
        reports: list[Tensor] = []
        gradient_norms: list[Tensor] = []
        stopped = False
        optimizer_steps = 0
        optimized_samples = 0
        evaluated_samples = 0
        epochs_completed = 0
        self.agent.train()
        for _ in range(cfg.num_epochs):
            permutation = torch.randperm(sample_count, device=buffer.device)
            for start in range(0, sample_count, cfg.minibatch_size):
                indices = permutation[start:start + cfg.minibatch_size]
                evaluated_samples += indices.numel()
                embeddings = task_embedding_table[data["task_ids"][indices]]
                log_probs, entropy, values = self.agent.evaluate(
                    data["observations"][indices], embeddings, data["actions"][indices])
                advantages = data["advantages"][indices]
                if cfg.normalize_advantage and advantages.numel() > 1:
                    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
                log_ratio = log_probs - data["log_probs"][indices]
                ratio = log_ratio.exp()
                policy_loss = -torch.minimum(
                    advantages * ratio,
                    advantages * ratio.clamp(1 - cfg.clip_range, 1 + cfg.clip_range),
                ).mean()
                if cfg.clip_range_vf is not None:
                    old_values = data["values"][indices]
                    predicted_values = old_values + (values - old_values).clamp(
                        -cfg.clip_range_vf, cfg.clip_range_vf)
                else:
                    predicted_values = values
                value_loss = F.mse_loss(predicted_values, data["returns"][indices])
                entropy_mean = entropy.mean()
                loss = policy_loss + cfg.value_coef * value_loss - cfg.entropy_coef * entropy_mean
                with torch.no_grad():
                    approx_kl = ((ratio - 1) - log_ratio).mean()
                    clip_fraction = ((ratio - 1).abs() > cfg.clip_range).float().mean()
                    reports.append(torch.stack((policy_loss.detach(), value_loss.detach(),
                                                entropy_mean.detach(), approx_kl, clip_fraction)))
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite PPO loss.")
                if cfg.target_kl is not None and approx_kl.item() > 1.5 * cfg.target_kl:
                    stopped = True
                    break
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                gradient_norm = torch.nn.utils.clip_grad_norm_(self.agent.parameters(), cfg.max_grad_norm)
                if not torch.isfinite(gradient_norm):
                    raise FloatingPointError("Non-finite PPO gradient norm.")
                gradient_norms.append(gradient_norm.detach())
                self.optimizer.step()
                optimizer_steps += 1
                optimized_samples += indices.numel()
            if stopped:
                break
            epochs_completed += 1
        metrics = dict(zip(("policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction"),
                           torch.stack(reports).mean(dim=0).cpu().tolist()))
        return_variance = data["returns"].var(unbiased=False)
        with torch.no_grad():
            # Standard rollout-value diagnostic; this refers to values at collection time.
            explained_variance = (1 - (data["returns"] - data["values"]).var(unbiased=False)
                                  / return_variance) if return_variance > 0 else torch.zeros_like(return_variance)
        metrics.update({
            "explained_variance": explained_variance.item(),
            "gradient_norm": torch.stack(gradient_norms).mean().item() if gradient_norms else 0.0,
            "optimizer_steps": float(optimizer_steps),
            "epochs_completed": float(epochs_completed),
            "early_stopped": float(stopped),
            "sample_count": float(sample_count),
            "evaluated_samples": float(evaluated_samples),
            "optimized_samples": float(optimized_samples),
            "optimization_pass_equivalents": optimized_samples / sample_count,
        })
        return metrics
