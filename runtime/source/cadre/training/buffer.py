"""GPU rollout storage with explicit terminal-observation bootstrapping."""

from __future__ import annotations

import torch
from torch import Tensor


class RolloutBuffer:
    """Fixed-length, synchronous vector-environment rollout.

    Each transition stores its own ``next_values``: evaluate the observation
    immediately after the action, including the final observation before an
    auto-reset. ``terminated`` removes this bootstrap; ``truncated`` retains it
    but ends GAE recursion. Unfinished rollout boundaries retain the supplied
    next value too. This separates true episode ends, time limits, and rollout
    boundaries without bootstrapping from the next episode's reset state.

    Task IDs refer to a frozen task embedding table passed to ``PPO.update``;
    embeddings are not duplicated at every time step. All supplied tensors must
    be on the buffer device. Explicit CPU allocation is for unit tests only.
    """

    def __init__(self, num_steps: int, num_envs: int, observation_dim: int,
                 action_dim: int = 7, *, device: str | torch.device = "cuda"):
        if min(num_steps, num_envs, observation_dim, action_dim) <= 0:
            raise ValueError("Buffer dimensions must be positive.")
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for CADRE rollouts; no CPU fallback is enabled.")
        # Resolve unindexed 'cuda' to the current CUDA device for subsequent checks.
        self.device = torch.empty(0, device=self.device).device
        self.num_steps = num_steps
        self.num_envs = num_envs
        self.observation_dim = observation_dim
        self.action_dim = action_dim
        base_shape = (num_steps, num_envs)
        def allocate(tail: tuple[int, ...] = (), dtype: torch.dtype = torch.float32) -> Tensor:
            return torch.empty(base_shape + tail, device=self.device, dtype=dtype)
        self.observations = allocate((observation_dim,))
        self.actions = allocate((action_dim,))
        self.task_ids = allocate(dtype=torch.long)
        self.log_probs = allocate()
        self.values = allocate()
        self.rewards = allocate()
        self.terminated = allocate(dtype=torch.bool)
        self.truncated = allocate(dtype=torch.bool)
        self.next_values = allocate()
        self.advantages = allocate()
        self.returns = allocate()
        self.reset()

    def reset(self) -> None:
        """Reuse allocations for a new rollout after the previous PPO update."""
        self.position = 0
        self._returns_computed = False

    @property
    def full(self) -> bool:
        return self.position == self.num_steps

    @torch.no_grad()
    def add(self, *, observations: Tensor, task_ids: Tensor, actions: Tensor,
            log_probs: Tensor, values: Tensor, rewards: Tensor, terminated: Tensor,
            truncated: Tensor, next_values: Tensor) -> None:
        if self.full:
            raise RuntimeError("Rollout buffer is full; update and reset it before adding more steps.")
        fields = {
            "observations": observations, "task_ids": task_ids, "actions": actions,
            "log_probs": log_probs, "values": values, "rewards": rewards,
            "terminated": terminated, "truncated": truncated, "next_values": next_values,
        }
        # Validate the whole transition before mutating any slot.
        for name, source in fields.items():
            destination = getattr(self, name)[self.position]
            if not isinstance(source, Tensor) or source.shape != destination.shape:
                raise ValueError(f"{name} must be a tensor of shape {tuple(destination.shape)}.")
            if source.device != self.device:
                raise ValueError(f"{name} must be on {self.device}.")
        if task_ids.dtype != torch.long:
            raise ValueError("task_ids must be torch.long.")
        if terminated.dtype != torch.bool or truncated.dtype != torch.bool:
            raise ValueError("terminated and truncated must be Boolean tensors.")
        for name, source in fields.items():
            getattr(self, name)[self.position].copy_(source.detach())
        self.position += 1
        self._returns_computed = False

    @torch.no_grad()
    def compute_returns_and_advantages(self, gamma: float = 0.99,
                                       gae_lambda: float = 0.95) -> None:
        if not self.full:
            raise RuntimeError("A complete rollout is required before computing GAE.")
        if not 0.0 <= gamma <= 1.0 or not 0.0 <= gae_lambda <= 1.0:
            raise ValueError("gamma and gae_lambda must be between zero and one.")
        carry = torch.zeros(self.num_envs, device=self.device)
        for step in reversed(range(self.num_steps)):
            continuation = (~(self.terminated[step] | self.truncated[step])).float()
            bootstrap_values = torch.where(self.terminated[step], 0.0, self.next_values[step])
            delta = (self.rewards[step] + gamma * bootstrap_values
                     - self.values[step])
            carry = delta + gamma * gae_lambda * continuation * carry
            self.advantages[step].copy_(carry)
        self.returns.copy_(self.advantages + self.values)
        self._returns_computed = True

    def flatten(self) -> dict[str, Tensor]:
        """Time/environment axes become one axis; no CPU transfer or copy."""
        if not self.full or not self._returns_computed:
            raise RuntimeError("Compute returns on a full rollout before flattening.")
        result = {}
        for name in ("observations", "actions", "task_ids", "log_probs", "values",
                     "rewards", "advantages", "returns"):
            tensor = getattr(self, name)
            result[name] = tensor.reshape((self.num_steps * self.num_envs,) + tensor.shape[2:])
        return result
