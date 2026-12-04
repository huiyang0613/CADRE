"""MLP policy with an optional cached task embedding as input.

The language encoder lives outside this model. Both MLPs receive the same
numerical observation, optionally concatenated with a frozen task embedding.
``task_embedding_dim=0`` uses observations alone, with no language input weights.
Action
likelihoods refer to the original Gaussian sample, even when execution clips
that sample to the environment's action bounds (the SB3 convention).
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor, nn
from torch.distributions import Normal


def _mlp(input_dim: int, hidden_sizes: Sequence[int], output_dim: int,
         output_gain: float) -> nn.Sequential:
    layers: list[nn.Module] = []
    previous_dim = input_dim
    for width in hidden_sizes:
        layer = nn.Linear(previous_dim, width)
        nn.init.orthogonal_(layer.weight, gain=2.0 ** 0.5)
        nn.init.zeros_(layer.bias)
        layers.extend((layer, nn.Tanh()))
        previous_dim = width
    output = nn.Linear(previous_dim, output_dim)
    nn.init.orthogonal_(output.weight, gain=output_gain)
    nn.init.zeros_(output.bias)
    layers.append(output)
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    """Separate actor/critic MLPs, each shared across all tasks.

    ``observations`` have shape ``[..., observation_dim]`` and task embeddings
    have shape ``[..., task_embedding_dim]``. ``act`` returns the *unclipped*
    action, its summed Gaussian log probability, and a scalar value per sample.
    Only ``clipped_env_action`` produces an execution action; callers must store
    the original action in their rollout buffer.

    State-only callers use ``task_embedding_dim=0`` and a matching batch of
    empty embedding vectors. This retains the training/evaluation API while
    reducing the first actor and critic layer to ``observation_dim`` inputs.

    CUDA is the training default. Explicit ``device='cpu'`` exists for numerical
    unit tests, not as an automatic training fallback.
    """

    def __init__(self, observation_dim: int, task_embedding_dim: int,
                 action_dim: int = 7, hidden_sizes: Sequence[int] = (256, 256),
                 *, device: str | torch.device = "cuda", log_std_initial: float = 0.0):
        super().__init__()
        if min(observation_dim, action_dim) <= 0 or task_embedding_dim < 0:
            raise ValueError("Observation/action dimensions must be positive and task embedding dimension nonnegative.")
        if not hidden_sizes or any(width <= 0 for width in hidden_sizes):
            raise ValueError("hidden_sizes must contain positive widths.")
        device = torch.device(device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for CADRE training; no CPU fallback is enabled.")
        self.observation_dim = observation_dim
        self.task_embedding_dim = task_embedding_dim
        self.action_dim = action_dim
        self.hidden_sizes = tuple(hidden_sizes)
        input_dim = observation_dim + task_embedding_dim
        self.actor = _mlp(input_dim, hidden_sizes, action_dim, output_gain=0.01)
        self.critic = _mlp(input_dim, hidden_sizes, 1, output_gain=1.0)
        self.log_std = nn.Parameter(torch.full((action_dim,), float(log_std_initial)))
        self.to(device)

    @property
    def device(self) -> torch.device:
        return self.log_std.device

    def _features(self, observations: Tensor, task_embeddings: Tensor) -> Tensor:
        if observations.shape[-1] != self.observation_dim:
            raise ValueError("Unexpected observation dimension.")
        if task_embeddings.shape[-1] != self.task_embedding_dim:
            raise ValueError("Unexpected task embedding dimension.")
        if observations.shape[:-1] != task_embeddings.shape[:-1]:
            raise ValueError("Observations and task embeddings must have matching batch shapes.")
        if observations.device != self.device or task_embeddings.device != self.device:
            raise ValueError("Observations, task embeddings and policy must be on the same device.")
        if self.task_embedding_dim == 0:
            return observations
        return torch.cat((observations, task_embeddings.detach()), dim=-1)

    def _distribution(self, features: Tensor) -> Normal:
        mean = self.actor(features)
        return Normal(mean, self.log_std.exp().expand_as(mean))

    @torch.no_grad()
    def act(self, observations: Tensor, task_embeddings: Tensor, *, deterministic: bool = False
            ) -> tuple[Tensor, Tensor, Tensor]:
        features = self._features(observations, task_embeddings)
        distribution = self._distribution(features)
        actions = distribution.mean if deterministic else distribution.sample()
        return (actions, distribution.log_prob(actions).sum(dim=-1),
                self.critic(features).squeeze(-1))

    def evaluate(self, observations: Tensor, task_embeddings: Tensor, actions: Tensor
                 ) -> tuple[Tensor, Tensor, Tensor]:
        """Evaluate original Gaussian samples, with gradients for PPO updates."""
        features = self._features(observations, task_embeddings)
        distribution = self._distribution(features)
        if actions.shape != distribution.mean.shape:
            raise ValueError("Actions must match the policy distribution shape.")
        return (distribution.log_prob(actions).sum(dim=-1),
                distribution.entropy().sum(dim=-1),
                self.critic(features).squeeze(-1))

    @torch.no_grad()
    def value(self, observations: Tensor, task_embeddings: Tensor) -> Tensor:
        return self.critic(self._features(observations, task_embeddings)).squeeze(-1)

    @staticmethod
    def clipped_env_action(actions: Tensor, low: float | Tensor = -1.0,
                           high: float | Tensor = 1.0) -> Tensor:
        """Bound execution actions without altering stored samples/log probabilities."""
        low = torch.as_tensor(low, device=actions.device, dtype=actions.dtype)
        high = torch.as_tensor(high, device=actions.device, dtype=actions.dtype)
        return torch.maximum(torch.minimum(actions, high), low)


TaskActorCritic = ActorCritic
