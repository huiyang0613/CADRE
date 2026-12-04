"""Per-task value heads on the shared actor, features, Gaussian and action convention."""
from __future__ import annotations

import torch
from .actor_critic import ActorCritic
from .popart import PopArt


class MultiTaskActorCritic(ActorCritic):
    def __init__(self, observation_dim, task_embedding_dim, num_tasks, action_dim=7,
                 hidden_sizes=(256, 256), *, device="cuda", popart=None):
        super().__init__(observation_dim, task_embedding_dim, action_dim, hidden_sizes, device=device)
        self.critic[-1] = PopArt(hidden_sizes[-1], num_tasks, device=self.device, **(popart or {}))

    @property
    def popart(self):
        return self.critic[-1]

    def _normalized_value(self, features, task_ids):
        return self.critic(features).gather(-1, task_ids[..., None]).squeeze(-1)

    @torch.no_grad()
    def act(self, observations, task_embeddings, task_ids, *, deterministic=False):
        features = self._features(observations, task_embeddings)
        distribution = self._distribution(features)
        actions = distribution.mean if deterministic else distribution.sample()
        values = self.popart.denormalize(self._normalized_value(features, task_ids), task_ids)
        return actions, distribution.log_prob(actions).sum(-1), values

    @torch.no_grad()
    def value(self, observations, task_embeddings, task_ids):
        normalized = self._normalized_value(self._features(observations, task_embeddings), task_ids)
        return self.popart.denormalize(normalized, task_ids)

    def forward(self, observations, task_embeddings, actions, task_ids):
        """DDP enters here; the value output is in normalized training units."""
        features = self._features(observations, task_embeddings)
        distribution = self._distribution(features)
        return (distribution.log_prob(actions).sum(-1), distribution.entropy().sum(-1),
                self._normalized_value(features, task_ids))

    def evaluate(self, observations, task_embeddings, actions, task_ids):
        return self.forward(observations, task_embeddings, actions, task_ids)

