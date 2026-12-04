"""Pinned upstream RSL-RL PPO, adapted to CADRE's task policy and PopArt.

The optimizer/minibatches/KL schedule/losses come from rsl_rl, not a copy.
CADRE retains its tested pre-reset terminal-observation GAE. Task-wise PopArt
is optional: when disabled, values/returns/clipping use original reward units
and only ordinary PPO advantage standardization remains.
"""
from __future__ import annotations

import importlib.metadata
import torch
from torch import nn
import torch.distributed as dist
from tensordict import TensorDict
from rsl_rl.algorithms import PPO


class TaskPolicy(nn.Module):
    """Expose the CADRE state(+language) MLP through the upstream policy API."""
    is_recurrent = False

    def __init__(self, agent, embeddings):
        super().__init__()
        self.agent = agent
        self.register_buffer("embeddings", embeddings.detach())
        self.distribution = None

    def features(self, obs):
        ids = obs["task_id"].long().squeeze(-1)
        return self.agent._features(obs["state"], self.embeddings[ids]), ids

    def act(self, obs, **kwargs):
        features, _ = self.features(obs)
        self.distribution = self.agent._distribution(features)
        return self.distribution.sample()

    def evaluate(self, obs, **kwargs):
        features, ids = self.features(obs)
        return self.agent._normalized_value(features, ids).unsqueeze(-1)

    def get_actions_log_prob(self, actions):
        return self.distribution.log_prob(actions).sum(-1)

    @property
    def action_mean(self):
        return self.distribution.mean

    @property
    def action_std(self):
        return self.distribution.stddev

    @property
    def entropy(self):
        return self.distribution.entropy().sum(-1)


class RslTaskPPO:
    def __init__(self, agent, cfg, embeddings):
        if importlib.metadata.version("rsl-rl-lib") != "3.0.1":
            raise ValueError("This experiment pins rsl-rl-lib==3.0.1")
        self.agent, self.cfg = agent, cfg
        self.policy = TaskPolicy(agent, embeddings)
        multi_gpu = ({"global_rank": dist.get_rank(), "world_size": dist.get_world_size()}
                     if dist.is_initialized() else None)
        self.algorithm = PPO(self.policy, device=str(agent.device),
                             multi_gpu_cfg=multi_gpu, **cfg["rsl_rl"]["algorithm"])
        self.optimizer = self.algorithm.optimizer
        if multi_gpu:
            self.algorithm.broadcast_parameters()

    def restore_optimizer(self, state):
        self.optimizer.load_state_dict(state)
        # Adaptive LR is stateful; restoring only Adam would otherwise lose it.
        self.algorithm.learning_rate = self.optimizer.param_groups[0]["lr"]

    @torch.no_grad()
    def prepare(self, buffer, embeddings):
        alg = self.algorithm
        if buffer.num_steps * buffer.num_envs % alg.num_mini_batches:
            raise ValueError("RSL minibatches must cover every rollout sample")
        buffer.compute_returns_and_advantages(alg.gamma, alg.lam)
        data = buffer.flatten()
        if not all(bool(torch.isfinite(data[k]).all()) for k in
                   ("observations", "actions", "log_probs", "values", "returns", "advantages")):
            raise FloatingPointError("Non-finite RSL rollout")
        head = self.agent.popart
        if head.enabled:
            head.update(data["returns"], data["task_ids"])
        ids = buffer.task_ids
        if alg.storage is None:
            sample = TensorDict({"state": buffer.observations[0], "task_id": ids[0, :, None]},
                                batch_size=[buffer.num_envs], device=buffer.device)
            alg.init_storage("rl", buffer.num_envs, buffer.num_steps, sample, [buffer.action_dim])
        storage = alg.storage
        storage.observations["state"].copy_(buffer.observations)
        storage.observations["task_id"].copy_(ids[..., None])
        storage.actions.copy_(buffer.actions)
        storage.actions_log_prob.copy_(buffer.log_probs[..., None])
        storage.values.copy_((head.normalize(buffer.values, ids) if head.enabled else buffer.values)[..., None])
        storage.returns.copy_((head.normalize(buffer.returns, ids) if head.enabled else buffer.returns)[..., None])
        scaled = buffer.advantages / head.std[ids].to(buffer.advantages.dtype) if head.enabled else buffer.advantages
        # Same whole-rollout standardization as RSL, after task scale correction.
        storage.advantages.copy_(((scaled - scaled.mean()) / (scaled.std() + 1e-8))[..., None])
        storage.rewards.copy_(buffer.rewards[..., None])
        storage.dones.copy_((buffer.terminated | buffer.truncated)[..., None])
        # Actor has not changed during collection. Reconstruct the exact old
        # Gaussian once, in batches, for upstream's analytic Gaussian KL.
        mean = storage.mu.flatten(0, 1)
        for start in range(0, len(mean), 4096):
            ix = slice(start, start + 4096)
            features = self.agent._features(data["observations"][ix], embeddings[data["task_ids"][ix]])
            mean[ix].copy_(self.agent.actor(features))
        storage.sigma.copy_(self.agent.log_std.exp().expand_as(storage.sigma))
        storage.step = buffer.num_steps

    def update(self, buffer, embeddings, *, freeze_actor=False):
        """``freeze_actor`` trains only the critic: actor and log_std get no gradients, so
        Adam neither moves them nor updates their moments. The adaptive learning rate is
        kept, because a fixed actor's near-zero KL would otherwise raise it every minibatch."""
        self.prepare(buffer, embeddings)
        self.agent.train()
        actor = [*self.agent.actor.parameters(), self.agent.log_std]
        learning_rate = self.algorithm.learning_rate
        if freeze_actor:
            for parameter in actor:
                parameter.requires_grad_(False)
        try:
            losses = self.algorithm.update()  # unmodified upstream PPO implementation
        finally:
            for parameter in actor:
                parameter.requires_grad_(True)
        if freeze_actor:
            self.algorithm.learning_rate = learning_rate
            for group in self.optimizer.param_groups:
                group["lr"] = learning_rate
        if not all(bool(torch.isfinite(p).all()) for p in self.agent.parameters()):
            raise FloatingPointError("Non-finite parameters after RSL PPO")
        world = dist.get_world_size() if dist.is_initialized() else 1
        names = list(losses)
        vals = torch.tensor([losses[k] for k in names], device=self.agent.device)
        if world > 1:
            dist.all_reduce(vals)
            vals /= world
        losses = dict(zip(names, vals.cpu().tolist()))
        count = buffer.num_envs * buffer.num_steps * world
        epochs = self.algorithm.num_learning_epochs
        return {"policy_loss": losses["surrogate"], "value_loss": losses["value_function"],
                "entropy": losses["entropy"], "learning_rate": self.algorithm.learning_rate,
                "optimizer_steps": epochs * self.algorithm.num_mini_batches,
                "epochs_completed": epochs, "early_stopped": False, "sample_count": count,
                "optimized_samples": count * epochs, "optimization_pass_equivalents": epochs,
                "popart_enabled": self.agent.popart.enabled,
                "popart_updates": int(self.agent.popart.updates), "actor_frozen": freeze_actor}
