"""Synchronous PPO with task PopArt, using the shared optimizer config and GAE buffer.

DDP averages equal
local minibatches; the config's minibatch_size is the GLOBAL size. Adam moments
are retained across PopArt rescaling (POP guarantees values, not optimizer paths).
"""
from __future__ import annotations

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from .ppo import PPO


def world_size():
    return dist.get_world_size() if dist.is_initialized() else 1


def average(value):
    value = value.detach().clone()
    if dist.is_initialized():
        dist.all_reduce(value)
        value /= dist.get_world_size()
    return value


class MultiTaskPPO(PPO):
    def __init__(self, agent, config, *, gradient_diagnostics_every=0, diagnostic_samples=64):
        super().__init__(agent, config)
        if config.normalize_advantage:
            raise ValueError("V2 uses task PopArt advantage scaling; set normalize_advantage=false")
        if config.minibatch_size % world_size():
            raise ValueError("Global PPO minibatch_size must be divisible by GPU count")
        self.network = (DistributedDataParallel(agent, device_ids=[agent.device.index]
                        if agent.device.type == "cuda" else None, broadcast_buffers=False)
                        if dist.is_initialized() else agent)
        self.update_count = 0
        self.gradient_diagnostics_every = gradient_diagnostics_every
        self.diagnostic_samples = diagnostic_samples

    def _task_diagnostics(self, data, table, advantages):
        rows = {}
        head = self.agent.popart
        for task in range(head.out_features):
            mask = data["task_ids"] == task
            raw, scaled = data["advantages"][mask], advantages[mask]
            target = data["returns"][mask]
            moments = torch.stack((mask.sum(), raw.square().sum(), scaled.square().sum(),
                                   target.sum(), target.square().sum())).double()
            if dist.is_initialized():
                dist.all_reduce(moments)
            n = moments[0].clamp_min(1)
            rows[str(task)] = {"samples": int(moments[0]),
                "advantage_rms_raw": float((moments[1] / n).sqrt()),
                "advantage_rms_scaled": float((moments[2] / n).sqrt()),
                "return_mean": float(moments[3] / n),
                "return_std": float((moments[4] / n - (moments[3] / n).square()).clamp_min(0).sqrt()),
                "popart_mean": float(head.mean[task]), "popart_std": float(head.std[task])}
            if (self.gradient_diagnostics_every and
                    self.update_count % self.gradient_diagnostics_every == 0):
                indices = mask.nonzero().flatten()[:self.diagnostic_samples]
                logp, _, _ = self.agent(data["observations"][indices], table[data["task_ids"][indices]],
                                       data["actions"][indices], data["task_ids"][indices])
                params = [*self.agent.actor.parameters(), self.agent.log_std]
                gradient = torch.autograd.grad(-(logp * advantages[indices]).sum(), params)
                flat = torch.cat([g.flatten() for g in gradient])
                count = torch.tensor(float(indices.numel()), device=flat.device)
                if dist.is_initialized():
                    dist.all_reduce(flat)
                    dist.all_reduce(count)
                rows[str(task)]["actor_gradient_norm_scaled_probe"] = float((flat / count.clamp_min(1)).norm())
                rows[str(task)]["gradient_probe_samples"] = int(count)
        return rows

    def update(self, buffer, task_embedding_table):
        cfg = self.config
        table = task_embedding_table.detach()
        buffer.compute_returns_and_advantages(cfg.gamma, cfg.gae_lambda)
        data = buffer.flatten()
        for name in ("observations", "actions", "log_probs", "values", "returns", "advantages"):
            if not torch.isfinite(data[name]).all():
                raise FloatingPointError(f"Non-finite {name} in PPO rollout")
        head = self.agent.popart
        ids = data["task_ids"]
        if ids.min() < 0 or ids.max() >= head.out_features:
            raise ValueError("Task IDs must index the selected-task table and value heads")
        # Raw GAE above must precede the once-per-rollout statistics update.
        head.update(data["returns"], ids)
        targets = head.normalize(data["returns"], ids)
        old_values = head.normalize(data["values"], ids)
        advantages = data["advantages"] / head.std[ids].to(data["advantages"].dtype)
        self.update_count += 1
        diagnostics = self._task_diagnostics(data, table, advantages)
        local_count = ids.numel()
        local_batch = cfg.minibatch_size // world_size()
        reports, norms = [], []
        stopped, steps, optimized, evaluated, epochs = False, 0, 0, 0, 0
        self.agent.train()
        for _ in range(cfg.num_epochs):
            permutation = torch.randperm(local_count, device=buffer.device)
            for start in range(0, local_count, local_batch):
                ix = permutation[start:start + local_batch]
                logp, entropy, values = self.network(data["observations"][ix], table[ids[ix]],
                                                    data["actions"][ix], ids[ix])
                log_ratio = logp - data["log_probs"][ix]
                ratio = log_ratio.exp()
                policy_loss = -torch.minimum(advantages[ix] * ratio,
                    advantages[ix] * ratio.clamp(1 - cfg.clip_range, 1 + cfg.clip_range)).mean()
                prediction = values
                if cfg.clip_range_vf is not None:
                    # Configured clipping remains in raw units, then converts per task.
                    limit = cfg.clip_range_vf / head.std[ids[ix]].to(values.dtype)
                    prediction = old_values[ix] + (values - old_values[ix]).clamp(-limit, limit)
                value_loss = (prediction - targets[ix]).square().mean()
                loss = policy_loss + cfg.value_coef * value_loss - cfg.entropy_coef * entropy.mean()
                report = average(torch.stack((policy_loss, value_loss, entropy.mean(),
                    ((ratio - 1) - log_ratio).mean(), ((ratio - 1).abs() > cfg.clip_range).float().mean())))
                reports.append(report)
                evaluated += ix.numel() * world_size()
                if not torch.isfinite(report).all() or not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite distributed PPO loss")
                self.optimizer.zero_grad(set_to_none=True)
                if cfg.target_kl is not None and report[3] > 1.5 * cfg.target_kl:
                    # Complete DDP's reducer on all ranks before leaving this epoch.
                    (loss * 0).backward()
                    stopped = True
                    break
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(self.agent.parameters(), cfg.max_grad_norm)
                if not torch.isfinite(norm):
                    raise FloatingPointError("Non-finite PPO gradient")
                self.optimizer.step()
                norms.append(norm.detach())
                steps += 1
                optimized += ix.numel() * world_size()
            if stopped:
                break
            epochs += 1
        metrics = dict(zip(("policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction"),
                           torch.stack(reports).mean(0).cpu().tolist()))
        metrics.update(gradient_norm=float(torch.stack(norms).mean()) if norms else 0.,
            optimizer_steps=steps, epochs_completed=epochs, early_stopped=stopped,
            sample_count=local_count * world_size(), optimized_samples=optimized,
            evaluated_samples=evaluated, optimization_pass_equivalents=optimized / (local_count * world_size()),
            popart_updates=int(head.updates), task_diagnostics=diagnostics)
        return metrics
