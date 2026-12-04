"""Task-wise PopArt with globally pooled moments and output-preserving updates.

Statistics use one EMA update per fresh PPO rollout, never per optimizer epoch.
Targets and bootstrap values outside this module remain in original reward units.
"""
from __future__ import annotations

import math
import torch
from torch import nn
import torch.distributed as dist


class PopArt(nn.Linear):
    def __init__(self, in_features, num_tasks, *, beta=0.01, min_std=0.01,
                 enabled=True, device=None):
        if not 0 < beta <= 1 or not math.isfinite(min_std) or min_std <= 0:
            raise ValueError("PopArt requires 0 < beta <= 1 and finite min_std > 0")
        super().__init__(in_features, num_tasks, device=device)
        nn.init.orthogonal_(self.weight, gain=1.)
        nn.init.zeros_(self.bias)
        self.beta, self.min_std, self.enabled = beta, min_std, enabled
        for name, value in (("mean", 0.), ("second", 1.), ("std", 1.), ("count", 0.)):
            self.register_buffer(name, torch.full((num_tasks,), value, dtype=torch.float64, device=device))
        self.register_buffer("updates", torch.zeros((), dtype=torch.long, device=device))

    def normalize(self, values, task_ids):
        return (values - self.mean[task_ids].to(values.dtype)) / self.std[task_ids].to(values.dtype)

    def denormalize(self, values, task_ids):
        return values * self.std[task_ids].to(values.dtype) + self.mean[task_ids].to(values.dtype)

    @torch.no_grad()
    def update(self, targets, task_ids):
        if not self.enabled:
            return
        values = targets.flatten().double()
        ids = task_ids.flatten()
        moments = torch.zeros((3, self.out_features), dtype=torch.float64, device=values.device)
        moments[0].scatter_add_(0, ids, torch.ones_like(values))
        moments[1].scatter_add_(0, ids, values)
        moments[2].scatter_add_(0, ids, values.square())
        if dist.is_initialized():
            dist.all_reduce(moments)
        if not torch.isfinite(moments).all():
            raise FloatingPointError("Non-finite PopArt target moments")
        count, total, square = moments
        active = count > 0
        # Initialize from the first real batch; unseen heads retain identity stats.
        rate = torch.where(self.count == 0, 1., self.beta).to(self.mean.dtype) * active
        mean = self.mean.lerp(total / count.clamp_min(1), rate)
        second = self.second.lerp(square / count.clamp_min(1), rate)
        std = (second - mean.square()).clamp_min(self.min_std ** 2).sqrt()
        std = torch.where(active, std, self.std)
        scale = self.std / std
        self.weight.mul_(scale.to(self.weight.dtype)[:, None])
        self.bias.copy_(((self.std * self.bias.double() + self.mean - mean) / std).to(self.bias.dtype))
        self.mean.copy_(mean)
        self.second.copy_(second)
        self.std.copy_(std)
        self.count.add_(count)
        self.updates.add_(1)
