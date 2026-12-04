"""Physical-state near/middle/far reset bank, using the existing cohort protocol."""
from __future__ import annotations

import torch

from .initial_states import TRAIN_SEEDS, StateWriter, load

STATE_BANK = "state_bank_near_to_far_v1"
LEVELS = ("near", "middle", "far", "original")


def validate(cfg):
    import hashlib
    from cadre.framework.config import path
    options = cfg.get("curriculum", {}).get("reset", {})
    if not options:
        return
    if options.get("mode") != STATE_BANK or not 0 <= options["original_fraction"] < 1:
        raise ValueError("Isaac Lab tasks require a demonstration-free physical state bank")
    if tuple(level["id"] for level in options["levels"]) != LEVELS:
        raise ValueError("Reset levels must progress near/middle/far/original")
    bank = load(options["bank"], options["bank_hash"])
    if bank["kind"] != "reset_bank" or bank["task_id"] != cfg["tasks"][0] or bank["generator"]["demonstrations_used"] is not False:
        raise ValueError("Invalid reset-bank provenance")
    validation = cfg["initial_states"]["pools"]["validation"]
    pool = load(validation["path"], validation["sha256"])
    if bank["validation_pool_sha256"] != hashlib.sha256(path(validation["path"]).read_bytes()).hexdigest():
        raise ValueError("Reset bank was built from a different validation pool")
    heldout = {row["seed"] for row in pool["rows"]}
    for level in options["levels"][:-1]:
        for split in ("train", "heldout"):
            rows = [r for r in bank["rows"] if r["level"] == level["id"] and r["split"] == split]
            if len(rows) < 10:
                raise ValueError("Insufficient reset-bank coverage")
            low, high = level["distance_m"]
            for row in rows:
                if not low <= row["distance_m"] < high:
                    raise ValueError("Reset-bank grip-point distance outside its level")
                if not (TRAIN_SEEDS[0] <= row["seed"] < TRAIN_SEEDS[1] if split == "train" else row["seed"] in heldout):
                    raise ValueError("Reset-bank partition leaks evaluation seeds")


def make(group, cfg):
    return StateBankReset(group, cfg)


class StateBankReset:
    def __init__(self, group, cfg):
        self.group, self.cfg = group, cfg
        self.options = cfg["curriculum"]["reset"]
        bank = load(self.options["bank"], self.options["bank_hash"])
        self.rows, self.writer = bank["rows"], StateWriter(group, bank)
        self.level = 0
        self.evaluation = cfg.get("runtime_mode") == "evaluation"
        self.generator = torch.Generator(device=group.device).manual_seed(group.seed + 271828)
        self.pools = {(i, split): torch.tensor([j for j, row in enumerate(self.rows)
                       if row["level"] == level and row["split"] == split], device=group.device)
                      for i, level in enumerate(LEVELS[:-1]) for split in ("train", "heldout")}
        self.last_indices = torch.full((group.num_envs,), -1, device=group.device, dtype=torch.long)
        self.counts = torch.zeros(4, device=group.device, dtype=torch.long)
        # Prior-course entry starts (cadre.framework.entry_states): a training cache or a frozen evaluation pool.
        self.entry_cache = self.entry_pool = self.entry_course = None
        self.entry_fraction, self.entry_count = 0., 0
        self.entry_started = torch.zeros(group.num_envs, device=group.device, dtype=torch.bool)
        self.entry_rows = torch.full((group.num_envs,), -1, device=group.device, dtype=torch.long)

    def reset(self, ids, *, bank_indices=None):
        self.last_indices[ids] = -1
        self.entry_started[ids] = False
        if bank_indices is None:
            ids = self._entry(ids)
            if self.level == 3:
                self.counts[-1] += len(ids)
                return
            if self.evaluation:
                chosen = ids[ids < self.cfg["eval_episodes"]]
                pool = self.pools[self.level, "heldout"]
                bank_indices = pool[chosen % len(pool)]
            else:
                chosen = ids[torch.rand(len(ids), device=ids.device, generator=self.generator)
                             >= self.options["original_fraction"]]
                pool = self.pools[self.level, "train"]
                bank_indices = pool[torch.randint(len(pool), (len(chosen),), device=ids.device, generator=self.generator)]
            self.counts[-1] += len(ids) - len(chosen)
            ids = chosen
        if len(ids):
            self.writer.write(ids, bank_indices)
            self.last_indices[ids] = bank_indices
            self.counts[self.level] += len(ids)

    def _entry(self, ids):
        """Start some worlds from prior-course completion states; return the worlds left to the bank."""
        from cadre_isaaclab.entry_states import write
        if self.evaluation and self.entry_pool is not None:
            chosen = ids[ids < self.cfg["eval_episodes"]]
            rows = chosen % len(self.entry_pool["joint_pos"])
            states = {k: v[rows] for k, v in self.entry_pool.items()}
        elif not self.evaluation and self.entry_cache is not None and self.entry_cache.size:
            chosen = ids[torch.rand(len(ids), device=ids.device, generator=self.generator) < self.entry_fraction]
            rows = torch.randint(self.entry_cache.size, (len(chosen),), device=ids.device, generator=self.generator)
            states = self.entry_cache.take(rows)
        else:
            return ids
        if len(chosen):
            write(self.group, chosen, states)
            self.entry_started[chosen] = True
            self.entry_rows[chosen] = rows
            self.entry_count += len(chosen)
        return ids[~torch.isin(ids, chosen)]

    def initial_id(self, index):
        if bool(self.entry_started[index]):
            source = "pool" if self.evaluation else "cache"
            return f"entry/{self.entry_course}/{source}/{int(self.entry_rows[index])}"
        row = int(self.last_indices[index])
        if row < 0:
            return self.group.initial_states.initial_id(index)
        entry = self.rows[row]
        return f"{entry['level']}/{entry['split']}/{entry['id']}"
