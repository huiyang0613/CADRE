"""GPU sampling of verified near-to-far reset states; no physics steps in reset.

state_bank_near_to_far_v1 samples a demonstration-free bank of settled Isaac states derived
from the declared official initial states (see cadre_libero.initial_states).
"""
import torch

from cadre.framework.config import read, digest

STATE_BANK = "state_bank_near_to_far_v1"
LEVELS = ["near", "middle", "far", "original"]


def options(cfg):
    return cfg.get("curriculum", {}).get("reset", {})


def make(group, cfg):
    return StateBankReset(group, cfg)


def validate(cfg):
    c = options(cfg)
    if not c:
        return
    if c.get("mode") != STATE_BANK:
        raise ValueError("Unknown reset curriculum")
    return validate_state_bank(cfg)


def validate_state_bank(cfg):
    from cadre.framework.backends.isaac import training_rows
    from .initial_states import load
    c = options(cfg)
    if not cfg.get("initial_states"):
        raise ValueError("A state-bank reset curriculum needs declared official initial states")
    if not 0 <= c["original_fraction"] < 1:
        raise ValueError("Invalid original reset fraction")
    if [x["id"] for x in c["levels"]] != LEVELS:
        raise ValueError("Reset levels must progress to original starts")
    bank = load(c["bank"], c["bank_hash"])
    official = load(cfg["initial_states"]["official"]["path"], cfg["initial_states"]["official"]["sha256"])
    if bank["task_id"] != cfg["tasks"][0] or official["task_id"] != cfg["tasks"][0]:
        raise ValueError("Reset bank or official states belong to another task")
    cut = training_rows(cfg["initial_states"], len(official["rows"]))
    partition = bank["partition"]
    if (partition["training_inits"] != list(range(cut))
            or partition["heldout_inits"] != list(range(cut, len(official["rows"])))
            or bank["generator"].get("demonstrations_used") is not False):
        raise ValueError("Reset bank partition differs from the official training split, or used demonstrations")
    for level in c["levels"][:-1]:
        for split, inits in (("train", partition["training_inits"]), ("heldout", partition["heldout_inits"])):
            rows = [r for r in bank["rows"] if r["level"] == level["id"] and r["split"] == split]
            if len(rows) < 10 or any(r["init_index"] not in inits for r in rows):
                raise ValueError("Invalid or insufficient reset bank partition")
            lower, upper = level["distance_m"]
            if any(not lower <= r["distance_m"] < upper for r in rows):
                raise ValueError("Reset bank distance outside configured level")


class StateBankReset:
    """Near/middle/far bank states for a fraction of resets; the rest keep the declared state.

    Training draws the current level's training rows. Evaluation worlds [0, N) start
    from the level's held-out rows in order; worlds [N, 2N) keep the validation pool
    state the declared reset wrote. At the original level every reset keeps it.
    """

    def __init__(self, group, cfg):
        from .initial_states import StateWriter, load
        self.group, self.cfg, self.options = group, cfg, options(cfg)
        if not hasattr(group, "initial_states"):
            raise ValueError("State-bank resets extend declared initial states")
        bank = load(self.options["bank"], self.options["bank_hash"])
        self.rows = bank["rows"]
        self.writer = StateWriter(group, bank)
        self.level = 0
        self.evaluation = cfg.get("runtime_mode") == "evaluation"
        self.generator = torch.Generator(device=group.device).manual_seed(group.seed + 271828)
        self.pools = {(i, split): torch.tensor([n for n, r in enumerate(self.rows)
                       if r["level"] == level["id"] and r["split"] == split], device=group.device)
                      for i, level in enumerate(self.options["levels"][:-1]) for split in ("train", "heldout")}
        self.last_indices = torch.full((group.num_envs,), -1, device=group.device, dtype=torch.long)
        self.counts = torch.zeros(4, device=group.device, dtype=torch.long)

    def reset(self, ids, *, bank_indices=None):
        self.last_indices[ids] = -1
        if bank_indices is None:
            if self.level == len(self.options["levels"]) - 1:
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
        if not len(ids):
            return
        self.writer.write(ids, bank_indices)
        self.last_indices[ids] = bank_indices
        self.counts[self.level] += len(ids)

    def initial_id(self, index):
        i = int(self.last_indices[index])
        return self.rows[i]["id"] if i >= 0 else self.group.initial_states.initial_id(index)

