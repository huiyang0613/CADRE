"""Prior-course completion states as course starts (curriculum.entry_states, prior_course_completion_v1).

While training, every world that first holds a course target in an episode records its restorable
physical state into that course's bounded cache. Training a course starts a fixed fraction of its
non-rehearsal episodes from the previous course's cache; the rest keep the reset bank and original starts.
When a course has not been evaluated yet and the previous course's cache holds enough states, a fixed
evaluation pool is frozen from it and recorded in the curriculum state; that course's current-cohort
evaluations start from the pool. The original-start cohort, full_task's native success and the final
test are unchanged. Caches live in the learner's memory and refill after a restart or in a branch.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

POLICY = "prior_course_completion_v1"


def options(cfg):
    value = cfg.get("curriculum", {}).get("entry_states")
    if not value:
        return None
    if (set(value) != {"policy_id", "fraction", "capacity", "evaluation_states"} or value["policy_id"] != POLICY
            or not 0 < value["fraction"] < 1 or type(value["capacity"]) is not int or value["capacity"] < 1
            or type(value["evaluation_states"]) is not int or not 1 <= value["evaluation_states"] <= value["capacity"]):
        raise ValueError("entry_states is {policy_id: prior_course_completion_v1, fraction in (0,1), capacity, evaluation_states}")
    return value


def backend(cfg):
    if not cfg.get("isaaclab"):
        raise ValueError("Prior-course entry states are implemented for Isaac Lab tasks")
    from cadre_isaaclab import entry_states
    return entry_states


class Cache:
    """A bounded ring of restorable states for one course."""
    def __init__(self, capacity):
        self.capacity, self.size, self.cursor, self.tensors = capacity, 0, 0, None

    def add(self, states):
        import torch
        n = len(next(iter(states.values())))
        if not n:
            return
        if self.tensors is None:
            self.tensors = {k: torch.zeros((self.capacity, *v.shape[1:]), dtype=v.dtype, device=v.device)
                            for k, v in states.items()}
        slots = (self.cursor + torch.arange(n, device=next(iter(states.values())).device)) % self.capacity
        for key, value in states.items():
            self.tensors[key][slots] = value
        self.cursor = (self.cursor + n) % self.capacity
        self.size = min(self.capacity, self.size + n)

    def take(self, rows):
        return {k: v[rows] for k, v in self.tensors.items()}


class EntryStates:
    def __init__(self, cfg):
        self.options, self.module = options(cfg), backend(cfg)
        self.caches, self.reached = {}, {}

    def cache(self, index):
        return self.caches.setdefault(index, Cache(self.options["capacity"]))

    def observe(self, group):
        """Record worlds whose course target became held this step (first time in the episode)."""
        import torch
        session = group.reward
        reached = session.current_reached
        previous = self.reached.get(id(group))
        fresh = (session.steps <= 1)[:, None]
        was = torch.zeros_like(reached) if previous is None else previous & ~fresh
        self.reached[id(group)] = reached.clone()
        rising = reached & ~was
        names = [*session.extra_programs]
        for index, course in enumerate(session.course_ids[:-1]):
            if index > session.course_index or course not in names:
                continue
            ids = torch.nonzero(rising[:, names.index(course) + session.fixed_goals]).flatten()
            if len(ids):
                self.cache(index).add(self.module.capture(group, ids))

    def freeze_if_due(self, coordinator, output, update):
        """Freeze the current course's evaluation pool from the previous course's cache, once, before its first evaluation."""
        import torch
        state = coordinator.state
        index = state["course_index"]
        course = coordinator.courses[index]
        pools = state.setdefault("entry_pools", {})
        if not index or course in pools or state["last_review_update"] > state["course_started_update"]:
            return None
        cache = self.caches.get(index - 1)
        count = self.options["evaluation_states"]
        if cache is None or cache.size < count:
            return None
        generator = torch.Generator(device="cpu").manual_seed(update)
        rows = torch.randperm(cache.size, generator=generator)[:count].to(cache.tensors["joint_pos"].device)
        pool = {k: v.cpu() for k, v in cache.take(rows).items()}
        target = Path(output)/"entry_states"/f"{course}.pt"
        target.parent.mkdir(exist_ok=True)
        torch.save(pool, target)
        pools[course] = {"path": str(target), "sha256": hashlib.sha256(target.read_bytes()).hexdigest(), "count": count,
                         "from_course": coordinator.courses[index - 1], "update": update, "cache_size": cache.size}
        return pools[course]


def load_pool(entry, device):
    import torch
    target = Path(entry["path"])
    if hashlib.sha256(target.read_bytes()).hexdigest() != entry["sha256"]:
        raise ValueError("Frozen entry-state pool changed: " + str(target))
    return {k: v.to(device) for k, v in torch.load(target, map_location="cpu", weights_only=True).items()}
