"""Read-only curriculum metrics, with explicit episode and reset denominators.

All completed episodes across all ranks are counted before asynchronous reset.
These observations never participate in reward, termination or promotion.
"""
import copy

import torch
import torch.distributed as dist

from .config import digest, path, read


def _counts(values, target, names):
    completed, timeouts, failures, *successes = (int(x) for x in values)
    counts = dict(zip(names, successes))
    rates = {name: count / completed if completed else None for name, count in counts.items()}
    return {"completed_episodes": completed, "success_counts": counts, "success_rates": rates,
            "target_successes": counts[target], "target_success_rate": rates[target],
            "native_success_rate": rates["native_success"], "timeouts": timeouts, "physical_failures": failures}


class CurriculumStatistics:
    def __init__(self, runtime, saved=None):
        self.runtime = runtime
        self.device = runtime.cfg["device"]
        from .curriculum_spec import metric_names
        self.names = metric_names(runtime.cfg)
        shape = (len(runtime.groups), 2, 3 + len(self.names))
        self.rollout = torch.zeros(shape, dtype=torch.float64, device=self.device)
        # Rehearsal episodes train the previous course; they are counted apart from the cohorts.
        self.rehearsal = torch.zeros((len(runtime.groups), shape[-1]), dtype=torch.float64, device=self.device)
        self.total = torch.zeros_like(self.rollout)
        self.reset_previous = torch.zeros((len(runtime.groups), 4), dtype=torch.float64, device=self.device)
        self.reset_total = torch.zeros_like(self.reset_previous)
        self.identity = None
        self.coverage_start_update = None
        if saved:
            if saved["schema_version"] != "cadre.curriculum_statistics.v1":
                raise ValueError("Unknown curriculum statistics checkpoint")
            completed = torch.tensor(saved["completed_counts"], dtype=torch.float64, device=self.device)
            resets = torch.tensor(saved["reset_counts"], dtype=torch.float64, device=self.device)
            # Counts of another course structure belong to another identity; begin_rollout restarts them.
            if completed.shape == self.total.shape and resets.shape == self.reset_total.shape:
                self.identity = saved["identity"]
                self.coverage_start_update = saved["coverage_start_update"]
                self.total.copy_(completed)
                self.reset_total.copy_(resets)

    def begin_rollout(self, update):
        self.summary = self.runtime.curriculum.summary()
        identity = digest({"curriculum": self.summary, "descriptors": {
            g.task["task_id"]: g.bridge.descriptor for g in self.runtime.groups}})
        if identity != self.identity:
            self.identity, self.coverage_start_update = identity, update
            self.total.zero_(); self.reset_total.zero_()
        self.rollout.zero_(); self.rehearsal.zero_()

    @torch.no_grad()
    def observe(self, result):
        n = self.runtime.cfg["envs_per_task"]
        for gi, group in enumerate(self.runtime.groups):
            sl = slice(gi*n, (gi+1)*n)
            done = (result["terminated"] | result["truncated"])[sl]
            subgoal = result["info"][gi]["curriculum_terminated"]
            failed = result["terminated"][sl] & ~result["success"][sl] & ~subgoal
            values = torch.cat((torch.ones_like(done)[:, None], result["truncated"][sl, None],
                                failed[:, None], group.reward.reached), dim=1).double()
            original = (group.reset_curriculum.last_indices < 0 if hasattr(group, "reset_curriculum")
                        else torch.ones_like(done))
            rehearsing = group.reward.rehearsing() if hasattr(group.reward, "rehearsing") else None
            if rehearsing is not None:
                self.rehearsal[gi] += (values * (done & rehearsing)[:, None]).sum(0)
                done = done & ~rehearsing
            for cohort, selected in enumerate((~original, original)):
                self.rollout[gi, cohort] += (values * (done & selected)[:, None]).sum(0)

    @torch.no_grad()
    def finish_rollout(self, update):
        reset_counts = torch.zeros_like(self.reset_previous)
        active = torch.zeros((len(self.runtime.groups), 2), dtype=torch.float64, device=self.device)
        for gi, group in enumerate(self.runtime.groups):
            if hasattr(group, "reset_curriculum"):
                counts = group.reset_curriculum.counts.double()
                reset_counts[gi] = counts - self.reset_previous[gi]
                self.reset_previous[gi].copy_(counts)
                original = group.reset_curriculum.last_indices < 0
                active[gi] = torch.stack(((~original).sum(), original.sum()))
            else:
                active[gi, 1] = group.num_envs
        # One small collective per rollout. Never average per-rank percentages.
        packed = torch.cat((self.rollout.flatten(), reset_counts.flatten(), active.flatten(), self.rehearsal.flatten()))
        if dist.is_initialized():
            dist.all_reduce(packed)
        a, b, c = self.rollout.numel(), reset_counts.numel(), active.numel()
        self.rollout.copy_(packed[:a].reshape_as(self.rollout))
        reset_counts = packed[a:a+b].reshape_as(reset_counts)
        active = packed[a+b:a+b+c].reshape_as(active)
        self.rehearsal.copy_(packed[a+b+c:].reshape_as(self.rehearsal))
        rehearsal_rows = self.rehearsal.cpu().tolist()
        previous_target = (self.summary.get("prior_targets") or [None])[-1]
        self.total += self.rollout; self.reset_total += reset_counts
        local_rows, totals, resets, resets_total, occupancy = (
            value.cpu().tolist() for value in (self.rollout, self.total, reset_counts, self.reset_total, active))
        tasks = []
        for gi, group in enumerate(self.runtime.groups):
            def episodes(rows):
                return {"all": _counts([sum(v) for v in zip(*rows)], self.summary["target"], self.names),
                        **{name: _counts(rows[i], self.summary["target"], self.names)
                           for i, name in enumerate(("current_distance", "original"))}}
            def sampling(counts):
                count = int(sum(counts))
                return {"resets": count, "counts_by_level": dict(zip(("near", "middle", "far", "original"), map(int, counts))),
                        "original_fraction": counts[-1] / count if count else None}
            tasks.append({"task_id": group.task["task_id"], "this_update": episodes(local_rows[gi]),
                "since_logging_start": episodes(totals[gi]), "reset_sampling_this_update": sampling(resets[gi]),
                "reset_sampling_since_logging_start": sampling(resets_total[gi]),
                "active_environments": dict(zip(("current_distance", "original"), map(int, occupancy[gi]))),
                **({"rehearsal_this_update": {**_counts(rehearsal_rows[gi], previous_target, self.names),
                    "course_target": previous_target, "excluded_from_cohorts": True}}
                   if previous_target and rehearsal_rows[gi][0] else {})})
        return {"schema_version": "cadre.curriculum_statistics.v1", "update": update,
                "coverage_start_update": self.coverage_start_update, "curriculum": copy.deepcopy(self.summary),
                "denominator": "all episodes completed this PPO update across all ranks; success measured before reset",
                "reset_denominator": "reset draws, not active environment occupancy or control steps",
                "tasks": tasks}

    def state_dict(self):
        return {"schema_version": "cadre.curriculum_statistics.v1", "identity": self.identity,
                "coverage_start_update": self.coverage_start_update,
                "completed_counts": self.total.cpu().tolist(), "reset_counts": self.reset_total.cpu().tolist()}


def evaluation_summary(report, filename=None):
    curriculum = report.get("curriculum")
    if not curriculum:
        return None
    target = curriculum["target"]
    def cohort(rows):
        return [{"task_id": row["task_id"], "episode_count": row["episode_count"],
                 "success_counts": row["success_counts"], "success_rates": row["success_rates"],
                 "target_successes": row["success_counts"][target],
                 "target_success_rate": row["success_rates"][target],
                 "native_success_rate": row["success_rates"]["native_success"]} for row in rows]
    return {"update": report["update"], "course": curriculum["course"], "target": target,
            "reset": curriculum.get("reset"), "report": str(filename) if filename else None,
            "current_distance": cohort(curriculum["tasks"]),
            "original": cohort(curriculum.get("original_tasks", [])),
            "evaluation_horizon": "full task; training subgoal termination is disabled"}


def latest_evaluation(cfg, through_update):
    sources = [(path(cfg["output"]), through_update)]
    sources += [(path(s["run"]), min(through_update, s["through_update"]))
                for s in cfg.get("temporal_evidence", {}).get("history_sources", [])]
    candidates = []
    for root, cutoff in sources:
        for f in (root / "evaluations").glob("update_*/report.json"):
            update = int(f.parent.name.split("_")[-1])
            if update <= cutoff:
                candidates.append((update, str(f)))
    for _, filename in sorted(candidates, reverse=True):
        value = evaluation_summary(read(filename), filename)
        if value:
            return value
    return None


def evaluation_line(summary):
    if not summary:
        return "  Curriculum evaluation: not yet available"
    parts = []
    for name, rows in (("current-distance", summary["current_distance"]), ("original-start", summary["original"])):
        for row in rows:
            parts.append(f"{name} target={row['target_success_rate']:.1%} "
                         f"({row['target_successes']}/{row['episode_count']}), full_task={row['native_success_rate']:.1%}")
    reset = summary.get("reset") or {}
    return (f"  Curriculum evaluation @update {summary['update']} "
            f"(course={summary['course']}, reset={reset.get('id', 'original')}): " + "; ".join(parts))
