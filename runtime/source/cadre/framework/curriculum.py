"""Opt-in prefix curriculum with frozen physical evaluation and local feedback.

Without reset options, training starts from the ordinary scene reset. With
demo resets, near-to-far difficulty is tracked independently of the reward
prefix. Evaluation runs the full task, with separate current/original cohorts.
A separate immutable reward interpreter measures progress;
feedback cannot edit this reference or manufacture promotion by raising scores.
"""
from __future__ import annotations

import copy
import math

from .config import digest, path, read

SCHEMA = "cadre.curriculum.v1"


def enabled(cfg):
    return cfg.get("curriculum", {}).get("enabled", False)


def validate(cfg):
    c = cfg["curriculum"]
    if c.get("schema_version") != SCHEMA or c.get("enabled") is not True:
        raise ValueError("Unknown curriculum configuration")
    if len(cfg["tasks"]) != 1 or cfg.get("simulation_backend", "isaac_physx") != "isaac_physx":
        raise ValueError("The curriculum is defined for one Isaac Lab task")
    if not cfg.get("constraint_program", {}).get("enabled") or cfg["constraint_program"].get("diagnostics_mode") != "preserve_v1":
        raise ValueError("Curriculum requires preserved program diagnostics")
    if cfg.get("training_episode_mode") != "native_termination":
        raise ValueError("Curriculum requires native episode semantics")
    if cfg["feedback"]["enabled"] and cfg["feedback"].get("trigger") not in {"updates", "curriculum_stall"}:
        raise ValueError("Curriculum requires evaluation-boundary feedback scheduling")
    if cfg["feedback"].get("trigger") == "curriculum_stall":
        if (not cfg["feedback"]["enabled"] or cfg["feedback"].get("stall_evaluations") != 5
                or c.get("consecutive_evaluations") not in (1, 2) or c.get("promotion_trigger") != "evaluation"
                or c.get("min_course_updates") != 0 or c.get("require_retention_for_promotion") is not False):
            raise ValueError("CADRE scheduling requires one or two passes/five non-advances with no extra promotion gates")
    if not cfg["feedback"]["enabled"] and c.get("promotion_trigger", "feedback") != "evaluation":
        raise ValueError("Curriculum without feedback requires evaluation-based promotion")
    from .curriculum_spec import validate_courses, validate_training_transitions
    validate_courses(cfg)
    validate_training_transitions(cfg)
    for course in c["courses"]:
        if type(course["horizon"]) is not int or not 1 <= course["horizon"] <= cfg["horizon"]:
            raise ValueError("Invalid course time limit")
    if c["courses"][-1]["horizon"] != cfg["horizon"]:
        raise ValueError("Final curriculum course must restore the full horizon")
    if c.get("prefix_reward_mode") != "potential_progress_v1" or c.get("subgoal_bonus") != 1.:
        raise ValueError("Prefix courses require potential progress plus a one-time unit completion bonus")
    trigger = c.get("promotion_trigger", "feedback")
    if trigger not in ("feedback", "evaluation"):
        raise ValueError("Unknown curriculum promotion trigger")
    if type(c.get("require_retention_for_promotion", True)) is not bool:
        raise ValueError("Invalid curriculum retention gate")
    for name in ("consecutive_evaluations", "success_hold_steps", "min_evaluation_episodes"):
        if type(c[name]) is not int or c[name] < 1:
            raise ValueError("Invalid curriculum count: " + name)
    if type(c["min_course_updates"]) is not int or c["min_course_updates"] < 0:
        raise ValueError("Invalid curriculum count: min_course_updates")
    if trigger == "feedback" and c["min_course_updates"] < cfg["temporal_evidence"]["window_updates"]:
        raise ValueError("Course must span a complete evidence window")
    if cfg["feedback"]["every_updates"] < cfg["temporal_evidence"]["window_updates"]:
        raise ValueError("Feedback interval must span a complete single-version evidence window")
    if c["min_evaluation_episodes"] > cfg["eval_episodes"]:
        raise ValueError("Curriculum requires more evaluation episodes than configured")
    for name in ("promotion_rate", "retention_rate", "min_effect_delta"):
        if not isinstance(c[name], (float, int)) or isinstance(c[name], bool) or not 0 < c[name] <= 1:
            raise ValueError("Invalid curriculum rate: " + name)
    reference = read(c["reference_descriptors"])
    if digest(reference) != c["reference_descriptor_hash"] or set(reference) != set(cfg["tasks"]):
        raise ValueError("Frozen curriculum reference changed")
    for descriptor in reference.values():
        validate_descriptor(descriptor, cfg)
    if c.get("reset"):
        validate_reset = reset_module(cfg).validate
        validate_reset(cfg)
    from .stall_reseed import options as stall_response
    stall_response(cfg)


def reset_module(cfg):
    """The scene adapter's physical reset bank: LIBERO-on-Isaac or an official Isaac Lab task."""
    if cfg.get("isaaclab"):
        from cadre_isaaclab import reset_curriculum
    else:
        from cadre_libero import reset_curriculum
    return reset_curriculum


def validate_descriptor(descriptor, cfg):
    """Every course potential must name a diagnostic of an existing reward program that reads no action."""
    from cadre.rewards.program import reads_action
    from .curriculum_spec import diagnostic_sources
    programs = {s["id"]: s["constraint"].get("program") for s in descriptor["stages"]}
    for stage, name in diagnostic_sources(cfg):
        if not programs.get(stage) or name not in programs[stage].get("diagnostics", {}):
            raise ValueError(f"Curriculum potential diagnostic is missing: {stage}/{name}")
    for course in cfg["curriculum"]["courses"]:
        for source in course.get("potential", []):
            if source["source"] != "diagnostic" or not programs.get(source["stage"]):
                continue
            diagnostics = programs[source["stage"]].get("diagnostics", {})
            # A course-local redesign output takes precedence over the named diagnostic.
            for name in (f"course_{course['id']}_{source['name']}", source["name"]):
                if name in diagnostics and reads_action(programs[source["stage"]], diagnostics[name]):
                    raise ValueError(f"Course potentials measure physical state; {source['stage']}/{name} reads the action")


class RewardSession:
    """Wrapper keeping learned reward and immutable physical measurements separate."""
    def __init__(self, base, descriptor, cfg, reward_config, device):
        from cadre.rewards.program import ProgramConstraintScoreSession
        self.base, self.cfg, self.options = base, cfg, cfg["curriculum"]
        validate_descriptor(descriptor, cfg)
        reference = read(self.options["reference_descriptors"])
        if digest(reference) != self.options["reference_descriptor_hash"]:
            raise ValueError("Frozen curriculum reference changed")
        self.reference = ProgramConstraintScoreSession(reference[descriptor["task_id"]], reward_config,
                                                       device=device, diagnostics_mode="preserve_v1")
        from .curriculum_spec import course_ids, course_targets, event_names, metric_names, physical_programs
        self.course_ids = course_ids(cfg)
        self.course_targets = course_targets(cfg)
        self.metrics = metric_names(cfg)
        self.events = event_names(cfg)
        self.extra_programs = physical_programs(cfg)
        # Each course measures only its own frozen target program.
        from .curriculum_spec import prior_target_weight, rehearsal_fraction, full_task_terminal_value
        self.prior_weight = prior_target_weight(cfg)
        self.rehearsal = rehearsal_fraction(cfg)
        self.absorbing_success = bool(full_task_terminal_value(cfg))
        self.stage_index = {s["id"]: i for i, s in enumerate(descriptor["stages"])}
        self.extra_values = {}
        self.course_index = 0
        # The course trained alongside the current one; None means the one just before it.
        self.rehearsal_index = None
        self.evaluation = cfg.get("runtime_mode") == "evaluation"
        self.allocated = False

    def __getattr__(self, name):
        return getattr(self.base, name)

    def extra_measurements(self, state):
        from .curriculum_spec import evaluate_program
        self.extra_values = {name: evaluate_program(program, state)
                             for name, program in self.extra_programs.items()}

    def rehearsing(self):
        """Training worlds that keep the previous course; none in evaluation or the first course."""
        if not self.rehearsal or self.evaluation or not self.course_index or not self.allocated:
            return None
        return self.env_course < self.course_index

    def previous_index(self):
        return self.course_index - 1 if self.rehearsal_index is None else self.rehearsal_index

    def potential(self):
        rehearsing = self.rehearsing()
        if rehearsing is None:
            return self.course_potential(self.course_index)
        import torch
        return torch.where(rehearsing, self.course_potential(self.previous_index()),
                           self.course_potential(self.course_index))

    def course_potential(self, index):
        import torch
        course = self.options["courses"][index]
        if "potential" not in course:
            # full_task trains on the learned task reward; no prefix shaping.
            return torch.zeros_like(self.steps, dtype=self.base.dtype)
        terms = []
        for source in course["potential"]:
            if source["source"] == "diagnostic":
                diagnostics = self.base.program_results[self.stage_index[source["stage"]]][1]
                # A course-local redesign output takes precedence, as for pick/place credits.
                local = f"course_{course['id']}_{source['name']}"
                value = diagnostics[local] if local in diagnostics else diagnostics[source["name"]]
            else:
                value = self.extra_values[source["course"]]["score"]
            terms.append(source["weight"] * value.to(self.base.dtype))
        phi = torch.stack(terms, dim=1).sum(dim=1)
        if index and self.prior_weight:
            previous = self.options["courses"][index - 1]["id"]
            prior = self.extra_values[previous]["score"].to(self.base.dtype)
            phi = (1. - self.prior_weight) * phi + self.prior_weight * prior
        torch._assert_async((torch.isfinite(phi) & (phi >= 0) & (phi <= 1 + 1e-6)).all(),
                            "Curriculum potentials must be finite in [0,1]")
        return phi

    def reset(self, state, mask=None):
        import torch
        result = self.base.reset(state, mask=mask)
        self.reference.reset(state, mask=mask)
        self.extra_measurements(state)
        like = state["gripper"]["aperture_fraction"]
        if not self.allocated:
            n, device = len(like), like.device
            self.steps = torch.zeros(n, device=device, dtype=torch.long)
            self.runs = torch.zeros(n, len(self.extra_programs), device=device, dtype=torch.long)
            self.reached = torch.zeros(n, len(self.metrics), device=device, dtype=torch.bool)
            self.event_seen = torch.zeros(n, len(self.events), device=device, dtype=torch.bool)
            self.previous_action = torch.zeros(n, 7, device=device)
            self.action_valid = torch.zeros(n, device=device, dtype=torch.bool)
            self.action_transitions = torch.zeros(n, device=device, dtype=torch.long)
            self.gripper_flips = torch.zeros_like(self.action_transitions)
            self.saturated = torch.zeros_like(self.action_transitions)
            self.action_steps = torch.zeros_like(self.action_transitions)
            self.previous_potential = torch.zeros_like(like)
            self.env_course = torch.zeros_like(self.steps)
            self.population = {}
            self.allocated = True
        selected = torch.ones_like(self.steps, dtype=torch.bool) if mask is None else mask
        if self.rehearsal and not self.evaluation and self.course_index:
            previous = torch.rand(len(self.steps), device=self.steps.device) < self.rehearsal
            if getattr(self, "entry_started", None) is not None:
                # A world started from the previous course's completion trains the current course.
                previous &= ~self.entry_started
            self.env_course = torch.where(selected, torch.where(previous, self.previous_index(), self.course_index),
                                          self.env_course)
        else:
            self.env_course.fill_(self.course_index)
        self.steps[selected] = 0
        self.runs[selected] = 0
        self.action_valid[selected] = False
        self.previous_potential = torch.where(selected, self.potential(), self.previous_potential)
        # Finished eval worlds are reset only to keep the reward interpreter callable.
        # Their accumulated evidence must survive those resets until report writing.
        if not self.evaluation:
            self.reached[selected] = False
            self.event_seen[selected] = False
        return result

    def absorbing_bonus(self, reward, succeeded, full_task):
        """Training reward at a full-task success that ends the episode: r_T + gamma/(1-gamma) * r_T."""
        if not self.absorbing_success or succeeded is None or self.evaluation:
            return reward
        gamma = self.cfg["rsl_rl"]["algorithm"]["gamma"]
        absorbed = succeeded.bool() & full_task
        return reward + absorbed.to(reward.dtype) * (gamma / (1. - gamma)) * reward

    def step(self, state, *, terminated=None, truncated=None, succeeded=None):
        import torch
        result = self.base.step(state, terminated=terminated, truncated=truncated)
        # Each course target is its own frozen physical measurement.
        self.extra_measurements(state)
        goals = event = torch.stack([v["complete"].bool() for v in self.extra_values.values()], dim=1)
        holds = [c["hold_steps"] for c in self.options["courses"][:-1]]
        self.steps += 1
        self.runs = torch.where(goals, self.runs + 1, torch.zeros_like(self.runs))
        self.current_event = event
        self.current_reached = self.runs >= self.runs.new_tensor(holds)
        result["curriculum_reference_events"] = event
        if self.evaluation:
            self.observe_population(state)
        rehearsing = None if self.evaluation else self.rehearsing()
        if rehearsing is not None:
            self.rehearsal_step(result, rehearsing, terminated)
            result["reward"] = self.absorbing_bonus(result["reward"], succeeded,
                ~rehearsing & (self.course_ids[self.course_index] == "full_task"))
            result["constraint_score_sum"] = result["shaping"] = result["reward"]
        elif not self.evaluation:
            target = self.course_targets[self.course_index]
            prefix = self.course_ids[self.course_index] != "full_task"
            goal_names = list(self.extra_programs)
            goal = self.current_reached[:, goal_names.index(target)] if prefix else torch.zeros_like(self.steps, dtype=torch.bool)
            if prefix:
                phi = self.potential()
                terminal = goal if terminated is None else goal | terminated
                next_phi = torch.where(terminal, torch.zeros_like(phi), phi)
                gamma = self.cfg["rsl_rl"]["algorithm"]["gamma"]
                result["full_task_reward"] = result["reward"]
                result["curriculum_potential"] = phi
                # True subgoal/failure terminals have zero continuation potential.
                # Timeouts retain phi and are bootstrapped by the ordinary PPO path.
                result["reward"] = gamma * next_phi - self.previous_potential + goal.to(phi.dtype) * self.options["subgoal_bonus"]
                self.previous_potential = phi
            if not prefix:
                result["reward"] = self.absorbing_bonus(result["reward"], succeeded, torch.ones_like(goal))
            result["curriculum_terminated"] = goal
            result["curriculum_truncated"] = (self.steps >= self.options["courses"][self.course_index]["horizon"]) & ~goal
            self.base.closed |= goal | result["curriculum_truncated"]
            self.reference.closed |= goal | result["curriculum_truncated"]
            result["constraint_score_sum"] = result["reward"]
            result["shaping"] = result["reward"]
        return result

    def course_goal(self, index):
        import torch
        if self.course_ids[index] == "full_task":
            return torch.zeros_like(self.steps, dtype=torch.bool)
        goal_names = list(self.extra_programs)
        return self.current_reached[:, goal_names.index(self.course_targets[index])]

    def rehearsal_step(self, result, rehearsing, terminated):
        """Per-world course: rehearsing worlds keep the previous course's potential, subgoal and horizon."""
        import torch
        current, previous = self.course_index, self.previous_index()
        goal = torch.where(rehearsing, self.course_goal(previous), self.course_goal(current))
        prefix = rehearsing | (self.course_ids[current] != "full_task")
        phi = self.potential()
        terminal = goal if terminated is None else goal | terminated
        next_phi = torch.where(terminal, torch.zeros_like(phi), phi)
        gamma = self.cfg["rsl_rl"]["algorithm"]["gamma"]
        shaped = gamma * next_phi - self.previous_potential + goal.to(phi.dtype) * self.options["subgoal_bonus"]
        result["full_task_reward"] = result["reward"]
        result["curriculum_potential"] = phi
        result["reward"] = torch.where(prefix, shaped, result["reward"])
        self.previous_potential = phi
        horizons = self.steps.new_tensor([c["horizon"] for c in self.options["courses"]])
        result["curriculum_terminated"] = goal
        result["curriculum_truncated"] = (self.steps >= horizons[self.env_course]) & ~goal
        result["curriculum_rehearsal"] = rehearsing
        self.base.closed |= goal | result["curriculum_truncated"]
        self.reference.closed |= goal | result["curriculum_truncated"]
        result["constraint_score_sum"] = result["reward"]
        result["shaping"] = result["reward"]

    def observe_population(self, state):
        """Current course-target scores and R0 diagnostics, for per-episode evaluation statistics."""
        import torch
        values = {f"course/{name}": value["score"] for name, value in self.extra_values.items()}
        for stage, i in self.stage_index.items():
            if i not in self.base.program_results:
                continue
            for name, value in self.base.program_results[i][1].items():
                if torch.is_tensor(value) and value.is_floating_point() and value.shape == self.steps.shape:
                    values[f"{stage}/{name}"] = value
        self.current_population = {k: v.detach().float() for k, v in values.items()}

    def record(self, actions, native_success, active=None):
        import torch
        active = torch.ones_like(self.steps, dtype=torch.bool) if active is None else active
        self.event_seen |= self.current_event & active[:, None]
        if self.evaluation and getattr(self, "current_population", None):
            import torch
            for name, value in self.current_population.items():
                best = self.population.setdefault(name, torch.full_like(value, float("-inf")))
                self.population[name] = torch.where(active & torch.isfinite(value), torch.maximum(best, value), best)
        # Metrics are the course targets in order, then native success.
        self.reached[:, :-1] |= self.current_reached & active[:, None]
        self.reached[:, -1] |= native_success & active
        valid = self.action_valid & active
        self.gripper_flips += ((actions[:, -1] > 0) != (self.previous_action[:, -1] > 0)) & valid
        self.action_transitions += valid
        self.saturated += ((actions[:, :6].abs() > 1) & active[:, None]).sum(dim=1)
        self.action_steps += active
        self.previous_action = torch.where(active[:, None], actions, self.previous_action)
        self.action_valid |= active

    def report(self, indices=None):
        indices = slice(None) if indices is None else indices
        flags = self.reached[indices].cpu().tolist()
        seen = self.event_seen[indices].cpu().tolist()
        n = len(flags)
        counts = {name: sum(row[i] for row in flags) for i, name in enumerate(self.metrics)}
        events = self.events
        event_counts = {name: sum(row[i] for row in seen) for i, name in enumerate(events)}
        result = {"episode_count": n, "success_counts": counts,
                "success_rates": {key: value/n for key, value in counts.items()},
                "event_counts": event_counts,
                "conditional_event_rates": {events[i]: (sum(row[i] and row[i-1] for row in seen) / event_counts[events[i-1]]
                    if event_counts[events[i-1]] else None) for i in range(1, len(events))},
                "episodes": [dict(zip(self.metrics, row)) for row in flags],
                "gripper_command_flips_mean": float(self.gripper_flips[indices].float().mean()),
                "gripper_switch_fraction": float(self.gripper_flips[indices].sum()/self.action_transitions[indices].sum().clamp_min(1)),
                "arm_action_saturation_fraction": float(self.saturated[indices].sum()/(6*self.action_steps[indices].sum()).clamp_min(1))}
        if self.population:
            result["population_statistics"] = population_statistics(self.population, indices)
        return result


def population_statistics(population, indices):
    """Distribution over evaluated episodes of each signal's per-episode maximum."""
    import torch
    rows = {}
    for name, values in population.items():
        peak = values[indices]
        peak = peak[torch.isfinite(peak)]
        if not len(peak):
            continue
        q = torch.quantile(peak, peak.new_tensor([0., .25, .5, .75, 1.])).cpu().tolist()
        rows[name] = {"episodes": len(peak), "mean": round(float(peak.mean()), 4),
                      "min": round(q[0], 4), "p25": round(q[1], 4), "median": round(q[2], 4), "p75": round(q[3], 4),
                      "max": round(q[4], 4), "fraction_at_least_0_5": round(float((peak >= .5).float().mean()), 4)}
    return {"statistic": "per-episode maximum over the evaluated episode, then quantiles across episodes",
            "signals": rows}


class Coordinator:
    def __init__(self, cfg, saved=None):
        self.cfg, self.options = cfg, cfg["curriculum"]
        from .curriculum_spec import course_ids, course_targets
        self.courses, self.targets = course_ids(cfg), course_targets(cfg)
        # This identity is pure data; importing the reset simulator here would
        # prevent CPU-only scheduling/recovery checks.
        identity = copy.deepcopy(self.options)
        identity.pop("reference_descriptors", None)
        # Training-only settings: course targets and evaluation are unchanged,
        # and a method revision records when one is introduced.
        for key in ("prior_target_weight", "critic_warmup_updates", "rehearsal_fraction", "full_task_terminal_value",
                    "final_course", "entry_states"):
            # entry_states: each frozen evaluation pool is recorded with its hash in state["entry_pools"].
            identity.pop(key, None)
        if identity.get("reset"):
            identity["reset"].pop("bank", None)
            if identity["reset"].get("randomization"):
                identity["reset"]["randomization"].pop("profile", None)
        self.identity = digest(identity)
        self.state = copy.deepcopy(saved) if saved else {"schema_version": SCHEMA,
            "config_hash": self.identity, "course_index": 0, "course_started_update": 0,
            "last_review_update": 0, "recent": [], "trial": None, "last_trial_effect": None}
        if self.state.get("config_hash") != self.identity:
            raise ValueError("Resume curriculum or reference evaluator changed")
        if self.options.get("reset"):
            self.state.setdefault("reset_level", 0)
            self.state.setdefault("reset_started_update", 0)
        self.stall_scheduling = cfg["feedback"].get("trigger") == "curriculum_stall"
        if self.stall_scheduling:
            if saved and self.state.get("scheduler_schema") != "cadre.curriculum_feedback.v1":
                raise ValueError("Cannot resume counters of another scheduler into the agent scheduler")
            protocol = digest({"curriculum": self.identity, "tasks": cfg["tasks"],
                "success": cfg.get("success"), "eval_episodes": cfg["eval_episodes"],
                "horizon": cfg["horizon"], "seed": cfg.get("_agent_training_seed", cfg["seed"]),
                "eval_every": cfg["eval_every"]})
            defaults = {"scheduler_schema": "cadre.curriculum_feedback.v1",
                "evaluation_protocol_hash": protocol, "pass_streak": 0,
                "no_promotion_count": 0, "last_evaluation_id": None, "last_reward_hash": None,
                "diagnosis_window_id": 0, "diagnosis_request_id": None, "diagnosis_status": None,
                "diagnosis_request": None, "evaluation_ledger": [], "scheduler_events": [],
                "evidence_action": None, "evidence_action_history": [],
                "last_boundary_completed_update": 0, "mastered": False}
            for key, value in defaults.items():
                self.state.setdefault(key, value)
            if self.state["evaluation_protocol_hash"] != protocol:
                raise ValueError("Resume evaluation protocol changed")
            from .course_origin import initialize_counter
            initialize_counter(self)

    def state_dict(self):
        return copy.deepcopy(self.state)

    def sync(self, session):
        """Give a reward session the coordinator's course and the course it rehearses."""
        session.course_index = self.state["course_index"]
        session.rehearsal_index = self.state.get("rehearsal_index")

    def configure(self, runtime):
        for group in runtime.groups:
            self.sync(group.reward)
            if self.options.get("reset"):
                reset_curriculum = reset_module(runtime.cfg).make
                new = not hasattr(group, "reset_curriculum")
                if new:
                    group.reset_curriculum = reset_curriculum(group, runtime.cfg)
                    group.initial_id = group.reset_curriculum.initial_id
                group.reset_curriculum.level = self.state["reset_level"]
                self._configure_entry(runtime, group)
                if new:
                    group.reset()

    def _configure_entry(self, runtime, group):
        from .entry_states import load_pool, options
        value, reset = options(self.cfg), group.reset_curriculum
        if not value or not hasattr(reset, "entry_cache"):
            return
        index = self.state["course_index"]
        reset.entry_course = self.courses[index]
        reset.entry_fraction = value["fraction"]
        group.reward.entry_started = reset.entry_started
        if reset.evaluation:
            entry = self.state.get("entry_pools", {}).get(self.courses[index])
            reset.entry_pool = load_pool(entry, group.device) if entry else None
        elif getattr(runtime, "entry_states", None) is not None and index:
            reset.entry_cache = runtime.entry_states.cache(index - 1)

    def summary(self):
        i = self.state["course_index"]
        result = {"course": self.courses[i], "course_index": i, "course_count": len(self.courses), "target": self.targets[i],
                "course_started_update": self.state["course_started_update"],
                "reference_descriptor_hash": self.options["reference_descriptor_hash"]}
        from .curriculum_spec import DATA_ADAPTER
        # Retention consumers read earlier targets from the evaluated context.
        result.update(course_adapter=DATA_ADAPTER, prior_targets=list(self.targets[:i]))
        if self.stall_scheduling:
            result["evaluation_protocol_hash"] = self.state["evaluation_protocol_hash"]
        if self.options.get("reset"):
            level = self.state["reset_level"]
            result["reset"] = {**self.options["reset"]["levels"][level], "level_index": level,
                "bank_hash": self.options["reset"]["bank_hash"],
                "training_original_fraction": self.options["reset"]["original_fraction"] if level < 3 else 1.,
                "started_update": self.state["reset_started_update"],
                "evaluation": "held-out bank starts at current distance, plus a separate original-start cohort"}
        return result

    def context_id(self):
        return digest({"run": str(path(self.cfg['output'])), "task": self.cfg["tasks"][0],
            "course": self.state["course_index"], "reset": self.state.get("reset_level"),
            "evaluation_protocol_hash": self.state["evaluation_protocol_hash"]})

    def _event(self, reason, update, **details):
        self.state["scheduler_events"].append({"reason": reason, "update": update,
            "pass_streak": self.state["pass_streak"],
            "no_promotion_count": self.state["no_promotion_count"], **details})

    def diagnosis_due(self):
        request = self.state.get("diagnosis_request")
        return bool(request and (not self.state["mastered"] or request.get("kind") == "trial_review")
            and request["context_id"] == self.context_id()
            and self.state["diagnosis_status"] in {"triggered", "queued", "running", "failed"})

    def _decision(self, update, action, **details):
        return {"update": update, **self.summary(), "action": action,
            "diagnosis_due": self.diagnosis_due(), "promotion_progress": self.promotion_progress(),
            **details, "state": self.state_dict()}

    def _evaluation_row(self, report, update):
        if type(update) is not int or update <= self.state["last_review_update"]:
            raise ValueError("Evaluation has no new training since the last consumed checkpoint")
        if report.get("update") != update or not report.get("checkpoint"):
            raise ValueError("Evaluation checkpoint/update identity is incomplete")
        if any(row["checkpoint"] == report["checkpoint"] for row in self.state["evaluation_ledger"]):
            raise ValueError("Evaluation must use a unique checkpoint after new training")
        reference = report["curriculum"]
        if reference["reference_descriptor_hash"] != self.options["reference_descriptor_hash"]:
            raise ValueError("Evaluation reference changed")
        if reference["course_index"] != self.state["course_index"]:
            raise ValueError("Evaluation belongs to another course")
        if reference.get("evaluation_protocol_hash") != self.state["evaluation_protocol_hash"]:
            raise ValueError("Evaluation protocol identity differs")
        if self.options.get("reset") and reference.get("reset") != self.summary()["reset"]:
            raise ValueError("Evaluation reset context differs")
        if len(reference["tasks"]) != 1 or len(report["tasks"]) != 1:
            raise ValueError("Evaluation must cover the configured task exactly once")
        task, native = reference["tasks"][0], report["tasks"][0]
        if task["task_id"] != self.cfg["tasks"][0] or native["task_id"] != task["task_id"]:
            raise ValueError("Evaluation task differs")
        count = task["episode_count"]
        if (type(count) is not int or count < self.options["min_evaluation_episodes"]
                or native["episode_count"] != count):
            raise ValueError("Evaluation sample coverage is insufficient or inconsistent")
        for name in self.targets:
            successes, rate = task["success_counts"][name], task["success_rates"][name]
            if (type(successes) is not int or not 0 <= successes <= count
                    or isinstance(rate, bool) or not isinstance(rate, (int, float))
                    or not math.isfinite(rate) or not 0 <= rate <= 1
                    or abs(rate - successes / count) > 1e-7):
                raise ValueError("Evaluation contains invalid fixed-reference counts/rates")
        reward_hash = report["descriptor_hash"]
        if not isinstance(reward_hash, str) or not reward_hash:
            raise ValueError("Evaluation reward identity is missing")
        if self.state["last_reward_hash"] not in (None, reward_hash):
            raise ValueError("Evaluation reward changed without a recorded activation")
        return {"evaluation_id": digest({"run": str(path(self.cfg["output"])),
                    "update": update, "checkpoint": report["checkpoint"]}),
            "update": update, "checkpoint": report["checkpoint"], "report_hash": digest(report),
            "context_id": self.context_id(), "descriptor_hash": reward_hash,
            "success_rates": copy.deepcopy(task["success_rates"]),
            "event_counts": copy.deepcopy(task["event_counts"]),
            "gripper_switch_fraction": task["gripper_switch_fraction"],
            "arm_action_saturation_fraction": task["arm_action_saturation_fraction"],
            "original_native_success": (report["curriculum"]["original_tasks"][0]["success_rates"]["native_success"]
                                        if report["curriculum"].get("original_tasks") else None),
            "passed_by_native": task["success_rates"]["native_success"] >= self.options["promotion_rate"],
            "passed": (task["success_rates"][self.targets[self.state["course_index"]]] >= self.options["promotion_rate"]
                       or task["success_rates"]["native_success"] >= self.options["promotion_rate"])}

    def _review_stall(self, report, update, *, final=False):
        previous = next((row for row in self.state["evaluation_ledger"] if row["update"] == update), None)
        if previous:
            action = "duplicate_evaluation" if previous["report_hash"] == digest(report) else "invalid_evaluation"
            self._event(action, update)
            return self._decision(update, action, reason="Checkpoint evaluation was already consumed")
        try:
            row = self._evaluation_row(report, update)
        except (ValueError, KeyError, TypeError, IndexError) as exc:
            self._event("invalid_evaluation", update, error=str(exc))
            if self._evidence_review_due(update):
                from .feedback_errors import FeedbackIntegrityError
                raise FeedbackIntegrityError('Evidence collection deadline has no valid fixed evaluation') from exc
            return self._decision(update, "invalid_evaluation", reason=str(exc))
        from .curriculum_spec import final_course_policy
        if self.state.get("early_stop"):
            return self._decision(update, "early_stop", reason="Training already ended early")
        if self.state["mastered"] and not final_course_policy(self.cfg):
            # Under the final-course policy, mastery does not end tracking of the best.
            return self._decision(update, "mastered", reason="Curriculum was already mastered")
        self.state.update(last_review_update=update, last_evaluation_id=row["evaluation_id"],
            last_reward_hash=row["descriptor_hash"])
        self.state["evaluation_ledger"].append(row)
        self.state["recent"].append(row)
        del self.state["recent"][:-2]
        self.state["pass_streak"] = self.state["pass_streak"] + 1 if row["passed"] else 0
        self._observe_trial(update)
        i = self.state["course_index"]
        final_course = self._final_course(row, update) if i == len(self.courses) - 1 else None
        if final_course == "early_stop":
            self._reset_window(update, "early_stop")
            return self._decision(update, "early_stop", evaluation=row, promotion_ready=False,
                                  early_stop=copy.deepcopy(self.state["early_stop"]))
        stalled = i < len(self.courses) - 1 and self._stalled_with_task_success(row)
        if (self.state["pass_streak"] >= self.options["consecutive_evaluations"] or final_course == "level_plateau"
                or stalled):
            if i < len(self.courses) - 1:
                # Task success reached before the final course makes the courses between it and full_task unnecessary.
                skip = stalled or (bool(row.get("passed_by_native")) and i < len(self.courses) - 2)
                following = len(self.courses) - 1 if skip else i + 1
                self.state.update(course_index=following, course_started_update=update, learner_entry_update=update)
                if following > i + 1:
                    self.state["rehearsal_index"] = i
                else:
                    self.state.pop("rehearsal_index", None)
                if skip:
                    self._event("task_success_promotion", update, from_course=self.courses[i],
                                skipped=list(self.courses[i+1:following]), trigger="stall" if stalled else "promotion_rate",
                                native_success=row["success_rates"]["native_success"])
                action, extra = "promote", {"next_course": self.courses[following]}
            elif self.options.get("reset") and self.state["reset_level"] < len(self.options["reset"]["levels"])-1:
                self.state.update(reset_level=self.state["reset_level"]+1, reset_started_update=update)
                action, extra = "increase_distance", {"next_reset": self.summary()["reset"]}
            else:
                self.state["mastered"] = True
                action, extra = "mastered", {}
            self._reset_window(update, action)
            from .course_origin import advanced
            advanced(self)
            if self._trial_review_due(update, final=final):
                self._request(update, row, kind="trial_review", final=final)
            return self._decision(update, action, evaluation=row, promotion_ready=True, **extra)
        if final_course == "improved":
            # A new best is progress in the final course; it restarts the stall clocks.
            self.state["no_promotion_count"] = 0
            if "attempt_no_advancement_count" in self.state:
                self.state.update(attempt_no_advancement_count=0, attempt_evaluation_ids=[])
        else:
            self.state["no_promotion_count"] += 1
        from .course_origin import consume, progressing
        if final_course != "improved":
            consume(self, row)
        regression = self.state.get("promotion_regression")
        from .course_origin import ablated
        if ablated(self.cfg):
            pass  # no_recovery: a stall or regression is logged by consume and never diagnosed
        elif regression and regression["update"] == update and not self.diagnosis_due():
            # A collapsed earlier skill needs diagnosis now, not after five stalls.
            self._event("post_promotion_regression", update, regression=copy.deepcopy(regression))
            self._request(update, row, kind="diagnosis", final=final, trigger=regression)
        # An evaluation at the promotion bar waits for its confirming evaluation.
        elif (self.state["no_promotion_count"] >= 5 and not row["passed"] and not self.diagnosis_due()
              and not progressing(self)):
            self._request(update, row, kind="diagnosis", final=final)
        elif self._evidence_review_due(update, final=final) and not self.diagnosis_due():
            self._request(update, row, kind="evidence_review", final=final)
        elif self._trial_review_due(update, final=final) and not self.diagnosis_due():
            self._request(update, row, kind="trial_review", final=final)
        self._event("evaluation_consumed", update, evaluation_id=row["evaluation_id"], passed=row["passed"])
        return self._decision(update, "diagnose" if self.diagnosis_due() else "continue",
            evaluation=row, promotion_ready=False, final_budget=final)

    def _stalled_with_task_success(self, row):
        """The current course attempt stalls at this evaluation while native task success holds a floor."""
        from .curriculum_spec import stall_task_success_policy
        from .course_origin import attempt_rows, stalls
        rule = stall_task_success_policy(self.cfg)
        if not rule or self.cfg.get("_agent_branch") or not stalls(self, row):
            return False
        window = (attempt_rows(self) + [row])[-rule["evaluations"]:]
        return (len(window) == rule["evaluations"]
                and all(r["success_rates"]["native_success"] >= rule["min_native_success"] for r in window))

    def _request(self, update, row, *, kind, final, trigger=None, charged=True):
        from . import reward_budget
        counted = charged and kind not in reward_budget.UNCOUNTED_KINDS and not self.cfg.get("_agent_branch")
        if counted:
            scope = reward_budget.exhausted(self.cfg, self.state, self.state["course_index"])
            if scope:
                reward_budget.end(self, update, scope)
                return
        request = {"context_id": self.context_id(), "window_id": self.state["diagnosis_window_id"],
            "trigger_update": update, "trigger_evaluation_id": row["evaluation_id"],
            "evidence_cutoff_update": update, "attempts": 0, "kind": kind,
            "review_only": kind == "trial_review", "final_budget": final}
        if trigger:
            request["trigger"] = copy.deepcopy(trigger)
        request["request_id"] = digest(request)
        self.state.update(diagnosis_request=request, diagnosis_request_id=request["request_id"],
            diagnosis_status="triggered")
        if counted:
            reward_budget.charge(self.state, request, self.state["course_index"])

    def _trial_review_due(self, update, *, final=False):
        trial = self.state.get("trial")
        return bool(trial and trial.get("status") not in {"reviewed", "stopped"}
            and (update >= trial["review_after_update"] or trial.get("context_changed") or final))

    def _evidence_review_due(self, update, *, final=False):
        action = self.state.get('evidence_action')
        return bool(action and action.get('status') == 'pending'
            and (update >= action['review_after_update'] or final))

    def _reset_window(self, update, reason):
        if self.diagnosis_due():
            self.state["diagnosis_status"] = "stale"
            self._event("diagnosis_stale", update, request_id=self.state["diagnosis_request_id"])
        elif self.state.get("diagnosis_request"):
            self.state["diagnosis_status"] = "stale"
        self.state.update(pass_streak=0, no_promotion_count=0, recent=[],
            diagnosis_window_id=self.state["diagnosis_window_id"]+1)
        if self.state.get("trial") and self.state["trial"].get("status") == "pending":
            self.state["trial"]["context_changed"] = True
        action = self.state.get('evidence_action')
        if action and action.get('status') == 'pending':
            action.update(status='stale', ended_update=update, reason=reason)
            self.state['evidence_action_history'].append(copy.deepcopy(action))
            self.state['evidence_action'] = None
        self._event(reason, update)

    def _observe_trial(self, update):
        trial = self.state.get("trial")
        if not trial or trial.get("status") in {"reviewed", "stopped"}:
            return
        after = [row for row in self.state["evaluation_ledger"]
            if row["update"] > trial["update"] and row["descriptor_hash"] == trial["candidate_hash"]
            and row["context_id"] == trial["context_id"]]
        target = self.targets[self.courses.index(trial["course"])]
        self.state["last_trial_effect"] = {"trial_id": trial["trial_id"], "status": "pending",
            "review_due": update >= trial["review_after_update"], "after_updates": [r["update"] for r in after],
            "before": trial["before"], "target": target,
            "after_target_rate": sum(r["success_rates"][target] for r in after)/len(after) if after else None,
            "attribution": "Observational; independent diagnosis must finalize the original trial criteria."}

    def diagnosis_context(self, update, *, final=False):
        request = self.state.get("diagnosis_request")
        if not request or request["context_id"] != self.context_id():
            raise ValueError("No diagnosis request in the current context")
        trial = self.state.get("trial")
        pending = trial if trial and trial.get("status") not in {"reviewed", "stopped"} else None
        due = not pending or self._trial_review_due(update, final=final)
        evidence = self.state.get('evidence_action')
        pending_evidence = evidence if evidence and evidence.get('status') == 'pending' else None
        evidence_due = not pending_evidence or self._evidence_review_due(update, final=final)
        evidence_receipt = next(({key: row[key] for key in
            ('update', 'report_hash', 'context_id', 'descriptor_hash')} for row in self.state['evaluation_ledger']
            if pending_evidence and row['update'] == pending_evidence['review_after_update']
            and row['context_id'] == pending_evidence['context_id']), None)
        # Retry bookkeeping is local state, not model input: retries must retain
        # the exact context identity and reuse the same immutable request.
        stable_request = {key: copy.deepcopy(value) for key, value in request.items()
            if key not in {"attempts", "completed_update"}}
        comparison = self.cfg.get('agent_runtime', {}).get('multilevel') or {}
        comparison_budget = (not comparison.get('enabled') or
            self.cfg['updates']-update >= comparison['max_trial_updates'])
        return {**stable_request, "allow_activation": comparison_budget and not final and due and evidence_due and not request.get("review_only")
                    and not self.state["mastered"],
            "pending_trial": copy.deepcopy(pending), "final_budget": final,
            "pending_evidence_action": copy.deepcopy(pending_evidence),
            "pending_evidence_evaluation": evidence_receipt,
            "reason": "training_budget_reached" if final else "pending_trial_not_due" if not due else
                "pending_evidence_not_due" if not evidence_due else
                "curriculum_stall" if not request.get("trigger") else
                "post_promotion_regression"}

    def begin_diagnosis(self, update, *, final=False):
        if not self.diagnosis_due():
            raise ValueError("No outstanding diagnosis to start")
        deferred = self.state.get('deferred_feedback')
        if deferred and deferred['request_id'] == self.state['diagnosis_request_id'] and update > deferred['update']:
            if deferred['next_retry_update'] is None or update < deferred['next_retry_update']:
                raise ValueError('Deferred diagnosis is not due for retry')
            previous = self.state['diagnosis_request_id']
            kind, trigger = self.state['diagnosis_request']['kind'], self.state['diagnosis_request'].get('trigger')
            row = next(r for r in reversed(self.state['evaluation_ledger']) if r['update'] == update)
            self._request(update, row, kind=kind, final=final, trigger=trigger, charged=False)
            self.state['diagnosis_request']['retry_of_request_id'] = previous
            new = self.state['diagnosis_request']
            new['request_id'] = digest({k:v for k,v in new.items() if k != 'request_id'})
            self.state['diagnosis_request_id'] = new['request_id']
            self._event('deferred_feedback_retry', update, previous_request_id=previous,
                        request_id=new['request_id'])
        self.state["diagnosis_request"]["attempts"] += 1
        self.state["diagnosis_status"] = "running"
        self._event("diagnosis_running", update, request_id=self.state["diagnosis_request_id"])
        return self.diagnosis_context(update, final=final)

    def fail_diagnosis(self, request_id, update, error):
        if request_id != self.state["diagnosis_request_id"] or not self.diagnosis_due():
            raise ValueError("Cannot fail a stale diagnosis request")
        self.state["diagnosis_status"] = "failed"
        self._event("diagnosis_failed", update, request_id=request_id, error=str(error))

    def complete_diagnosis(self, report, update):
        previous = self.state_dict()
        try:
            return self._complete_diagnosis(report, update)
        except Exception:
            self.state = previous
            raise

    def _complete_diagnosis(self, report, update):
        request = self.state.get("diagnosis_request")
        if (not request or report.get("diagnosis_request_id") != request["request_id"]
                or request["context_id"] != self.context_id()):
            raise ValueError("Diagnosis completion belongs to a stale request")
        if self.state["diagnosis_status"] == "completed":
            return False
        cutoff = report.get("evidence_cutoff_update")
        if (report.get("diagnosis_completed") is not True or type(cutoff) is not int
                or not request["trigger_update"] <= cutoff <= self.state["last_review_update"]):
            raise ValueError("Diagnosis did not return a valid completed decision and evidence cutoff")
        if report.get("prior_trial_review_completed"):
            trial = self.state.get("trial")
            if (not trial or trial["trial_id"] != report.get("prior_trial_id")
                    or not self._trial_review_due(update, final=request.get("final_budget", False))):
                raise ValueError("Old trial review is missing, mismatched, or premature")
            trial.update(status="reviewed", reviewed_update=update,
                review_ref=report.get("trial_review_ref"), diagnosis_request_id=request["request_id"])
            self.state["last_trial_effect"] = {**(self.state.get("last_trial_effect") or {}),
                "trial_id": trial["trial_id"], "status": "reviewed",
                "reviewed_update": update, "review": copy.deepcopy(report.get("prior_trial_review"))}
        elif request.get("review_only"):
            raise ValueError("A due trial-only review must finalize the old trial")
        action = self.state.get('evidence_action')
        if action and action.get('status') == 'pending' and self._evidence_review_due(update):
            review = report.get('prior_evidence_review') or {}
            consumed = next(({key: row[key] for key in
                ('update', 'report_hash', 'context_id', 'descriptor_hash')}
                for row in self.state['evaluation_ledger']
                if row['update'] == action['review_after_update'] and row['context_id'] == action['context_id']), None)
            if (review.get('action_id') != action['action_id'] or not review.get('review_completed')
                    or review.get('evaluation_update') != action['review_after_update']
                    or review.get('spec') != action or consumed is None
                    or review.get('evaluation_receipt') != consumed
                    or review.get('evaluation_sha256') != consumed['report_hash']):
                raise ValueError('Due evidence action must review its original fixed deadline measurement')
            action.update(status='reviewed', reviewed_update=update,
                review_evaluation_sha256=review.get('evaluation_sha256'))
            self.state['evidence_action_history'].append(copy.deepcopy(action))
            self.state['evidence_action'] = None
        proposed = report.get('pending_evidence_action')
        if proposed:
            existing = self.state.get('evidence_action')
            if existing or any(item.get('context_id') == self.context_id()
                               for item in self.state['evidence_action_history']):
                raise ValueError('Evidence collection cannot replace or extend an existing context window')
            if (proposed.get('context_id') != self.context_id() or proposed.get('request_id') != request['request_id']
                    or proposed.get('created_update') != update or proposed.get('status') != 'pending'
                    or proposed.get('reward_hash') != self.state['last_reward_hash']
                    or type(proposed.get('max_training_updates')) is not int
                    or proposed['max_training_updates'] <= 0
                    or proposed['max_training_updates'] > self.cfg['feedback']['trial_updates']
                    or proposed.get('review_after_update') != update + proposed['max_training_updates']
                    or proposed['review_after_update'] % self.cfg['eval_every']):
                raise ValueError('Evidence collection has a stale identity or inconsistent finite deadline')
            trial = self.state.get('trial')
            if (trial and trial.get('status') == 'pending'
                    and proposed['review_after_update'] > trial['review_after_update']):
                raise ValueError('Evidence collection cannot extend a pending reward trial')
            self.state['evidence_action'] = copy.deepcopy(proposed)
        if not request.get("review_only"):
            self.state["no_promotion_count"] = sum(1 for row in self.state["evaluation_ledger"]
                if row["context_id"] == self.context_id() and row["update"] > cutoff)
            self.state["diagnosis_window_id"] += 1
        self.state["diagnosis_status"] = "completed"
        request["completed_update"] = update
        request["evidence_cutoff_update"] = cutoff
        self._event("diagnosis_completed", update, request_id=request["request_id"], evidence_cutoff_update=cutoff)
        return True

    def reward_activated(self, reward_hash, update):
        if self.state["last_reward_hash"] != reward_hash:
            self.state.update(pass_streak=0, recent=[], last_reward_hash=reward_hash)
            self._event("reward_activated", update, reward_hash=reward_hash)

    def review(self, report, update, *, boundary=False, final=False):
        if self.stall_scheduling:
            return self._review_stall(report, update, final=final)
        reference = report["curriculum"]
        if reference["reference_descriptor_hash"] != self.options["reference_descriptor_hash"]:
            raise ValueError("Evaluation reference changed")
        if reference["course_index"] != self.state["course_index"]:
            raise ValueError("Evaluation belongs to a different curriculum course")
        if self.options.get("reset") and reference.get("reset") != self.summary()["reset"]:
            raise ValueError("Evaluation reset difficulty differs from current curriculum")
        if update <= self.state["last_review_update"]:
            raise ValueError("Curriculum evaluation was already consumed")
        task = reference["tasks"][0]
        if task["episode_count"] < self.options["min_evaluation_episodes"]:
            raise ValueError("Insufficient independent evaluation episodes")
        row = {"update": update, "descriptor_hash": report["descriptor_hash"],
               "success_rates": task["success_rates"], "event_counts": task["event_counts"],
               "gripper_switch_fraction": task["gripper_switch_fraction"],
               "arm_action_saturation_fraction": task["arm_action_saturation_fraction"]}
        if self.options.get("reset"):
            row["reset"] = self.summary()["reset"]
            row["original_success_rates"] = reference["original_tasks"][0]["success_rates"]
        self.state["last_review_update"] = update
        recent = self.state["recent"]
        recent.append(row)
        keep = self.options["consecutive_evaluations"]
        del recent[:-keep]
        i = self.state["course_index"]
        decision = {"update": update, **self.summary(), "action": "continue", "evaluation": row}
        trial = self.state["trial"]
        if trial and update > trial["update"]:
            after = [r for r in recent if r["update"] > trial["update"] and r["descriptor_hash"] == trial["candidate_hash"]]
            rates = {name: sum(r["success_rates"][name] for r in after)/len(after) for name in self.targets} if after else {}
            delta = rates.get(self.targets[i], trial["before"]["success_rates"][self.targets[i]]) - trial["before"]["success_rates"][self.targets[i]]
            enough = len(after) >= keep
            regressions = [name for name in self.targets[:i] if rates.get(name, 1.) - trial["before"]["success_rates"][name]
                           <= -self.options["min_effect_delta"]]
            effect = {"trial_id": trial["trial_id"], "course": self.courses[i], "target": self.targets[i],
                "before": trial["before"], "after_updates": [r["update"] for r in after], "after_rates": rates,
                "target_rate_delta": delta, "previous_skill_regressions": regressions,
                "status": "pending" if not enough else "regressed" if regressions else
                    "improved" if delta >= self.options["min_effect_delta"] else
                    "regressed" if delta <= -self.options["min_effect_delta"] else "no_measured_improvement",
                "attribution": "Observed fixed-reference outcomes after continued training; no causal control."}
            self.state["last_trial_effect"] = effect
            decision["trial_effect"] = effect
        progress = self.promotion_progress()
        ready = progress["consecutive_passes"] >= keep
        decision["promotion_ready"] = ready
        decision["promotion_progress"] = progress
        if (boundary or self.options.get("promotion_trigger") == "evaluation") and not final:
            if ready and i < len(self.courses)-1 and update - self.state["course_started_update"] >= self.options["min_course_updates"]:
                self.state.update(course_index=i+1, course_started_update=update, learner_entry_update=update,
                                  recent=[], trial=None)
                decision.update(action="promote", next_course=self.courses[i+1],
                    reason="Consecutive fixed-reference evaluations met the promotion threshold.")
            elif (ready and i == len(self.courses)-1 and self.options.get("reset")
                  and self.state["reset_level"] < len(self.options["reset"]["levels"])-1
                  and update - max(self.state["course_started_update"], self.state["reset_started_update"])
                      >= self.options["min_course_updates"]):
                self.state.update(reset_level=self.state["reset_level"]+1, reset_started_update=update,
                                  recent=[], trial=None)
                decision.update(action="increase_distance", next_reset=self.summary()["reset"],
                    reason="Consecutive full-task evaluations met the threshold at the current reset difficulty.")
            else:
                final_level = not self.options.get("reset") or self.state["reset_level"] == len(self.options["reset"]["levels"])-1
                decision["action"] = ("mastered" if ready and i == len(self.courses)-1 and final_level
                                      else "feedback" if boundary else "continue")
        decision["state"] = self.state_dict()
        return decision

    def promotion_progress(self):
        if self.stall_scheduling:
            return {"course": self.courses[self.state["course_index"]],
                "target": self.targets[self.state["course_index"]], "threshold": self.options["promotion_rate"],
                "consecutive_passes": self.state["pass_streak"], "required": self.options["consecutive_evaluations"],
                "passing_updates": [r["update"] for r in self.state["recent"] if r.get("passed")],
                "trigger": "evaluation", "min_course_updates": 0, "require_retention": False,
                "no_promotion_count": self.state["no_promotion_count"],
                "diagnosis_status": self.state["diagnosis_status"],
                **({k: copy.deepcopy(self.state.get(k)) for k in (
                    'attempt_id', 'attempt_no_advancement_count', 'recovery_required',
                    'course_recovery_count', 'course_origin')}
                    if 'attempt_no_advancement_count' in self.state else {}),
                **{k: copy.deepcopy(self.state[k]) for k in ('recovery_reason', 'promotion_regression')
                   if k in self.state}}
        i = self.state["course_index"]
        passes = []
        for row in reversed(self.state["recent"]):
            rates = row["success_rates"]
            if rates[self.targets[i]] < self.options["promotion_rate"]:
                break
            if self.options.get("require_retention_for_promotion", True) and any(
                    rates[name] < self.options["retention_rate"] for name in self.targets[:i]):
                break
            passes.append(row["update"])
        return {"course": self.courses[i], "target": self.targets[i],
            "threshold": self.options["promotion_rate"], "consecutive_passes": len(passes),
            "required": self.options["consecutive_evaluations"], "passing_updates": sorted(passes),
            "trigger": self.options.get("promotion_trigger", "feedback"),
            "min_course_updates": self.options["min_course_updates"],
            "require_retention": self.options.get("require_retention_for_promotion", True)}

    def _final_course(self, row, update):
        """Track the final course's best; return improved, level_plateau, early_stop or None."""
        from .curriculum_spec import final_course_policy
        policy = final_course_policy(self.cfg)
        if not policy:
            return None
        metric = row["original_native_success"]
        if metric is None:
            metric = row["success_rates"]["native_success"]
        level_metric = row["success_rates"]["native_success"]
        track = self.state.setdefault("final_course", {"best": None, "best_update": None, "progress_anchor": None,
            "evaluations_since_progress": 0, "decline_streak": 0, "level": None, "level_anchor": None,
            "level_evaluations_since_progress": 0, "history": []})
        track["history"].append({"update": update, "metric": metric, "current_distance": level_metric})
        if track["best"] is None or metric > track["best"]:
            track.update(best=metric, best_update=update)
        improved = track["progress_anchor"] is None or metric >= track["progress_anchor"] + policy["min_improvement"]
        if improved:
            track.update(progress_anchor=metric, evaluations_since_progress=0)
        else:
            track["evaluations_since_progress"] += 1
        track["decline_streak"] = track["decline_streak"] + 1 if metric <= track["best"] - policy["decline_delta"] else 0
        level = self.state.get("reset_level")
        if track["level"] != level:
            track.update(level=level, level_anchor=None, level_evaluations_since_progress=0)
        if track["level_anchor"] is None or level_metric >= track["level_anchor"] + policy["min_improvement"]:
            track.update(level_anchor=level_metric, level_evaluations_since_progress=0)
        else:
            track["level_evaluations_since_progress"] += 1
        good = track["best"] >= policy["good_floor"]
        if good and not self.cfg.get("_agent_branch") and (
                track["decline_streak"] >= policy["decline_evaluations"]
                or track["evaluations_since_progress"] >= policy["patience_evaluations"]):
            reason = ("decline" if track["decline_streak"] >= policy["decline_evaluations"] else "patience")
            self.state["early_stop"] = {"policy_id": policy["policy_id"], "update": update, "reason": reason,
                "best": track["best"], "best_update": track["best_update"],
                "best_checkpoint": f"checkpoints/update_{track['best_update']:06d}.pt",
                "metric": "validation native success, original-start cohort"}
            self._event("early_stop", update, early_stop=copy.deepcopy(self.state["early_stop"]))
            return "early_stop"
        reset = self.options.get("reset")
        # A comparison branch keeps its frozen reset context; the selected main run raises the level.
        if (reset and level is not None and level < len(reset["levels"]) - 1 and not self.cfg.get("_agent_branch")
                and track["level_evaluations_since_progress"] >= policy["reset_plateau_evaluations"]):
            return "level_plateau"
        return "improved" if improved else None

    def critic_warmup_due(self, update):
        """True while a learner that entered a promoted course trains only its critic."""
        from .curriculum_spec import critic_warmup_updates
        warmup = critic_warmup_updates(self.cfg)
        if not warmup or not self.state["course_index"]:
            return False
        # Restored and branch learners record their own entry on the global clock.
        entry = self.state.get("learner_entry_update", self.state["course_started_update"])
        return 0 < update - entry <= warmup

    def feedback_evidence_readiness(self, update):
        """Fast promotion must not mix earlier-course trajectories into a local trial."""
        from .temporal_evidence import expected_updates
        expected = expected_updates(self.cfg, update)
        phase_start = max(self.state["course_started_update"], self.state.get("reset_started_update", 0))
        current = [u for u in expected if u > phase_start]
        return {"ready": len(current) == len(expected), "phase_started_update": phase_start,
                "expected_updates": expected, "current_phase_updates": current,
                "reason": "Feedback requires a complete evidence window from the current course and reset difficulty."}

    def start_trial(self, update, report, evaluation):
        if self.stall_scheduling:
            old = self.state.get("trial")
            if old and old.get("status") not in {"reviewed", "stopped"}:
                raise ValueError("Cannot stack a reward trial before the old trial is reviewed")
            self.reward_activated(report["descriptor_hash"], update)
        task = evaluation["curriculum"]["tasks"][0]
        self.state["trial"] = {"trial_id": report.get("trial_id", f"update_{update:06d}"),
            "update": update, "course": self.courses[self.state["course_index"]],
            "parent_hash": report["parent_descriptor_hash"], "candidate_hash": report["descriptor_hash"],
            "before": {"success_rates": task["success_rates"], "event_counts": task["event_counts"],
                "gripper_switch_fraction": task["gripper_switch_fraction"],
                "arm_action_saturation_fraction": task["arm_action_saturation_fraction"]}}
        if self.stall_scheduling:
            self.state["trial"].update(status="pending", context_id=self.context_id(),
                review_after_update=update + self.cfg["feedback"]["trial_updates"])
        if self.options.get("reset"):
            self.state["trial"]["reset"] = self.summary()["reset"]


def committed_activation_record(cfg, output, saved):
    """Recover a missing receipt only from a committed same-run checkpoint."""
    if cfg["feedback"].get("trigger") != "curriculum_stall" or not saved:
        return None
    update = saved["update"]
    state = saved.get("curriculum", {})
    if state.get("last_boundary_completed_update") != update:
        return None
    filename = path(output) / "feedback" / f"update_{update:06d}" / "report.json"
    if not filename.exists():
        return None
    report = read(filename)
    if (report.get("status") != "accepted_for_trial"
            or report.get("descriptor_hash") != saved["descriptor_hash"]):
        return None
    if (digest(saved["descriptors"]) != saved["descriptor_hash"]
            or state.get("trial", {}).get("trial_id") != report.get("trial_id")):
        raise ValueError("Committed activation checkpoint identity is inconsistent")
    return {"update": update, "trial_id": report.get("trial_id"), "status": "applied",
        "active_descriptor_hash": saved["descriptor_hash"],
        "proposed_descriptor_hash": report["descriptor_hash"],
        "checkpoint": str(path(output) / "latest.pt"), "checkpoint_update": update,
        "checkpoint_descriptor_hash": saved["descriptor_hash"],
        "next_review_update": state["trial"]["review_after_update"],
        "policy_reset": False, "optimizer_reset": False, "online_learning_validated": False,
        "reconciled_from_committed_checkpoint": True}


def attach(runtime, saved=None):
    if not enabled(runtime.cfg):
        if saved is not None:
            raise ValueError("Cannot resume curriculum checkpoint with curriculum disabled")
        return
    runtime.curriculum = Coordinator(runtime.cfg, saved)
    runtime.curriculum.configure(runtime)


def feedback_context(cfg, saved, evaluation):
    coordinator = Coordinator(cfg, saved["curriculum"])
    i = coordinator.state["course_index"]
    summary = coordinator.summary()
    if cfg.get("_agent_diagnosis", {}).get("review_only"):
        # A promotion is decided from the old course's checkpoint. Review its
        # old trial using that evaluated context; a review cannot submit edits.
        summary = {key: value for key, value in evaluation["curriculum"].items()
                   if key not in {"tasks", "original_tasks", "evaluation_mode"}}
        i = evaluation["curriculum"]["course_index"]
    return data_feedback_context(cfg, coordinator, summary, i, evaluation)


def data_feedback_context(cfg, coordinator, summary, i, evaluation):
    """Same context shape as pick/place, filled from the declared course.

    A prefix course may edit only stages whose diagnostics its potential reads;
    full_task may edit every stage. Locality checks keep other courses' signals.
    """
    from .curriculum_spec import DATA_ADAPTER, prior_target_weight, rehearsal_fraction, critic_warmup_updates
    courses = cfg["curriculum"]["courses"]
    course = courses[i]
    full_task = course["id"] == "full_task"
    reference = read(cfg["curriculum"]["reference_descriptors"])[cfg["tasks"][0]]
    stages = [s["id"] for s in reference["stages"]]
    diagnostic = [s for s in course.get("potential", []) if s["source"] == "diagnostic"]
    allowed = stages if full_task else [s for s in stages if any(d["stage"] == s for d in diagnostic)]
    return {**summary, "course_index": i, "schedule_position": i, "course_adapter": DATA_ADAPTER,
            "full_task": full_task, "prior_targets": list(coordinator.courses[:i]),
            "course_potentials": {c["id"]: c.get("potential", []) for c in courses},
            "allowed_stage_ids": allowed,
            "training_objective": {
                "credit_diagnostics": [d["name"] for d in diagnostic],
                "credit_stages": [d["stage"] for d in diagnostic],
                "weights": None if full_task else [d["weight"] for d in diagnostic],
                "fixed_target_terms": [{"course": s["course"], "weight": s["weight"]}
                                       for s in course.get("potential", []) if s["source"] == "target"],
                "prior_target_term": (None if full_task or not i or not prior_target_weight(cfg) else
                    {"course": courses[i-1]["id"], "weight": prior_target_weight(cfg),
                     "rule": "Phi = (1 - weight) * declared potential + weight * previous course target score; fixed"}),
                "rehearsal": (None if not i or not rehearsal_fraction(cfg) else
                    {"course": courses[i-1]["id"], "fraction_of_training_resets": rehearsal_fraction(cfg),
                     "rule": "these worlds train the previous course's potential, subgoal and horizon; training statistics count them separately; evaluation is unaffected"}),
                "critic_warmup_updates_after_promotion": critic_warmup_updates(cfg) or None,
                "full_task_aggregation": "sum of dependency-gated stage scores" if full_task else None,
                "prefix_reward": "gamma * Phi_next - Phi_previous + 1_on_subgoal_terminal; terminal Phi=0; timeouts bootstrap",
                "note": "Phi is the declared weighted sum of learned diagnostics and frozen course-target scores. Only the learned diagnostics, or their course_<id>_ aliases, are editable."},
            "target_success_rate": cfg["curriculum"]["promotion_rate"],
            "fixed_reference_measurements": evaluation["curriculum"]["tasks"][0],
            "last_trial_effect": coordinator.state["last_trial_effect"],
            "scope": ("Training prefix rewards and subgoal stops; near-to-far resets. Main evidence uses held-out starts at the current reset difficulty; original-start transfer metrics are separate. Keep reset difficulty fixed within a reward trial."
                      if cfg["curriculum"].get("reset") else "Training prefix rewards and subgoal stops; ordinary initial scenes; full-task evaluation."),
            "original_start_measurements": evaluation["curriculum"].get("original_tasks"),
            "instruction": "Current-course shaping only. Course targets, hard events and native success are fixed measurements."}


def validate_revision(parent, candidate, context):
    """Reject unrelated stage edits before activation; keep physical truth separate."""
    if set(parent) != set(candidate):
        raise ValueError("Curriculum feedback changed task identities")
    from .curriculum_spec import DATA_ADAPTER
    if context.get("course_adapter") == DATA_ADAPTER:
        required = {(s["stage"], s["name"]) for sources in context["course_potentials"].values()
                    for s in sources if s["source"] == "diagnostic"}
        for task, original in parent.items():
            proposal = candidate[task]
            programs = {s["id"]: s["constraint"].get("program") or {} for s in proposal["stages"]}
            if any(name not in programs.get(stage, {}).get("diagnostics", {}) for stage, name in required):
                raise ValueError("Curriculum feedback removed a course potential diagnostic")
            if not context["full_task"] and original["final_constraints"] != proposal["final_constraints"]:
                raise ValueError("Curriculum feedback edited future final constraints")
            for before, after in zip(original["stages"], proposal["stages"]):
                if before["id"] not in context["allowed_stage_ids"] and before != after:
                    raise ValueError("Curriculum feedback edited a stage outside the course potential: " + before["id"])
        return
    for task, original in parent.items():
        proposal = candidate[task]
        validate_descriptor(proposal)
        if "stage_02" not in context["allowed_stage_ids"] and original["final_constraints"] != proposal["final_constraints"]:
            raise ValueError("Curriculum feedback edited future final constraints")
        for before, after in zip(original["stages"], proposal["stages"]):
            if before["id"] not in context["allowed_stage_ids"] and before != after:
                raise ValueError("Curriculum feedback edited a future stage: " + before["id"])


def boundary_review(runtime, evaluation, update, feedback_due, final_update):
    """Rank-zero journal, replayed by other ranks and by interrupted continuations."""
    from cadre.training.records import write_json
    filename = path(runtime.cfg["output"]) / "curriculum" / f"update_{update:06d}.json"
    if filename.exists():
        decision = read(filename)
        if decision["evaluation_hash"] != digest(evaluation):
            raise ValueError("Archived curriculum evaluation changed")
        runtime.curriculum = Coordinator(runtime.cfg, decision["state"])
        return decision
    decision = runtime.curriculum.review(evaluation, update, boundary=feedback_due, final=final_update)
    decision["evaluation_hash"] = digest(evaluation)
    write_json(filename, decision)
    return decision


def check_execution(cfg, descriptors, trajectories):
    """Replay one whole latest episode, checking executable prefix credits only.

    This does not select candidates by reward or claim an online improvement.
    Use the existing reward replay conversion so all contact/state fields agree.
    """
    import math
    from cadre.feedback.program import tensor_state
    from cadre.rewards.program import ProgramConstraintScoreSession
    from .config import reward_config
    filename, rows = max(trajectories.items(), key=lambda item: item[1][0]["update"])
    session = ProgramConstraintScoreSession(descriptors[rows[0]["task_id"]], reward_config(cfg),
                                             device="cpu", diagnostics_mode="preserve_v1")
    session.reset(tensor_state(rows[0]["state"], device="cpu"))
    for row in rows[1:]:
        result = session.step(tensor_state(row["state"], device="cpu"))
        diagnostics = result["constraints"]["stage_01"]["program_diagnostics"]["diagnostics"]
        for name in ("approach_credit", "closing_credit", "stability_credit", "lifting_credit"):
            value = float(diagnostics[name])
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError("Invalid curriculum credit: " + name)
    return {"trajectory": filename, "steps": len(rows)-1, "finite_bounded_prefix_credits": True,
            "online_learning_validated": False}
