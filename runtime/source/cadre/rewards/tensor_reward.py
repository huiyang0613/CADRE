"""Frozen batched physical reward sessions for GPU PPO.

One session covers a group of environments using the same task descriptor.
Temporal histories, stable counters and payments are independent CUDA tensors.
Reset accepts a mask for asynchronous episode endings. The explicit CPU device
is provided only for deterministic numerical parity tests.
"""

from __future__ import annotations

import copy

import torch

from .constraints import PRECISE_SEMANTICS, validate_phase_contract, ordered_prerequisites
from .tensor_constraints import evaluate, observe_phase_contract


class TensorRewardSession:
    def __init__(self, descriptor, config, *, device="cuda"):
        self.device = torch.device(device)
        if self.device.type == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("TensorRewardSession requires CUDA; CPU is only an explicit test option")
            if self.device.index is None:
                self.device = torch.device("cuda", torch.cuda.current_device())
        elif self.device.type != "cpu":
            raise ValueError("Reward device must be CUDA, or CPU explicitly for parity tests")
        self.descriptor = copy.deepcopy(descriptor)
        self.config = copy.deepcopy(config)
        if self.descriptor["status"] != "compiled":
            raise ValueError("Descriptor is not compiled")
        self.stages = self.descriptor["stages"]
        if not self.stages:
            raise ValueError("Descriptor has no stages")
        if config["stable_steps"] < 1:
            raise ValueError("stable_steps must be positive")
        if config["position_scale_m"] <= 0:
            raise ValueError("position_scale_m must be positive")
        self.stage_ids = tuple(stage["id"] for stage in self.stages)
        if len(set(self.stage_ids)) != len(self.stages):
            raise ValueError("Duplicate stage ids")
        self.dependencies = []
        for stage in self.stages:
            self.dependencies.append(tuple(self.stage_ids.index(dep) for dep in stage["depends_on"]))
        self.persistent = torch.tensor([s.get("persistent_final_goal", False) for s in self.stages], device=self.device, dtype=torch.bool)
        for s in self.stages:
            if s['constraint'].get('semantics_version') == PRECISE_SEMANTICS:
                validate_phase_contract(s['constraint']['phase_contract'], s['constraint']['operator'])
        self.dependency_gated_indices = [i for i, s in enumerate(self.stages) if
            s['constraint'].get('semantics_version') == PRECISE_SEMANTICS and
            (s['constraint']['phase_contract'].get('requires_completed_dependencies', False) or ordered_prerequisites(s['constraint']))]
        if any(ordered_prerequisites(s['constraint']) for s in self.stages):
            if any(any(dep >= i for dep in deps) for i, deps in enumerate(self.dependencies)):
                raise ValueError('Ordered prerequisites require stages in dependency order')
        self.initial = None

    def _prepare_constraints(self, dtype):
        # Static local-frame descriptor constants move to the device once,
        # before rollout. No host-to-device copies are needed in evaluate().
        def prepare(constraint):
            compiled = copy.deepcopy(constraint)
            saved = compiled.get("reference_local_region")
            if saved:
                for field in ("position", "rotation", "half_size"):
                    saved[field] = torch.as_tensor(saved[field], device=self.device, dtype=dtype)
            for region in compiled.get('phase_contract', {}).get('interaction_regions', []):
                for field in ('position', 'rotation', 'half_size'):
                    region[field] = torch.as_tensor(region[field], device=self.device, dtype=dtype)
            return compiled

        self.runtime_stages = [prepare(s["constraint"]) for s in self.stages]
        self.runtime_final = [prepare(c) for c in self.descriptor["final_constraints"]]
        self.phase_constraints = [c for c in self.runtime_stages if c.get('semantics_version') == PRECISE_SEMANTICS]

    def _check_state(self, state):
        aperture = state["gripper"]["aperture_fraction"]
        if not isinstance(aperture, torch.Tensor) or aperture.device != self.device or aperture.ndim != 1:
            raise ValueError("State must contain batched tensors on the reward device")
        if not aperture.is_floating_point():
            raise ValueError("Continuous state must use a floating-point dtype")
        if self.initial is not None and aperture.shape[0] != self.num_envs:
            raise ValueError("Reward batch size changed")
        if self.initial is not None and aperture.dtype != self.dtype:
            raise ValueError("Reward state dtype changed")
        # Check metadata only: this never synchronizes tensor values with CPU.
        for group in ("bodies", "sites", "gripper", "robot", "action", "finger_contacts"):
            if group not in state:
                continue
            entries = state[group].values() if group not in ("gripper", "robot", "action") else (state[group],)
            for entry in entries:
                for value in entry.values():
                    if not isinstance(value, torch.Tensor) or value.device != self.device:
                        raise ValueError(f"{group} contains a field outside the reward device")
        for group in ("contacts", "support_contacts", "joints"):
            for value in state[group].values():
                if not isinstance(value, torch.Tensor) or value.device != self.device:
                    raise ValueError(f"{group} contains a field outside the reward device")
        batch = aperture.shape[0]

        def continuous(value, shape):
            if value.shape != shape or value.dtype != aperture.dtype:
                raise ValueError("Continuous state shape or dtype does not match the batched contract")

        def boolean(value):
            if value.shape != (batch,) or value.dtype != torch.bool:
                raise ValueError("Contact evidence must be boolean tensors with shape [N]")

        continuous(state["gripper"]["position"], (batch, 3))
        for body in state["bodies"].values():
            continuous(body["position"], (batch, 3))
            continuous(body["rotation"], (batch, 3, 3))
            continuous(body["velocity"], (batch, 3))
            corners = body["corners"]
            if corners.ndim != 3 or corners.shape[0] != batch or corners.shape[1] < 1 or corners.shape[2] != 3 or corners.dtype != aperture.dtype:
                raise ValueError("Collision corners must have shape [N,K,3] with K >= 1")
        for site in state["sites"].values():
            continuous(site["position"], (batch, 3))
            continuous(site["rotation"], (batch, 3, 3))
            if site["half_size"].shape not in ((3,), (batch, 3)) or site["half_size"].dtype != aperture.dtype:
                raise ValueError("Site half_size must have shape [3] or [N,3]")
        for value in state["joints"].values():
            continuous(value, (batch,))
        for value in state.get("robot", {}).values():
            if value.ndim != 2 or value.shape[0] != batch or value.dtype != aperture.dtype:
                raise ValueError("Robot joint state must have shape [N,J]")
        for value in state.get("action", {}).values():
            continuous(value, (batch, 7))
        for evidence in state["finger_contacts"].values():
            boolean(evidence["left"])
            boolean(evidence["right"])
        for group in ("contacts", "support_contacts"):
            for value in state[group].values():
                boolean(value)
        return aperture

    def _mask(self, mask, like):
        if mask is None:
            return torch.ones_like(like, dtype=torch.bool)
        if not isinstance(mask, torch.Tensor) or mask.device != self.device or mask.shape != like.shape or mask.dtype != torch.bool:
            raise ValueError("Mask must be a boolean tensor on the reward device with shape [N]")
        return mask

    def _measure(self, state):
        results = {s["id"]: evaluate(c, state, self.config, self.initial) for s, c in zip(self.stages, self.runtime_stages)}
        scores = torch.stack([results[sid]["score"] for sid in self.stage_ids], dim=1)
        complete = torch.stack([results[sid]["complete"] for sid in self.stage_ids], dim=1)
        final_constraints = [evaluate(c, state, self.config, self.initial) for c in self.runtime_final]
        final = torch.stack([c["complete"] for c in final_constraints], dim=1).all(dim=1) if final_constraints else torch.ones(self.num_envs, device=self.device, dtype=torch.bool)
        for i, (s, c) in enumerate(zip(self.stages, self.runtime_stages)):
            if c.get('semantics_version') != PRECISE_SEMANTICS or c['operator'] != 'grasp_lift':
                continue
            raw = scores[:, i].clone()
            placed = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
            for goal, measurement in zip(self.runtime_final, final_constraints):
                if goal['subject'] == c['subject'] and goal['operator'] in ('on_support', 'in_region', 'directional_region'):
                    placed |= measurement['complete']
            retained = self.initial['bodies'][c['subject']]['contract_seen_acquisition'] & placed
            if not c['phase_contract'].get('preserve_completed_if_terminal_relation_valid', True):
                retained = torch.zeros_like(retained)
            if ordered_prerequisites(c):
                supported = torch.zeros_like(retained)
                for other in self.stages:
                    if other['constraint']['subject'] == c['subject'] and other['constraint']['operator'] in ('on_support', 'in_region', 'directional_region'):
                        supported |= results[other['id']]['details'].get('release_gate', torch.zeros_like(retained))
                retained = self.completed[:, i] & supported
                if not c['phase_contract'].get('preserve_completed_if_terminal_relation_valid', True):
                    retained = torch.zeros_like(retained)
            scores[:, i] = torch.where(retained, torch.ones_like(raw), raw)
            raw_complete = complete[:, i].clone()
            complete[:, i] |= retained
            results[s['id']]['score'] = scores[:, i]
            results[s['id']]['complete'] = complete[:, i]
            results[s['id']]['details'].update(raw_score=raw, raw_complete=raw_complete, completion_retained=retained)
            if ordered_prerequisites(c):
                results[s['id']]['details']['retention_reward'] = torch.where(retained, 1. - raw, torch.zeros_like(raw))
        return results, scores, complete, final, final_constraints

    def _observe_contracts(self, state, mask, *, initialize=False):
        for c in self.phase_constraints:
            observe_phase_contract(c, state, self.initial, mask, initialize=initialize)

    def _refresh_contract_completion(self, results):
        for i, (s, c) in enumerate(zip(self.stages, self.runtime_stages)):
            if c.get('semantics_version') == PRECISE_SEMANTICS and c['operator'] == 'grasp_lift':
                detail = results[s['id']]['details']
                invalid = ~(detail['hold_valid'] | detail['completion_retained'])
                self.completed[:, i] &= ~invalid
                self.counters[:, i] = torch.where(invalid, torch.zeros_like(self.counters[:, i]), self.counters[:, i])

    def _gate_dependency_result(self, i, results, scores, complete, mask=None):
        """Apply the optional execution prerequisite without gating final goals."""
        measurement = results[self.stage_ids[i]]
        details = measurement['details']
        details.setdefault('raw_score', measurement['score'].clone())
        details.setdefault('raw_complete', measurement['complete'].clone())
        details.setdefault('ungated_score', measurement['score'].clone())
        details.setdefault('ungated_complete', measurement['complete'].clone())
        dependencies = self.dependencies[i]
        satisfied = self.completed[:, dependencies].all(dim=1) if dependencies else torch.ones(self.num_envs, device=self.device, dtype=torch.bool)
        details['dependency_satisfied'] = satisfied
        scores[:, i] = torch.where(satisfied, details['ungated_score'], torch.zeros_like(scores[:, i]))
        complete[:, i] = details['ungated_complete'] & satisfied
        measurement['score'], measurement['complete'] = scores[:, i], complete[:, i]
        if ordered_prerequisites(self.stages[i]['constraint']):
            for key in tuple(details):
                if key.endswith('_reward') and not key.startswith('ungated_'):
                    details.setdefault('ungated_' + key, details[key].clone())
                    details[key] = torch.where(satisfied, details['ungated_' + key], torch.zeros_like(scores[:, i]))
        invalid = ~satisfied if mask is None else ~satisfied & mask
        self.completed[:, i] &= ~invalid
        self.counters[:, i] = torch.where(invalid, torch.zeros_like(self.counters[:, i]), self.counters[:, i])

    def _apply_dependency_gates(self, results, scores, complete, mask=None):
        for i in self.dependency_gated_indices:
            self._gate_dependency_result(i, results, scores, complete, mask)

    def _eligible(self, completed):
        return torch.stack([
            ~completed[:, i] & (completed[:, deps].all(dim=1) if deps else torch.ones(self.num_envs, device=self.device, dtype=torch.bool))
            for i, deps in enumerate(self.dependencies)
        ], dim=1)

    def _potential(self, scores, complete):
        completed_score = torch.where(self.persistent.unsqueeze(0), 0.5 * scores + 0.5 * complete.to(scores.dtype), torch.ones_like(scores))
        effective = torch.where(self.completed, completed_score, torch.where(self._eligible(self.completed), scores, torch.zeros_like(scores)))
        return effective.mean(dim=1)

    def _observe_release(self, state, mask):
        aperture = state["gripper"]["aperture_fraction"]
        for name, contacts in state["finger_contacts"].items():
            history = self.initial["bodies"][name]
            bilateral = contacts["left"] & contacts["right"] & mask
            free = ~contacts["left"] & ~contacts["right"] & mask
            history["seen_grasp"] |= bilateral
            history["held_aperture_min"] = torch.where(bilateral, torch.minimum(history["held_aperture_min"], aperture), history["held_aperture_min"])
            release = free & history["seen_grasp"] & (aperture >= history["held_aperture_min"] + self.config["release_opening_delta_fraction"])
            history["release_witness"] = torch.where(bilateral, torch.zeros_like(bilateral), history["release_witness"] | release)

    @torch.no_grad()
    def reset(self, state, mask=None):
        aperture = self._check_state(state)
        selected = self._mask(mask, aperture)
        if self.initial is None:
            # The first reset must initialize all histories; masked resets follow.
            torch._assert_async(selected.all(), "The first reset must initialize all environments")
            self.num_envs = aperture.shape[0]
            self.dtype = aperture.dtype
            self._prepare_constraints(aperture.dtype)
            self.initial = {"bodies": {}}
            for name, body in state["bodies"].items():
                zeros = torch.zeros_like(aperture)
                self.initial["bodies"][name] = {
                    "bottom_z": zeros.clone(), "height": zeros.clone(),
                    "seen_grasp": torch.zeros_like(aperture, dtype=torch.bool),
                    "release_witness": torch.zeros_like(aperture, dtype=torch.bool),
                    "held_aperture_min": torch.full_like(aperture, float("inf")),
                }
                if self.phase_constraints:
                    self.initial['bodies'][name].update(
                        contract_previous_relative=torch.zeros((self.num_envs, 3), device=self.device, dtype=self.dtype),
                        contract_relative_error_m=zeros.clone(), contract_grasp_steps=torch.zeros_like(aperture, dtype=torch.long),
                        contract_open_aligned=torch.zeros_like(aperture, dtype=torch.bool), contract_hold_valid=torch.zeros_like(aperture, dtype=torch.bool),
                        contract_lost_hold=torch.zeros_like(aperture, dtype=torch.bool), contract_seen_hold=torch.zeros_like(aperture, dtype=torch.bool),
                        contract_seen_acquisition=torch.zeros_like(aperture, dtype=torch.bool))
                    self.initial['bodies'][name]['contract_open_contact'] = torch.zeros_like(aperture, dtype=torch.bool)
            if self.phase_constraints:
                self.initial['joints'] = {name: torch.zeros_like(value) for name, value in state['joints'].items()}
            self.completed = torch.zeros((self.num_envs, len(self.stages)), device=self.device, dtype=torch.bool)
            self.counters = torch.zeros_like(self.completed, dtype=torch.long)
            self.goal_counter = torch.zeros_like(aperture, dtype=torch.long)
            self.task_paid = torch.zeros_like(aperture, dtype=torch.bool)
            self.closed = torch.zeros_like(aperture, dtype=torch.bool)
            self.potential = torch.zeros_like(aperture)
        for name, body in state["bodies"].items():
            history = self.initial["bodies"][name]
            lower, upper = body["corners"][:, :, 2].amin(dim=1), body["corners"][:, :, 2].amax(dim=1)
            history["bottom_z"] = torch.where(selected, lower, history["bottom_z"])
            history["height"] = torch.where(selected, upper - lower, history["height"])
            for field in ("seen_grasp", "release_witness"):
                history[field] &= ~selected
            history["held_aperture_min"] = torch.where(selected, torch.full_like(aperture, float("inf")), history["held_aperture_min"])
            if self.phase_constraints:
                for field in ('contract_open_aligned', 'contract_hold_valid', 'contract_lost_hold', 'contract_seen_hold', 'contract_seen_acquisition', 'contract_open_contact'):
                    history[field] &= ~selected
                history['contract_grasp_steps'] = torch.where(selected, torch.zeros_like(history['contract_grasp_steps']), history['contract_grasp_steps'])
                history['contract_relative_error_m'] = torch.where(selected, torch.zeros_like(aperture), history['contract_relative_error_m'])
        if self.phase_constraints:
            for name, value in state['joints'].items():
                self.initial['joints'][name] = torch.where(selected, value, self.initial['joints'][name])
        self.completed &= ~selected.unsqueeze(1)
        self.counters = torch.where(selected.unsqueeze(1), torch.zeros_like(self.counters), self.counters)
        self.goal_counter = torch.where(selected, torch.zeros_like(self.goal_counter), self.goal_counter)
        self.task_paid &= ~selected
        self.closed &= ~selected
        self._observe_release(state, selected)
        self._observe_contracts(state, selected, initialize=True)
        results, scores, complete, final, _ = self._measure(state)
        # Match the CPU reset's descriptor-order prerequisite initialization.
        for i, dependencies in enumerate(self.dependencies):
            if i in self.dependency_gated_indices:
                self._gate_dependency_result(i, results, scores, complete, selected)
            eligible = self.completed[:, dependencies].all(dim=1) if dependencies else torch.ones_like(selected)
            self.completed[:, i] |= selected & eligible & complete[:, i]
        self.task_paid |= selected & final
        initial_potential = self._potential(scores, complete)
        self.potential = torch.where(selected, initial_potential, self.potential)
        return {"initially_satisfied": final & selected, "initial_potential": self.potential.clone()}

    @torch.no_grad()
    def step(self, next_state, *, terminated=None, truncated=None):
        if self.initial is None:
            raise RuntimeError("Reset this reward session before stepping")
        aperture = self._check_state(next_state)
        torch._assert_async((~self.closed).all(), "Reset ended environments before stepping")
        terminated = torch.zeros_like(aperture, dtype=torch.bool) if terminated is None else self._mask(terminated, aperture)
        truncated = torch.zeros_like(aperture, dtype=torch.bool) if truncated is None else self._mask(truncated, aperture)
        self._observe_release(next_state, torch.ones_like(aperture, dtype=torch.bool))
        self._observe_contracts(next_state, torch.ones_like(aperture, dtype=torch.bool))
        results, scores, complete, final, final_constraints = self._measure(next_state)
        self._refresh_contract_completion(results)
        self._apply_dependency_gates(results, scores, complete)
        eligible = self._eligible(self.completed)
        self.counters = torch.where(eligible, torch.where(complete, self.counters + 1, torch.zeros_like(self.counters)), self.counters)
        newly_completed = eligible & (self.counters >= self.config["stable_steps"])
        self.completed |= newly_completed
        self._apply_dependency_gates(results, scores, complete)
        self.goal_counter = torch.where(final, self.goal_counter + 1, torch.zeros_like(self.goal_counter))
        goal = (self.goal_counter >= self.config["stable_steps"]) & self.completed.all(dim=1)
        task_bonus = (goal & ~self.task_paid).to(aperture.dtype) * self.config["task_bonus"]
        self.task_paid |= goal
        next_potential = self._potential(scores, complete)
        effective_next = torch.where(terminated, torch.full_like(next_potential, self.config["true_terminal_potential"]), next_potential)
        shaping = self.config["potential_weight"] * (self.config["gamma"] * effective_next - self.potential)
        stage_bonus = self.config["stage_bonus_total"] * newly_completed.to(aperture.dtype).mean(dim=1)
        reward = shaping + stage_bonus + task_bonus
        self.potential = next_potential
        self.closed = terminated | truncated
        return {
            "reward": reward, "reward_version": self.config["version"],
            "shaping": shaping, "stage_bonus": stage_bonus, "task_bonus": task_bonus,
            "potential": next_potential, "goal_confirmed": goal,
            "instruction_goal_complete": goal, "instant_goal_satisfied": final,
            "stage_complete": self.completed.clone(), "stage_scores": scores,
            "raw_stage_scores": torch.stack([results[sid]['details'].get('raw_score', results[sid]['score']) for sid in self.stage_ids], dim=1),
            "constraint_complete": complete, "newly_completed": newly_completed,
            "eligible_stages": self._eligible(self.completed),
            "constraints": results, "final_constraints": final_constraints,
            "terminated": terminated, "truncated": truncated,
        }
