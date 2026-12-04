"""A frozen-version reward session per environment/episode, usable with PPO.

r = lambda * (gamma * Phi_next - Phi_current) + first physical completion bonuses.
True termination uses Phi_next=0; time-limit truncation retains Phi and bootstraps.
RewardSession owns all temporal counters; never share it between vector envs.
"""

from __future__ import annotations

import copy

from .constraints import PRECISE_SEMANTICS, evaluate, observe_phase_contract, validate_phase_contract, ordered_prerequisites


class RewardSession:
    def __init__(self, descriptor, config):
        self.descriptor = copy.deepcopy(descriptor)
        self.config = copy.deepcopy(config)
        if descriptor["status"] != "compiled":
            raise ValueError("Descriptor is not compiled")
        self.stages = self.descriptor["stages"]
        if not self.stages:
            raise ValueError("Descriptor has no stages")
        self.phase_constraints = [s['constraint'] for s in self.stages if s['constraint'].get('semantics_version') == PRECISE_SEMANTICS]
        for c in self.phase_constraints:
            validate_phase_contract(c['phase_contract'], c['operator'])
        self.dependency_gated_stages = [s for s in self.stages if
            s['constraint'].get('semantics_version') == PRECISE_SEMANTICS and
            (s['constraint']['phase_contract'].get('requires_completed_dependencies', False) or ordered_prerequisites(s['constraint']))]
        if any(ordered_prerequisites(s['constraint']) for s in self.stages):
            seen = set()
            for stage in self.stages:
                if stage['id'] in seen or not set(stage['depends_on']) <= seen:
                    raise ValueError('Ordered prerequisites require unique stages in dependency order')
                seen.add(stage['id'])
        self.initial = None
        self.closed = False

    def _measure(self, state):
        result = {s["id"]: evaluate(s["constraint"], state, self.config, self.initial) for s in self.stages}
        final = [evaluate(c, state, self.config, self.initial) for c in self.descriptor["final_constraints"]]
        # Final goals must hold simultaneously, including placements after closing.
        for stage in self.stages:
            c = stage['constraint']
            if c.get('semantics_version') != PRECISE_SEMANTICS or c['operator'] != 'grasp_lift':
                continue
            measurement = result[stage['id']]
            raw = measurement['score']
            placed = any(f['complete'] for f, goal in zip(final, self.descriptor['final_constraints']) if goal['subject'] == c['subject'] and goal['operator'] in ('on_support', 'in_region', 'directional_region'))
            retained = bool(c['phase_contract'].get('preserve_completed_if_terminal_relation_valid', True) and self.initial['bodies'][c['subject']].get('contract_seen_acquisition', False) and placed)
            if ordered_prerequisites(c):
                # A legal set-down may still be settling. Preserve only an
                # actually completed grasp, never retrospectively create one.
                supported = any(result[s['id']]['details'].get('release_gate', False)
                                for s in self.stages if s['constraint']['subject'] == c['subject'] and
                                s['constraint']['operator'] in ('on_support', 'in_region', 'directional_region'))
                retained = bool(c['phase_contract'].get('preserve_completed_if_terminal_relation_valid', True) and
                                stage['id'] in self.completed and supported)
            measurement['details'].update(raw_score=raw, raw_complete=measurement['complete'], completion_retained=retained)
            if ordered_prerequisites(c):
                measurement['details']['retention_reward'] = 1. - raw if retained else 0.
            if retained:
                measurement['score'] = 1.0
                measurement['complete'] = True
        return result, all(c["complete"] for c in final)

    def _observe_contracts(self, state, *, initialize=False):
        for c in self.phase_constraints:
            observe_phase_contract(c, state, self.initial, initialize=initialize)

    def _refresh_contract_completion(self, results):
        for stage in self.stages:
            c = stage['constraint']
            if c.get('semantics_version') == PRECISE_SEMANTICS and c['operator'] == 'grasp_lift':
                detail = results[stage['id']]['details']
                if stage['id'] in self.completed and not (detail['hold_valid'] or detail['completion_retained']):
                    self.completed.remove(stage['id'])
                    self.counters[stage['id']] = 0

    def _gate_dependency_result(self, stage, results):
        """Gate execution credit while preserving the ungated physical evidence."""
        sid = stage['id']
        measurement = results[sid]
        details = measurement['details']
        # Retained grasps already expose stricter instantaneous raw evidence.
        details.setdefault('raw_score', measurement['score'])
        details.setdefault('raw_complete', measurement['complete'])
        details.setdefault('ungated_score', measurement['score'])
        details.setdefault('ungated_complete', measurement['complete'])
        satisfied = all(dep in self.completed for dep in stage['depends_on'])
        details['dependency_satisfied'] = satisfied
        measurement['score'] = details['ungated_score'] if satisfied else 0.0
        measurement['complete'] = bool(details['ungated_complete'] and satisfied)
        if ordered_prerequisites(stage['constraint']):
            # Component diagnostics must sum to the credit actually delivered.
            for key in tuple(details):
                if key.endswith('_reward') and not key.startswith('ungated_'):
                    details.setdefault('ungated_' + key, details[key])
                    details[key] = details['ungated_' + key] if satisfied else 0.
        if not satisfied:
            self.completed.discard(sid)
            self.counters[sid] = 0

    def _apply_dependency_gates(self, results):
        # Stages are topological, so lost execution credit propagates forward.
        for stage in self.dependency_gated_stages:
            self._gate_dependency_result(stage, results)

    def _observe_release(self, state):
        aperture = state['gripper']['aperture_fraction']
        for name, contacts in state['finger_contacts'].items():
            history = self.initial['bodies'][name]
            if contacts['left'] and contacts['right']:
                history['seen_grasp'] = True
                history['held_aperture_min'] = min(history.get('held_aperture_min', aperture), aperture)
                history['release_witness'] = False
            elif not contacts['left'] and not contacts['right'] and history.get('seen_grasp'):
                if aperture >= history['held_aperture_min'] + self.config['release_opening_delta_fraction']:
                    history['release_witness'] = True

    def _potential(self, result):
        scores = []
        for stage in self.stages:
            if stage["id"] in self.completed:
                measurement = result[stage['id']]
                scores.append(0.5 * measurement['score'] + 0.5 * float(measurement['complete']) if stage.get('persistent_final_goal') else 1.0)
            elif all(dep in self.completed for dep in stage["depends_on"]):
                scores.append(result[stage["id"]]["score"])
            else:
                scores.append(0.0)
        return sum(scores) / len(scores)

    def reset(self, state):
        self.initial = {"bodies": {name: {"bottom_z": min(p[2] for p in body["corners"]), "height": max(p[2] for p in body["corners"]) - min(p[2] for p in body["corners"])} for name, body in state["bodies"].items()}}
        if self.phase_constraints:
            self.initial['joints'] = dict(state['joints'])
        self.completed, self.counters = set(), {s["id"]: 0 for s in self.stages}
        self.goal_counter, self.task_paid, self.closed = 0, False, False
        self._observe_release(state)
        self._observe_contracts(state, initialize=True)
        results, final = self._measure(state)
        # Already-satisfied prerequisites get no completion bonus.
        for s in self.stages:
            if s in self.dependency_gated_stages:
                self._gate_dependency_result(s, results)
            if all(d in self.completed for d in s["depends_on"]) and results[s["id"]]["complete"]:
                self.completed.add(s["id"])
        if final:
            self.task_paid = True
        self.potential = self._potential(results)
        return {"initially_satisfied": final, "initial_potential": self.potential}

    def step(self, next_state, *, terminated=False, truncated=False):
        if self.initial is None or self.closed:
            raise RuntimeError("Reset this reward session before stepping")
        self._observe_release(next_state)
        self._observe_contracts(next_state)
        results, final = self._measure(next_state)
        self._refresh_contract_completion(results)
        self._apply_dependency_gates(results)
        newly_completed = []
        eligible = [s for s in self.stages if s["id"] not in self.completed and all(d in self.completed for d in s["depends_on"])]
        for stage in eligible:
            sid = stage["id"]
            self.counters[sid] = self.counters[sid] + 1 if results[sid]["complete"] else 0
            if self.counters[sid] >= self.config["stable_steps"]:
                self.completed.add(sid)
                newly_completed.append(sid)
        # A prerequisite completed now unlocks scores in this same control step.
        # Downstream counters keep their existing next-step eligibility timing.
        self._apply_dependency_gates(results)
        self.goal_counter = self.goal_counter + 1 if final else 0
        goal = self.goal_counter >= self.config["stable_steps"] and all(s['id'] in self.completed for s in self.stages)
        task_bonus = 0.0
        if goal and not self.task_paid:
            task_bonus = self.config["task_bonus"]
            self.task_paid = True
        next_potential = self._potential(results)
        effective_next = self.config["true_terminal_potential"] if terminated else next_potential
        shaping = self.config["potential_weight"] * (self.config["gamma"] * effective_next - self.potential)
        bonus = self.config["stage_bonus_total"] * len(newly_completed) / len(self.stages)
        reward = shaping + bonus + task_bonus
        self.potential = next_potential
        self.closed = bool(terminated or truncated)
        eligible_next = [s['id'] for s in self.stages if s['id'] not in self.completed and all(d in self.completed for d in s['depends_on'])]
        return reward, {"reward_version": self.config["version"], "shaping": shaping, "stage_bonus": bonus, "task_bonus": task_bonus, "potential": next_potential, "newly_completed": newly_completed, "completed_stages": sorted(self.completed), "eligible_stages": eligible_next, "instruction_goal_complete": goal, "instant_goal_satisfied": final, "constraints": results, "terminated": terminated, "truncated": truncated}
