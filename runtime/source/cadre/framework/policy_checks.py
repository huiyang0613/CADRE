"""Checks and measurements for the isolated, matched state-only control."""
from __future__ import annotations

import copy

import torch
from torch import nn

from .config import digest, reward_config


MATCHED_CONFIG_FIELDS = (
    "schema_version", "tasks", "seed", "controller", "dataset_root",
    "task_config_root", "descriptor_root", "supplemental_task_configs",
    "envs_per_task", "expected_world_size", "horizon", "rollout_steps",
    "updates", "eval_every", "eval_episodes", "checkpoint_every",
    "training_backend", "ppo", "rsl_rl", "popart", "success", "render",
    "training_episode_mode", "stopping", "physics", "runtime_optimizations",
    "constraint_program", "temporal_evidence", "language",
)


def _conditioning(cfg):
    value = cfg.get("policy", {}).get("conditioning", "state_language")
    if value not in ("state_only", "state_language"):
        raise ValueError("Unknown policy conditioning: " + str(value))
    return value


def _check_embedding_table(embeddings, num_tasks, text_dim=None):
    if not isinstance(embeddings, torch.Tensor) or embeddings.ndim != 2:
        raise ValueError("Task embeddings must be a rank-two tensor")
    if embeddings.shape[0] != num_tasks:
        raise ValueError("Task embedding table does not match the task order")
    if text_dim is not None and embeddings.shape[1] != text_dim:
        raise ValueError("State-only policy requires a zero-dimensional embedding table")
    if not embeddings.is_floating_point() or not bool(torch.isfinite(embeddings).all()):
        raise ValueError("Invalid task embedding table")


def _check_first_layers(state, state_dim, text_dim, hidden_sizes):
    for branch in ("actor", "critic"):
        value = state.get(branch + ".0.weight")
        if not isinstance(value, torch.Tensor) or value.shape != (hidden_sizes[0], state_dim + text_dim):
            raise ValueError("Saved " + branch + " first layer does not match policy conditioning")


@torch.no_grad()
def _check_fresh_initialization(agent):
    """Detect trained or sliced parameters without requiring old/new equality."""
    for branch, output_gain in ((agent.actor, .01), (agent.critic, 1.)):
        linears = [module for module in branch if isinstance(module, nn.Linear)]
        if len(linears) != 3:
            raise ValueError("Control must retain the two-hidden-layer MLP")
        for index, layer in enumerate(linears):
            if not bool(torch.isfinite(layer.weight).all()) or bool(layer.bias.count_nonzero()):
                raise ValueError("Control policy must use fresh finite weights and zero initial biases")
            gain = 2. ** .5 if index < 2 else output_gain
            weight = layer.weight.detach().float()
            gram = weight @ weight.T if weight.shape[0] <= weight.shape[1] else weight.T @ weight
            expected = torch.eye(gram.shape[0], device=gram.device, dtype=gram.dtype) * gain ** 2
            if not torch.allclose(gram, expected, rtol=5e-4, atol=5e-5):
                raise ValueError("Control weights must use the original orthogonal initializer; trained or sliced weights are forbidden")
    if bool(agent.log_std.count_nonzero()):
        raise ValueError("Control must start with the original unit Gaussian standard deviation")
    head = agent.popart
    for name, expected in (("mean", 0.), ("second", 1.), ("std", 1.), ("count", 0.), ("updates", 0.)):
        if not bool((getattr(head, name) == expected).all()):
            raise ValueError("Control must start with fresh PopArt statistics")


def validate_initial_control(cfg, baseline, current_descriptors, spec_dict, agent, embeddings):
    """Validate a state-only control against its update-zero baseline: conditioning is the only change."""
    if cfg.get("comparison", {}).get("mode") != "state_only_matched_reward_v1":
        raise ValueError("State-only control requires its explicit comparison mode")
    if _conditioning(cfg) != "state_only":
        raise ValueError("This matched control must use state_only conditioning")
    if baseline.get("schema_version") != "cadre.isaac_checkpoint.v1" or baseline.get("backend") != "isaac_physx":
        raise ValueError("Comparison baseline must be an Isaac checkpoint")
    if baseline.get("update") != 0:
        raise ValueError("Matched control must compare to update-zero initialization, never trained weights")
    reference = baseline["config"]
    if _conditioning(reference) != "state_language":
        raise ValueError("Matched baseline must be the original state-language architecture")
    for field in MATCHED_CONFIG_FIELDS:
        if cfg.get(field) != reference.get(field):
            raise ValueError("Matched-control configuration differs at " + field)
    policy = copy.deepcopy(cfg["policy"])
    policy.pop("conditioning", None)
    old_policy = copy.deepcopy(reference["policy"])
    old_policy.pop("conditioning", None)
    if policy != old_policy or policy.get("hidden_sizes") != [256, 256]:
        raise ValueError("Control must retain the original 256/256 policy")
    feedback = copy.deepcopy(cfg["feedback"])
    schedule = feedback.pop("reward_schedule", None)
    if feedback != reference["feedback"]:
        raise ValueError("Matched-control feedback timing or method differs from its baseline")
    if not isinstance(schedule, dict) or schedule.get("mode") != "baseline_replay_v1":
        raise ValueError("Control must replay the baseline reward schedule")
    if cfg.get("expected_world_size") != 4 or cfg.get("envs_per_task") * 4 != 512:
        raise ValueError("Matched control must retain four ranks and 512 environments per task")
    if cfg.get("seed") != 42:
        raise ValueError("Matched control must retain initialization seed 42")
    if spec_dict != baseline["observation_spec"] or spec_dict.get("dimension") != 209:
        raise ValueError("Matched control must retain the complete 209-dimensional observation schema")
    if current_descriptors != baseline["descriptors"]:
        raise ValueError("Matched control initial descriptors differ from the baseline")
    reward = reward_config(cfg)
    if reward != reward_config(reference):
        raise ValueError("Matched control initial reward configuration differs from the baseline")
    _check_embedding_table(embeddings, len(cfg["tasks"]), 0)
    if agent.observation_dim != 209 or agent.task_embedding_dim != 0 or agent.action_dim != 7:
        raise ValueError("Control architecture must be state 209, text zero, action seven")
    _check_first_layers(agent.state_dict(), 209, 0, [256, 256])
    baseline_embeddings = baseline.get("embeddings")
    _check_embedding_table(baseline_embeddings, len(cfg["tasks"]))
    if baseline_embeddings.shape[1] != 768:
        raise ValueError("Original comparison baseline must use its frozen 768-dimensional language vector")
    _check_first_layers(baseline["agent"], 209, 768, [256, 256])
    _check_fresh_initialization(agent)
    return {
        "comparison_mode": "state_only_matched_reward_v1",
        "baseline_update": 0,
        "identical_descriptors": True,
        "initial_descriptor_hash": digest(current_descriptors),
        "baseline_descriptor_hash": digest(baseline["descriptors"]),
        "identical_reward_configuration": True,
        "reward_configuration_hash": digest(reward),
        "identical_observation_schema": True,
        "policy_initialization_seed": 42,
        "policy_initialization_method": "orthogonal; hidden gain sqrt(2), actor output gain 0.01, critic output gain 1; zero bias and log_std",
        "identical_initial_model_and_embeddings": False,
        "architecture_authorized_difference": True,
        "state_dim": 209,
        "text_dim": 0,
        "first_layer_input_dim": 209,
        "baseline_first_layer_input_dim": 977,
        "old_weights_loaded_or_sliced": False,
        "popart_initial_statistics_verified": True,
        "matched_configuration_fields": list(MATCHED_CONFIG_FIELDS),
        "reward_schedule_mode": schedule["mode"],
    }


def validate_resume_conditioning(cfg, saved):
    """Reject changing conditioning while loading an existing policy/optimizer."""
    requested = _conditioning(cfg)
    previous = _conditioning(saved["config"])
    if requested != previous:
        raise ValueError("Cannot resume across policy conditioning; state-only requires a fresh experiment")
    if cfg.get("popart", {}).get("enabled", True) != saved["config"].get("popart", {}).get("enabled", True):
        raise ValueError("Cannot resume across PopArt modes; raw-value training requires a fresh experiment")
    if saved.get("schema_version") not in ("cadre.isaac_checkpoint.v1", "cadre.checkpoint.v3"):
        raise ValueError("Resume must use an Isaac checkpoint")
    if saved["config"].get("tasks") != cfg.get("tasks"):
        raise ValueError("Resume must preserve task order")
    from cadre.envs.observation import ObservationSpec, validate_observation_config
    requested_observation = validate_observation_config(cfg["policy"].get("observation"), cfg["tasks"])
    saved_observation = validate_observation_config(saved["config"]["policy"].get("observation"), cfg["tasks"])
    if requested_observation != saved_observation:
        raise ValueError("Cannot resume across observation bindings; start a fresh policy experiment")
    spec = saved.get("observation_spec", {})
    expected_spec = ObservationSpec.from_descriptors(
        [saved["descriptors"][task] for task in cfg["tasks"]], cfg["policy"].get("observation"))
    if expected_spec.to_dict() != spec:
        raise ValueError("Saved observation schema differs from the configured entity bindings")
    embeddings = saved.get("embeddings")
    _check_embedding_table(embeddings, len(cfg["tasks"]), 0 if requested == "state_only" else None)
    if requested == "state_language" and embeddings.shape[1] == 0:
        raise ValueError("State-language resume requires a language embedding")
    _check_first_layers(saved["agent"], spec["dimension"], embeddings.shape[1], cfg["policy"]["hidden_sizes"])
    return {"conditioning": requested, "state_dim": spec["dimension"], "text_dim": embeddings.shape[1]}


@torch.no_grad()
def collect_input_diagnostics(agent, observations, embeddings, task_ids, limit=64):
    """Measure complete policy inputs and actual first-layer activations."""
    if type(limit) is not int or limit < 1:
        raise ValueError("Input diagnostic sample limit must be positive")
    if observations.ndim < 2 or observations.shape[-1] != agent.observation_dim:
        raise ValueError("Input diagnostics require complete policy observations")
    rows = observations.reshape(-1, observations.shape[-1])
    ids = task_ids.reshape(-1)
    if ids.numel() != len(rows) or not len(rows):
        raise ValueError("Input diagnostics require one task identity per observation")
    _check_embedding_table(embeddings, embeddings.shape[0], agent.task_embedding_dim)
    if ids.dtype not in (torch.int32, torch.int64) or bool((ids < 0).any()) or bool((ids >= len(embeddings)).any()):
        raise ValueError("Invalid task identities for policy input diagnostics")
    states = rows[:limit]
    text = embeddings[ids[:limit]]
    features = agent._features(states, text)
    if not bool(torch.isfinite(features).all()):
        raise ValueError("Non-finite policy inputs")
    result = {
        "schema_version": "cadre.policy_input_diagnostics.v1",
        "sample_count": len(states),
        "state_dim": states.shape[1],
        "text_dim": text.shape[1],
        "input_dim": features.shape[1],
        "input_rms": float(features.square().mean().sqrt()),
        "state_input_rms": float(states.square().mean().sqrt()),
        "text_input_rms": float(text.square().mean().sqrt()) if text.numel() else 0.,
        "includes_all_state_dimensions": True,
    }
    for name in ("actor", "critic"):
        linear = getattr(agent, name)[0]
        if not isinstance(linear, nn.Linear):
            raise ValueError("Input diagnostic expects the first layer to be linear")
        preactivation = linear(features)
        activation = torch.tanh(preactivation)
        if not bool(torch.isfinite(preactivation).all()):
            raise ValueError("Non-finite first-layer policy activation")
        result[name] = {
            "preactivation_rms": float(preactivation.square().mean().sqrt()),
            "tanh_saturation_fraction": float((activation.abs() >= .99).float().mean()),
            "saturation_threshold": .99,
        }
    return result
