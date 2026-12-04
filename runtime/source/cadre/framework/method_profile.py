"""The CADRE method: the one supported value of every method setting.

configs/method/cadre_v1.json is the configuration form of this module; tests keep the two equal.
Task, placement and budget fields (tasks, horizon, devices, environments, updates, seed, provider,
model) are not checked here. Any other value of a checked setting, and every switch of a feature
outside the method, is rejected when a configuration is loaded, so a run can only execute this method.
"""
from __future__ import annotations

PROFILE = "cadre_v1"

# (dotted path, required value)
REQUIRED = (
    ("training_backend", "rsl_rl"),
    ("training_episode_mode", "native_termination"),
    ("policy.hidden_sizes", [256, 256]),
    ("policy.conditioning", "state_only"),
    ("policy.observation.profile", "task_entity_sites_joints_v1"),
    ("popart.enabled", False),
    ("constraint_program.enabled", True),
    ("constraint_program.version", "cadre.constraint_program.v1"),
    ("rsl_rl.version", "3.0.1"),
    ("rsl_rl.profile", "IsaacLab-v2.3.0-Franka-Lift"),
    ("feedback.enabled", True),
    ("feedback.trigger", "curriculum_stall"),
    ("feedback.protocol", "cadre.feedback.program.v1"),
    ("feedback.diagnosis_mode", "structured_v1"),
    ("feedback.search.validation_mode", "direct_submit_v1"),
    ("feedback.evidence_reading.mode", "five_episode_direct_v1"),
    ("feedback.revision_scope", "fixed_event_definitions_v2"),
    ("feedback.physical_probes.enabled", False),
    ("feedback.stall_evaluations", 5),
    ("temporal_evidence.enabled", True),
    ("success_archive.enabled", True),
    ("curriculum.enabled", True),
    ("curriculum.course_adapter", "data_defined_courses_v1"),
    ("curriculum.prefix_reward_mode", "potential_progress_v1"),
    ("curriculum.promotion_trigger", "evaluation"),
    ("curriculum.promotion_rate", 0.8),
    ("curriculum.consecutive_evaluations", 1),
    ("curriculum.prior_target_weight", 0.0),
    ("curriculum.rehearsal_fraction", 0.25),
    ("curriculum.critic_warmup_updates", 30),
    ("curriculum.full_task_terminal_value", "absorbing_success_v1"),
    ("curriculum.stall_task_success.policy_id", "stall_task_success_v1"),
    ("curriculum.stall_task_success.min_native_success", 0.2),
    ("curriculum.stall_task_success.evaluations", 2),
    ("curriculum.final_course.policy_id", "full_task_early_stop_v1"),
    ("curriculum.reset.mode", None),  # the backend's state bank, checked below
    ("curriculum.reset.original_fraction", 0.3),
    ("agent_runtime.method_id", "curriculum_feedback_v1"),
    ("agent_runtime.admission_profile", "agent_shaping_admission_v1"),
    ("agent_runtime.memory.id", "agent_memory_v1"),
    ("agent_runtime.escalation.policy_id", "structural_reward_escalation_v1"),
    ("agent_runtime.context_policy.id", "agent_bounded_context_v1"),
    ("agent_runtime.multilevel.enabled", True),
    ("agent_runtime.multilevel.policy_id", "multilevel_checkpoint_trials_v2"),
    ("agent_runtime.multilevel.levels", [3, 4]),
    ("agent_runtime.multilevel.selection", "first_promotion_then_fixed_progress_v1"),
    ("agent_runtime.multilevel.execution", "parallel_matched_checkpoint_v1"),
    ("agent_runtime.multilevel.early_stop", "matched_first_promotion_v1"),
    ("agent_runtime.stall_response.policy_id", "reseed_branches_then_reward_v1"),
    ("agent_runtime.stall_response.branches", 2),
    ("agent_runtime.course_entry_recovery.policy_id", "course_entry_retry_v1"),
    ("agent_runtime.course_entry_recovery.promotion_regression.policy_id", "post_promotion_regression_v1"),
    ("agent_runtime.course_entry_recovery.stall_extension.policy_id", "progress_extended_stall_v1"),
    ("agent_runtime.failed_trial_retry.policy_id", "failed_trials_regenerate_v1"),
    ("agent_runtime.reward_budget.policy_id", "reward_generation_budget_v1"),
    # No reward-round or course-restore caps: the update budget is the only end of an unsolved run.
    ("agent_runtime.reward_budget.max_rounds_per_course", None),
    ("agent_runtime.reward_budget.max_rounds_per_run", None),
    ("agent_runtime.failed_trial_retry.max_rounds", None),
    ("agent_runtime.course_entry_recovery.max_retries_per_context", None),
)

# Component ablations for controlled comparisons. The key is absent from a CADRE run; each value
# disables one part of the method and nothing else.
ABLATIONS = ("no_recovery", "no_diagnosis")

# Switches of features that are not part of CADRE.
EXCLUDED = (
    "agent_runtime.curriculum_review",          # target re-specification
    "agent_runtime.course_reward_loop",         # nested course reward search
    "agent_runtime.stage_handoff",
    "agent_runtime.skill_retention",
    "agent_runtime.progress_observation",
    "agent_runtime.task_strategy_revision",
    "agent_runtime.full_task_reward_handoff",
    "agent_runtime.multilevel.parallel.topology",       # single-card / mixed topologies
    "agent_runtime.multilevel.parallel.max_concurrent_workers",
    "feedback.reward_schedule",                   # baseline reward replay
    "curriculum.physical_retention",
    "curriculum.reset.randomization",
    "constraints",
    "mujoco",
)

# Written by the launcher when it freezes a run (tools/launch_training.py :: freeze_stage_rules);
# absent from a source configuration, required once frozen.
FROZEN = (("agent_runtime.stage_skills.id", "stage_owned_rules_v1"),)

STATE_BANKS = {"isaac_physx": "state_bank_near_to_far_v1"}


def _get(cfg, dotted):
    value = cfg
    for key in dotted.split("."):
        if not isinstance(value, dict) or key not in value:
            return KeyError
        value = value[key]
    return value


def check(cfg):
    backend = cfg.get("simulation_backend", "isaac_physx")
    if backend not in STATE_BANKS:
        raise ValueError(f"CADRE runs on Isaac Lab, not {backend}")
    for dotted, required in REQUIRED:
        value = _get(cfg, dotted)
        if dotted == "curriculum.reset.mode":
            required = STATE_BANKS[backend]
        if value != required:
            raise ValueError(f"CADRE method setting {dotted} must be {required!r}, not {value!r}")
    ablation = cfg.get("ablation")
    if ablation is not None and ablation not in ABLATIONS:
        raise ValueError(f"ablation must be one of {ABLATIONS}, not {ablation!r}")
    for dotted, required in FROZEN:
        value = _get(cfg, dotted)
        if value is not KeyError and value != required:
            raise ValueError(f"CADRE method setting {dotted} must be {required!r}, not {value!r}")
    for dotted in EXCLUDED:
        if _get(cfg, dotted) is not KeyError:
            raise ValueError(f"{dotted} is not part of CADRE")
    return PROFILE
