"""Iteration logging with genuine completed-episode windows, across GPUs."""
from collections import deque
import statistics
import torch
import torch.distributed as dist


class EpisodeStatistics:
    """Partial episodes persist across rollouts; forced revision resets discard them."""
    def __init__(self, tasks, envs_per_task, device, window=100, saved=None):
        self.tasks, self.n, self.window = list(tasks), envs_per_task, window
        self.returns = torch.zeros(len(tasks) * envs_per_task, device=device)
        self.lengths = torch.zeros_like(self.returns, dtype=torch.long)
        self.ids = torch.arange(len(tasks), device=device).repeat_interleave(envs_per_task)
        self.pending = []
        self.histories = {t: deque((saved or {}).get(t, []), maxlen=window) for t in tasks}

    @torch.no_grad()
    def observe(self, result):
        self.returns += result["rewards"]
        self.lengths += 1
        done = result["terminated"] | result["truncated"]
        ix = done.nonzero().flatten()
        if ix.numel():
            self.pending.append(torch.stack((self.ids[ix].float(), self.returns[ix], self.lengths[ix].float(),
                                             result["success"][ix].float(), result["truncated"][ix].float()), dim=1))
            self.returns[ix] = 0
            self.lengths[ix] = 0

    def discard_partial(self, reset_history=False):
        self.returns.zero_()
        self.lengths.zero_()
        if reset_history:
            # Returns under two reward versions must not share one average.
            for history in self.histories.values(): history.clear()

    def finish_rollout(self):
        # Only completed episodes cross the host boundary, capped by the window.
        rows = []
        if self.pending:
            all_rows = torch.cat(self.pending)
            for i in range(len(self.tasks)):
                rows.extend(all_rows[all_rows[:, 0] == i][-self.window:].cpu().tolist())
        self.pending.clear()
        batches = [rows]
        if dist.is_initialized():
            batches = [None] * dist.get_world_size()
            dist.all_gather_object(batches, rows)
        for batch in batches:
            for task_index, reward, length, success, timeout in batch:
                self.histories[self.tasks[int(task_index)]].append(
                    {"return": reward, "length": int(length), "success": success, "timeout": timeout})
        result = {}
        for task, history in self.histories.items():
            if history:
                result[task] = {"mean_return": statistics.mean(x["return"] for x in history),
                                "mean_length": statistics.mean(x["length"] for x in history),
                                "native_success_rate": statistics.mean(x["success"] for x in history),
                                "timeout_rate": statistics.mean(x["timeout"] for x in history),
                                "window_episodes": len(history)}
        return result

    def state_dict(self):
        # Resume starts fresh physical episodes, so save only completed histories.
        return {key: list(value) for key, value in self.histories.items()}


def iteration_metrics(row, cfg, agent):
    iteration = row["update_seconds"]
    values = {"Perf/collection_time": row["rollout_seconds"],
              "Perf/learning_time": iteration - row["rollout_seconds"],
              "Perf/iteration_time": iteration,
              "Perf/total_fps": row["ppo"]["sample_count"] / iteration,
              "Train/iteration": row["update"], "Train/environment_steps": row["global_environment_steps"],
              "Policy/mean_noise_std": float(agent.log_std.detach().exp().mean()),
              "Loss/value_function": row["ppo"]["value_loss"],
              "Loss/surrogate": row["ppo"]["policy_loss"],
              "Loss/entropy": row["ppo"]["entropy"],
              "Loss/learning_rate": row["ppo"]["learning_rate"],
              "Train/optimizer_steps_this_iteration": row["ppo"]["optimizer_steps"]}
    for task in row["tasks"]:
        name = task["task_id"]
        values["Rollout/mean_step_reward/" + name] = task["mean_step_reward"]
        values["Train/completed_episodes/" + name] = task["completed_episodes"]
        values["Train/completed_episodes_total/" + name] = task["completed_training_episodes_total"]
        ep = row.get("episode_statistics", {}).get(name)
        if ep:
            values["Train/mean_reward/" + name] = ep["mean_return"]
            values["Train/mean_episode_length/" + name] = ep["mean_length"]
            values["Train/native_success_rate/" + name] = ep["native_success_rate"]
            values["Episode_Termination/time_out/" + name] = ep["timeout_rate"]
            values["Train/episode_window_count/" + name] = ep["window_episodes"]
    ep_stats = list(row.get("episode_statistics", {}).values())
    if ep_stats:
        # Equal task weights; unlike RSL's single-task window, tasks stay visible.
        values["Train/mean_reward"] = statistics.mean(x["mean_return"] for x in ep_stats)
        values["Train/mean_episode_length"] = statistics.mean(x["mean_length"] for x in ep_stats)
    if cfg.get("popart", {}).get("enabled", True):
        for i, task in enumerate(cfg["tasks"]):
            values["PopArt/mean/" + task] = float(agent.popart.mean[i])
            values["PopArt/std/" + task] = float(agent.popart.std[i])
    curriculum = row.get("curriculum")
    if curriculum:
        values["Curriculum/course_index"] = curriculum["course_index"]
        reset = curriculum.get("reset", {})
        if reset:
            values["Curriculum/reset_level"] = reset["level_index"]
            values["Curriculum/reset_original_fraction_configured"] = reset["training_original_fraction"]
            if reset.get("distance_m"):
                values["Curriculum/reset_distance_min_m"], values["Curriculum/reset_distance_max_m"] = reset["distance_m"]
        progress = row["curriculum_progress"]
        values["Curriculum/promotion_consecutive_passes"] = progress["consecutive_passes"]
        values["Curriculum/promotion_required"] = progress["required"]
        for task in row["curriculum_training"]["tasks"]:
            for cohort, counts in task["this_update"].items():
                prefix = "Curriculum/Train/" + task["task_id"] + "/" + cohort + "/"
                values[prefix + "completed_episodes"] = counts["completed_episodes"]
                for key in ("target_success_rate", "native_success_rate"):
                    if counts[key] is not None: values[prefix + key] = counts[key]
            prefix = "Curriculum/Reset/" + task["task_id"] + "/"
            sampling = task["reset_sampling_this_update"]
            if sampling["original_fraction"] is not None:
                values[prefix + "original_fraction_actual"] = sampling["original_fraction"]
            for level, count in sampling["counts_by_level"].items():
                values[prefix + "draws_" + level] = count
            for cohort, count in task["active_environments"].items():
                values[prefix + "active_" + cohort] = count
    return values


def print_iteration(row, cfg, values):
    lines = ["#" * 80, f"Learning iteration {row['update']}/{cfg['updates']}",
             f"  Collection time: {values['Perf/collection_time']:.3f}s "
             f"({cfg['rollout_steps']} control steps/environment)",
             f"  Learning time:   {values['Perf/learning_time']:.3f}s",
             f"  Iteration time:  {values['Perf/iteration_time']:.3f}s",
             f"  Steps per second: {values['Perf/total_fps']:.0f}",
             f"  Total steps: {row['global_environment_steps']}",
             f"  PPO optimizer steps: {row['ppo']['optimizer_steps']}; "
             f"learning rate: {values['Loss/learning_rate']:.6g}",
             f"  Value loss: {values['Loss/value_function']:.5f}; "
             f"surrogate loss: {values['Loss/surrogate']:.5f}"]
    if not row.get("episode_statistics"):
        lines.append("  Episode statistics: waiting for completed episodes")
    else:
        lines.extend([f"  Mean reward (equal task weights): {values['Train/mean_reward']:.3f}",
                      f"  Mean episode length: {values['Train/mean_episode_length']:.1f}"])
    for task in row["tasks"]:
        name = task["task_id"]
        ep = row.get("episode_statistics", {}).get(name)
        line = f"  {name}: step_reward={task['mean_step_reward']:.4f}; ended={task['completed_episodes']}"
        if ep:
            line += (f"; mean_return={ep['mean_return']:.3f}; mean_length={ep['mean_length']:.1f}"
                     f"; native_success={ep['native_success_rate']:.1%}; timeout={ep['timeout_rate']:.1%}"
                     f" (last {ep['window_episodes']} completed episodes)")
        lines.append(line)
    lines.append(f"  Feedback due: {row['feedback_due']}")
    if row.get("curriculum"):
        curriculum = row["curriculum"]
        reset = curriculum.get("reset", {})
        distance = reset.get("distance_m")
        label = "reset_distance_m"
        lines.append(f"  Curriculum: {curriculum['course']} ({curriculum['course_index']+1}/{curriculum.get('course_count', 4)}); "
                     f"reset={reset.get('id', 'original')} "
                     f"({reset.get('level_index', 3)+1}/4); {label}={distance}; "
                     f"original reset draw fraction configured={reset.get('training_original_fraction', 1.):.1%}")
        for task in row["curriculum_training"]["tasks"]:
            def rate(counts):
                n = counts['completed_episodes']
                return f"{counts['target_success_rate']:.1%} ({counts['target_successes']}/{n})" if n else "n/a (0 completed)"
            parts = [f"{name}={rate(counts)}" for name, counts in task["this_update"].items()]
            lines.append("  Curriculum train target (all completed episodes this update): " + "; ".join(parts))
            sampling = task["reset_sampling_this_update"]
            fraction = sampling["original_fraction"]
            lines.append("  Reset draws this update: " + str(sampling["counts_by_level"]) +
                         (f"; original={fraction:.1%}" if fraction is not None else "; original=n/a") +
                         "; active environments=" + str(task["active_environments"]))
        progress = row["curriculum_progress"]
        lines.append(f"  Promotion evaluations >= {progress['threshold']:.0%}: "
                     f"{progress['consecutive_passes']}/{progress['required']}; "
                     f"trigger={progress['trigger']}; minimum updates={progress['min_course_updates']}")
        from .curriculum_telemetry import evaluation_line
        lines.append(evaluation_line(row.get("latest_curriculum_evaluation")))
    print("\n".join(lines), flush=True)
