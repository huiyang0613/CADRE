"""Task-independent signal measurements; oscillation is not a rejection criterion."""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics

MEASUREMENT_SCHEMA = 'cadre.reward_signal_measurements.v1'


def distribution(values):
    values = list(values)
    if not values:
        return {'count': 0, 'mean': None, 'std': None, 'min': None, 'max': None}
    if not all(math.isfinite(float(x)) for x in values):
        raise ValueError('Non-finite reward-signal evidence')
    return {'count': len(values), 'mean': statistics.mean(values),
            'std': statistics.pstdev(values), 'min': min(values), 'max': max(values)}


def correlation(values, lag):
    if lag < 1 or len(values) < 2 * lag + 1:
        return None
    a, b = values[:-lag], values[lag:]
    ma, mb = statistics.mean(a), statistics.mean(b)
    aa = sum((x - ma) ** 2 for x in a)
    bb = sum((y - mb) ** 2 for y in b)
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / math.sqrt(aa * bb) if aa and bb else None


def transition_summary(transitions, gamma, initial_potential=None):
    """Summarize actual wrapper outputs, without inventing physical stationarity."""
    rewards = [row['reward'] for row in transitions]
    result = {'steps': len(rewards), 'reward': distribution(rewards),
              'reward_sum': sum(rewards), 'absolute_reward_sum': sum(abs(x) for x in rewards),
              'reward_sign_changes': sum(a * b < 0 for a, b in zip(rewards, rewards[1:])),
              'claim': 'Replay on recorded states, not a new rollout or a learning outcome.'}
    if initial_potential is None or any(row.get('potential') is None for row in transitions):
        result['potential'] = {'status': 'unavailable'}
        return result
    previous = initial_potential
    jumps, flat_rewards, flat_expected = [], [], []
    for row in transitions:
        phi = row['potential']
        jumps.append(abs(phi - previous))
        if not row.get('terminal') and abs(phi - previous) <= 1e-7:
            flat_rewards.append(row['reward'])
            flat_expected.append((gamma - 1) * previous)
        previous = phi
    result['potential'] = {'status': 'measured', 'initial': initial_potential,
        'range': distribution(row['potential'] for row in transitions),
        'total_variation': sum(jumps), 'maximum_step_change': max(jumps, default=0.),
        'unchanged_potential_reward': distribution(flat_rewards),
        'unchanged_potential_expected_discount_term': distribution(flat_expected),
        'interpretation': 'Unchanged potential does not imply unchanged physical state. '
            'The discount term is negative for positive constant potential when gamma < 1.'}
    return result


def training_summary(rows, cfg):
    """Keep contiguous reward/course/reset versions separate; never select a winner."""
    groups = []
    for row in rows:
        course = row.get('curriculum', {})
        reset = course.get('reset', {})
        identity = (row.get('descriptor_hash'), course.get('course'), reset.get('id'),
                    reset.get('bank_hash'), course.get('evaluation_protocol_hash'))
        if not groups or groups[-1][0] != identity or row['update'] != groups[-1][1][-1]['update'] + 1:
            groups.append((identity, []))
        groups[-1][1].append(row)
    summaries = []
    horizons = {c['id']: c['horizon'] for c in cfg.get('curriculum', {}).get('courses', [])}
    rollout = cfg.get('rollout_steps')
    for identity, segment in groups:
        horizon = horizons.get(identity[1])
        period = horizon // rollout if horizon and rollout and horizon % rollout == 0 else None
        tasks = []
        for task in sorted({t['task_id'] for row in segment for t in row.get('tasks', [])}):
            points = [(row, next(t for t in row['tasks'] if t['task_id'] == task))
                      for row in segment if any(t['task_id'] == task for t in row.get('tasks', []))]
            values = [t['mean_step_reward'] for row, t in points]
            phases = defaultdict(list)
            ends = defaultdict(int)
            if period:
                for row, value in points:
                    phase = row['update'] % period
                    phases[phase].append(value['mean_step_reward'])
                    ends[phase] += value.get('completed_episodes', 0)
            total_ends = sum(ends.values())
            tasks.append({'task_id': task, 'mean_step_reward': distribution(values),
                'lag1_correlation': correlation(values, 1),
                'horizon_period_correlation': correlation(values, period) if period else None,
                'phase_profile': [{'update_mod_period': phase, 'reward': distribution(v),
                    'completed_episodes': ends[phase]} for phase, v in sorted(phases.items())],
                'largest_completion_phase_fraction': max(ends.values()) / total_ends if total_ends else None,
                'completed_episode_window_first': segment[0].get('episode_statistics', {}).get(task),
                'completed_episode_window_last': segment[-1].get('episode_statistics', {}).get(task),
                'episode_window_caveat': 'Rolling completed-episode windows can overlap and inherit '
                    'checkpoint history; early values are not automatically new-reward episodes.'})
        ppo = {}
        for key in ('entropy', 'value_loss', 'policy_loss', 'learning_rate', 'kl', 'clip_fraction'):
            values = [row['ppo'][key] for row in segment if key in row.get('ppo', {})]
            ppo[key] = {**distribution(values), 'first': values[0] if values else None,
                        'last': values[-1] if values else None}
        summaries.append({'descriptor_hash': identity[0], 'course': identity[1], 'reset_id': identity[2],
            'reset_bank_hash': identity[3], 'evaluation_protocol_hash': identity[4],
            'first_update': segment[0]['update'], 'last_update': segment[-1]['update'],
            'updates': len(segment), 'horizon_steps': horizon, 'rollout_steps': rollout,
            'expected_horizon_period_updates': period, 'tasks': tasks, 'ppo': ppo})
    return {'schema': MEASUREMENT_SCHEMA, 'segments': summaries,
        'interpretation': 'Periodic correlation is descriptive, not proof of a reward defect. '
            'Compare fixed progress and retention within matched contexts; raw returns across '
            'reward definitions are not a performance ranking. PPO fields reflect the writer rank.'}


def read_training_evidence(run_root, cfg, cutoff, max_rows=500):
    """Read only a named run's logs through the diagnosis cutoff; no history discovery."""
    filename = Path(run_root) / 'rank_00/updates.jsonl'
    if not filename.exists():
        return {'status': 'unavailable', 'reason': 'No local training update log', 'segments': []}
    # Hash the exact selected complete lines, excluding a concurrently appended partial line.
    selected = []
    with filename.open('rb') as stream:
        for number, line in enumerate(stream, 1):
            if not line.endswith(b'\n'):
                break
            row = json.loads(line)
            if row['update'] <= cutoff:
                selected.append((number, line, row))
                if len(selected) > max_rows:
                    selected.pop(0)
    if not selected:
        return {'status': 'unavailable', 'reason': 'No updates through evidence cutoff', 'segments': []}
    return {'status': 'measured', 'source': str(filename), 'evidence_cutoff_update': cutoff,
        'line_numbers': [x[0] for x in selected],
        'selected_complete_lines_sha256': hashlib.sha256(b''.join(x[1] for x in selected)).hexdigest(),
        **training_summary([x[2] for x in selected], cfg)}
