"""Course structure for every curriculum consumer.

Every course before full_task comes from configuration: a frozen physical target
program and a potential over learned diagnostics or declared target scores.
full_task always keeps native success and the learned task reward.
"""
from __future__ import annotations

import copy
import math
import re

DATA_ADAPTER = 'data_defined_courses_v1'
# Reserved course names; a declared course may not use them.
RESERVED = {'open_alignment', 'stable_grasp', 'lift', 'full_task'}
COURSE_FIELDS = {'id', 'horizon', 'hold_steps', 'prerequisites', 'program', 'potential', 'description'}


def program_contract():
    """Model-owned expressions; the compiler supplies the fixed runtime envelope."""
    return {
        'required_members': ['definitions', 'outputs'],
        'outputs': ['score', 'complete'],
        'compiler_supplied': {'version': 'cadre.constraint_program.v1', 'memory': {}},
        'stateless': 'No register definitions or reads from memory/next. An empty memory object is runtime metadata, not state.',
        'example': {'definitions': {}, 'outputs': {
            'score': {'read': ['state', 'gripper', 'aperture_fraction']},
            'complete': {'op': 'ge', 'args': [
                {'read': ['state', 'gripper', 'aperture_fraction']}, {'const': .8}]}}},
        'example_scope': 'Syntax only; choose physical expressions from the supplied task evidence.',
    }


def compile_program(expressions):
    """Add omitted constants only; never rewrite expressions or bypass admission."""
    if not isinstance(expressions, dict):
        raise ValueError('Course program_json must encode an object with definitions and outputs')
    program = copy.deepcopy(expressions)
    for name, value in program_contract()['compiler_supplied'].items():
        program.setdefault(name, value)
    validate_program(program)
    return program


def course_ids(cfg):
    return tuple(c['id'] for c in cfg['curriculum']['courses'])


def course_targets(cfg):
    return tuple('native_success' if c == 'full_task' else c for c in course_ids(cfg))


def metric_names(cfg):
    return (*course_ids(cfg)[:-1], 'native_success')


def event_names(cfg):
    """Instantaneous physical events counted in evaluation reports, in course order."""
    return course_ids(cfg)[:-1]


def validate_program(program):
    from cadre.rewards.program import validate_program as validate
    validate(program)
    if program['memory'] or set(program['outputs']) != {'score', 'complete'}:
        raise ValueError('Intermediate course programs are stateless score/complete expressions')
    def walk(value):
        if isinstance(value, dict):
            keys = [part for k in value.get('read', ()) for part in (k if isinstance(k, list) else [k])]
            if 'read' in value and (value['read'][0] != 'state' or any(
                    isinstance(k, str) and k.startswith('$') for k in keys)):
                raise ValueError('Intermediate courses may read only explicit physical state fields')
            if 'read' in value and list(value['read'][:2]) == ['state', 'action']:
                raise ValueError('Course targets measure physical state, not the action')
            for child in value.values():
                walk(child)
        elif isinstance(value, list):
            for child in value:
                walk(child)
    walk(program)


def validate_data_defined(cfg):
    courses = cfg['curriculum']['courses']
    ids = course_ids(cfg)
    if (not 2 <= len(ids) <= 17 or len(set(ids)) != len(ids) or ids[-1] != 'full_task'
            or set(ids[:-1]) & RESERVED):
        raise ValueError('Data-defined curricula declare 1..16 own course IDs before full_task')
    if set(courses[-1]) - {'id', 'horizon'}:
        raise ValueError('full_task keeps native success and the learned task reward')
    weight = prior_target_weight(cfg)
    if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not 0 <= weight < 1:
        raise ValueError('prior_target_weight must be in [0, 1)')
    for i, c in enumerate(courses[:-1]):
        if set(c) - COURSE_FIELDS or not re.fullmatch(r'[a-z][a-z0-9_]{0,47}', c['id']):
            raise ValueError('Invalid data-defined course: ' + str(c.get('id')))
        if c['prerequisites'] != list(ids[max(0, i-1):i]):
            raise ValueError('Course prerequisites must follow the declared linear sequence')
        if type(c['hold_steps']) is not int or not 1 <= c['hold_steps'] <= 20:
            raise ValueError('Course targets need a bounded positive physical hold duration')
        validate_program(c['program'])
        sources = c['potential']
        if not isinstance(sources, list) or not sources:
            raise ValueError('Each course needs a potential')
        for source in sources:
            weight = source.get('weight')
            if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not math.isfinite(weight) or weight <= 0:
                raise ValueError('Potential weights must be positive')
            if source.get('source') == 'diagnostic':
                if set(source) != {'source', 'stage', 'name', 'weight'}:
                    raise ValueError('A diagnostic potential names one stage diagnostic')
            elif source.get('source') == 'target':
                if set(source) != {'source', 'course', 'weight'} or source['course'] not in ids[:i+1]:
                    raise ValueError('A target potential reads the current or an earlier course target')
            else:
                raise ValueError('Unknown potential source')
        if abs(sum(s['weight'] for s in sources) - 1) > 1e-6:
            raise ValueError('Potential weights must sum to one')


def prior_target_weight(cfg):
    """Share of each prefix course's potential held by the previous course's target score.

    A later course's declared potential may omit the skills its predecessor taught;
    without this share those skills lose their learner signal after promotion.
    """
    return cfg['curriculum'].get('prior_target_weight', 0.)


def critic_warmup_updates(cfg):
    """PPO updates after a learner enters a promoted course in which only the critic trains.

    Promotion changes the potential, horizon and subgoal at once; the critic's
    values then belong to the previous course, and its advantages would steer
    the unchanged actor away from the skills it was promoted for.
    """
    return cfg['curriculum'].get('critic_warmup_updates', 0)


TERMINAL_VALUE = 'absorbing_success_v1'


def full_task_terminal_value(cfg):
    """Whether a full-task success ends the episode as an absorbing state that keeps its reward.

    The learned full-task reward pays every step a stage stays satisfied. Ending the
    episode at success would forgo that stream, so finishing could be worth less than
    staying just short of success; the terminal reward gamma/(1-gamma) * r_T removes that.
    """
    return cfg['curriculum'].get('full_task_terminal_value')


FINAL_COURSE = 'full_task_early_stop_v1'
FINAL_COURSE_FIELDS = {'policy_id', 'good_floor', 'decline_delta', 'decline_evaluations',
                       'patience_evaluations', 'min_improvement', 'reset_plateau_evaluations'}


def final_course_policy(cfg):
    """The last course is judged by its own best, not by the 80% promotion gate.

    Progress is a new best validation success on the original-start cohort, the
    distribution the final test uses. Once the best reaches good_floor, a confirmed
    decline from it or patience_evaluations without progress ends training with the
    best checkpoint. Below good_floor, the same patience requests a diagnosis.
    """
    return cfg['curriculum'].get('final_course')


STALL_TASK_SUCCESS = 'stall_task_success_v1'
STALL_TASK_SUCCESS_FIELDS = {'policy_id', 'min_native_success', 'evaluations'}


def stall_task_success_policy(cfg):
    """A stalled earlier course whose task is already partly solved hands over to full_task.

    When an attempt at a course before full_task stalls and native task success on its
    last `evaluations` evaluations is at least min_native_success, the course has stopped
    being a step towards the task: training enters full_task instead of the stall response.
    """
    return cfg['curriculum'].get('stall_task_success')


def rehearsal_fraction(cfg):
    """Share of training resets that keep training the previous course (data-defined courses)."""
    return cfg['curriculum'].get('rehearsal_fraction', 0.)


def validate_training_transitions(cfg):
    warmup, rehearsal = critic_warmup_updates(cfg), rehearsal_fraction(cfg)
    if type(warmup) is not int or not 0 <= warmup <= 200:
        raise ValueError('critic_warmup_updates must be an integer in [0, 200]')
    if isinstance(rehearsal, bool) or not isinstance(rehearsal, (int, float)) or not 0 <= rehearsal <= .5:
        raise ValueError('rehearsal_fraction must be in [0, 0.5]')
    if full_task_terminal_value(cfg) not in (None, TERMINAL_VALUE):
        raise ValueError('Unknown full-task terminal value: ' + str(full_task_terminal_value(cfg)))
    final = final_course_policy(cfg)
    if final is not None:
        if not isinstance(final, dict) or set(final) != FINAL_COURSE_FIELDS or final['policy_id'] != FINAL_COURSE:
            raise ValueError('Invalid final-course policy')
        for key in ('good_floor', 'decline_delta', 'min_improvement'):
            if isinstance(final[key], bool) or not isinstance(final[key], (int, float)) or not 0 < final[key] < 1:
                raise ValueError(f'final_course.{key} must be in (0, 1)')
        for key in ('decline_evaluations', 'patience_evaluations', 'reset_plateau_evaluations'):
            if type(final[key]) is not int or not 1 <= final[key] <= 20:
                raise ValueError(f'final_course.{key} must be an integer in [1, 20]')
    stall = stall_task_success_policy(cfg)
    if stall is not None:
        rate = stall.get('min_native_success') if isinstance(stall, dict) else None
        if (not isinstance(stall, dict) or set(stall) != STALL_TASK_SUCCESS_FIELDS
                or stall['policy_id'] != STALL_TASK_SUCCESS):
            raise ValueError('Invalid stall task-success policy')
        if isinstance(rate, bool) or not isinstance(rate, (int, float)) or not 0 < rate < cfg['curriculum']['promotion_rate']:
            raise ValueError('stall_task_success.min_native_success must be in (0, promotion_rate)')
        if type(stall['evaluations']) is not int or not 1 <= stall['evaluations'] <= 5:
            raise ValueError('stall_task_success.evaluations must be an integer in [1, 5]')
    if warmup and cfg.get('training_backend') != 'rsl_rl':
        raise ValueError('Critic warm-up is implemented for the rsl_rl training backend')


def diagnostic_sources(cfg):
    return {(s['stage'], s['name']) for c in cfg['curriculum']['courses'][:-1]
            for s in c['potential'] if s['source'] == 'diagnostic'}


def validate_courses(cfg):
    if cfg['curriculum'].get('course_adapter') != DATA_ADAPTER:
        raise ValueError('CADRE curricula are data-defined')
    return validate_data_defined(cfg)


def physical_programs(cfg):
    from cadre.rewards.program import Program
    return {c['id']: Program(c['program'], {'subject': 'unused'})
            for c in cfg['curriculum']['courses'] if c['id'] != 'full_task'}


def evaluate_program(program, state):
    import torch
    mask = torch.ones_like(state['gripper']['aperture_fraction'], dtype=torch.bool)
    outputs, _ = program.evaluate({'state': state, 'base': {}}, mask)
    return outputs
