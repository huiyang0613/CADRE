#!/usr/bin/env python3
"""Run the shared initialization Agent on a LIBERO task in its Isaac scene.

One frozen initialization is meant to start every compared method. Inputs are
the instruction, labelled initial images and measured scene facts captured from
the Isaac scene by tools/capture_isaac_scene.py; the compiled stages, BDDL goal,
demonstrations and reward code are withheld. This tool never opens Isaac.

- decomposition: stages and final obligations, stopping at human review.
- reward_curriculum: for a decomposition, the initial reward (R0) as one physical
  program per stage and a data-defined curriculum whose potentials read R0
  diagnostics. Both are executed on real states before they are accepted.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT
os.environ.setdefault('CADRE_ROOT', str(PROJECT))
sys.path.insert(0, str(ROOT/'runtime/source'))
GENERATOR = 'cadre.generate_initialization.v1'
SKILL_REFERENCES = ROOT/'skills/references/skill_references.md'
# Gripper reference accepted by the native grasp_lift interpreter.
GRIPPER = 'gripper'
# The two cameras of the Isaac LIBERO scene.
CAMERAS = ('agentview_cam', 'eye_in_hand_cam')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def image_name(camera):
    return camera+'_initial_scene.png'


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2)+'\n')


def label(raw, target, title, inputs):
    from PIL import Image, ImageDraw
    raw = Image.fromarray(raw)
    rows = [title, 'Entity registry (initial positions, m):']
    for name, entity in inputs['scene_entities'].items():
        position = inputs['initial_state']['bodies'].get(name, {}).get('position')
        rows.append(f"{name} [{entity['category']}]" + (': ' + ', '.join(f'{v:.3f}' for v in position) if position else ''))
        for joint, info in entity.get('joints', {}).items():
            rows.append(f"  joint {joint}: {inputs['initial_state']['joints'].get(joint, 0.):.3f} in {info['range']}")
    canvas = Image.new('RGB', (raw.width+520, max(raw.height, 24+18*len(rows))), 'white')
    canvas.paste(raw, (0, 0))
    draw = ImageDraw.Draw(canvas)
    for index, row in enumerate(rows):
        draw.text((raw.width+12, 12+18*index), row, fill='black')
    canvas.save(target)


def validate(response, task_id, inputs, schema):
    import jsonschema
    descriptor = json.loads(response['descriptor_json'])
    jsonschema.Draft202012Validator(schema).validate(descriptor)
    if response['task_id'] != task_id or descriptor['task_id'] != task_id or descriptor['status'] != 'needs_review':
        raise ValueError('Initialization response identity or review state mismatch')
    entities = inputs['scene_entities']
    if set(descriptor['entities']) - set(entities) - {GRIPPER}:
        raise ValueError('Initialization invented an entity identity')
    seen = set()
    for stage in descriptor['stages']:
        if stage['id'] in seen or not set(stage['depends_on']) <= seen:
            raise ValueError('Initialization produced invalid stage dependencies')
        seen.add(stage['id'])
    sites = set(inputs['initial_state']['sites']) | {s for e in entities.values() for s in e.get('sites', {})}
    for constraint in [s['constraint'] for s in descriptor['stages']] + descriptor['final_constraints']:
        if constraint['subject'] not in entities or constraint['reference'] not in set(entities) | {GRIPPER}:
            raise ValueError('Constraint names an unknown entity')
        if constraint['operator'] == 'joint_target' and constraint.get('joint') not in entities[constraint['subject']].get('joints', {}):
            raise ValueError('joint_target names a joint its subject does not own')
        if constraint.get('site') and constraint['site'] not in sites:
            raise ValueError('Constraint names an unknown site')
    if descriptor['provenance']['goal_section_used'] or descriptor['provenance']['obj_of_interest_used']:
        raise ValueError('Initialization used excluded supervision')
    return descriptor


REWARD_ROOTS = ('state', 'initial', 'memory', 'next')
INITIAL_FIELDS = ('bottom_z', 'height')
CHECK_LEVELS = ('near', 'middle', 'far')
COURSE_RULES = """C1 No course is stricter than success. C1 constrains, per subject, the courses that require a task-success
relation of that subject (the same relation over the same bodies as task success). Such a course uses success's own
tolerances or looser ones, never tighter, and adds no condition on that subject that no success state satisfies,
whether new (a coupling, contact, pose or speed success excludes) or kept from an earlier course. Another subject
may meanwhile be in an intermediate state (aligned, coupled, lifted or transported; C5, C4) while earlier subjects
keep their completed success relations.
C2 Each course adds one new physical event to the previous one (skill reference G01).
C3 A course states which relation is reached, not how: no orientation, speed, height, grasp-location or path
requirement unless task success itself requires it, except the C5 align and lift relations.
C4 Relocation. When task success puts a subject at a destination relation (in a region, on a support, at a site)
that does not hold initially, the plan has a transport course after the subject's C5 lift course and before the
first course that requires that relation, full_task included: the subject is still coupled and inside the
destination's horizontal footprint, or within one measured subject size of the destination site measured
horizontally (no height ceiling, which would narrow a kept lift clearance into a band), while its
relation to that destination is not required. Its new event is the change of place (C2); it states no path or
speed (C3) and may keep the lift clearance.
C5 Grasp. Every subject the plan transports is first reached in three consecutive courses, one event each: align
(the gripper open, within a few centimetres of the subject and oriented so that closing the fingers grips it; no
finger contact required), couple (opposing finger contacts on the subject) and lift (the subject still coupled and
its lowest point about 1 cm above the destination's highest point, such as a rim or top surface, from measured
geometry). When a held tool moves the subject (C9), this chain is the tool's and the subject is never grasped;
a subject pushed by a tool the gripper does not hold (C10) is never grasped either.
C6 Release. A course that first puts a subject at its success relation (a placement) is directly followed by a
release course: the subject still holds that relation, no finger contacts it and the gripper is open, as in a
success state. Its new event is the release (C2). A subject moved by a tool (C9, C10) is never held, so its
placement needs no release course unless task success itself requires the gripper open.
C7 Withdraw. A release course followed by courses of another subject is directly followed by a withdraw course: the
gripper is open and touches nothing, its lowest point is one measured subject height above the released
subject's top, and the released subject keeps its relation. Its new event is the withdrawal (C2); C3 exempts
this clearance.
C8 Approach. When the gripper turns to a subject after manipulating another one, that subject's C5 align course is
directly preceded by an approach course: the open gripper is over the subject's horizontal footprint at the C7
clearance height and touches nothing, while earlier subjects keep their relations.
C9 Tool. When the instruction requires a subject to be moved with a tool the gripper holds (pushed, poked or pulled)
instead of grasped, the plan reaches the tool in its C5 align, couple and lift courses (lift: the tool still coupled
and its lowest point about 1 cm above the surface it rested on, from measured geometry) and names the tool in the
transport course. That course replaces C4's footprint condition: the tool is still coupled, no finger contacts the
subject, and the subject has moved at least one measured subject size from its initial position toward the
destination while its relation to that destination is not yet required. Its new event is the subject's change of
place under the tool (C2).
C10 Pushed tool. When the instruction lets the gripper move a tool without holding it (the tool need not be
grasped) and the tool moves the subject, the plan reaches the tool in two consecutive courses, align (the gripper
within a few centimetres of the tool; no contact required) and contact (a robot link touches the tool; no grip or
lift required), and names it as pushed_tool in the transport course. That course replaces C4's footprint
condition: the tool touches the subject, no robot link touches the subject, and the subject has moved at least
one measured subject size from its initial position toward the destination while its relation to that
destination is not yet required. Its new event is the subject's change of place under the tool (C2). C5's couple
and lift and C9 do not apply to that tool.
For every course except full_task, course_audit_json lists {"id", "new_event", "success_relations" (a list of
{"subject", "relation", "destination"} the target requires, [] if none), "tolerances" ("as_success", "looser",
or "none" when it requires none), "grasp" ({"subject", "step": "approach", "align", "couple" or "lift"} for a C8/C5 course, {"subject", "step":
"align" or "contact"} for a C10 course of the pushed tool, else null), "transport" ({"subject", "destination"} for a
C4 transport course, {"subject", "destination", "tool"} for a C9 course, {"subject", "destination", "pushed_tool"}
for a C10 course, else null), "release" ({"subject"} for a
C6 release course, else null), "withdraw" ({"subject"} of the released subject for a C7 course, else null),
"manner_constraints" (must
be []; the C5 align and lift relations are not manner constraints)}, with the body and site names of INPUT; name a
destination by its decomposition constraint's reference body or site. A course without grasp and transport that
requires success relations must hold in the captured instructed-goal state (the task completed and settled, a
success state); the executor evaluates it there and checks C1 and C4–C10 from the audit and the decomposition.
"""


REWARD_PROMPT = """Design the initial reward (R0) and the training curriculum for the frozen task decomposition in INPUT.
Both are the shared initialization of several compared methods. Another method trains on R0 alone, without
courses, so R0 must be a complete reward for the instruction. Do not use any tool, read files, browse or
retrieve memory.

R0: return one program per decomposition stage, keyed by stage id, with definitions, outputs and diagnostics
(memory registers are optional). outputs.score is a finite [N] value in [0,1] that increases with physical
progress toward that stage's constraint. outputs.complete is an [N] bool that is true exactly when the stage's
constraint holds now; the executor adds the stable-step hold and dependency gating. Name continuous diagnostics
in [0,1] for physically distinct progress terms, so courses can use them. Read only state,
initial.bodies.<entity>.bottom_z|height and your own registers (memory/next); the base, stages and constraint
roots are unavailable. Roles such as $joint and $interaction_body resolve to the stage constraint's fields.
Use measured constants from INPUT.scene instead of estimates; when a point on a moving part matters, compute it
from that body's live pose with matvec. A score may also read the policy action (language.action), for example
to penalize large commands where the task requires the robot to come to rest; completion never reads it.

Curriculum: return 1..16 courses followed by {"id": "full_task", "horizon": H}. Each course has id, horizon (at
most H), hold_steps (1..20), prerequisites (the previous course id; [] for the first), program (a frozen
physical target: stateless, reads only state, outputs score in [0,1] and complete as bool) and potential
(weighted terms whose weights sum to 1: {"source": "diagnostic", "stage": <stage id>, "name": <R0 diagnostic>,
"weight": w} or {"source": "target", "course": <this or an earlier course id>, "weight": w}). Prefer diagnostic
terms: only learned diagnostics can be revised later. Course programs have no stage constraint, so they name
bodies, joints and sites explicitly instead of using roles. No course may already be complete in the initial scene.
Courses are optional training prerequisites, not new task obligations; full_task keeps native success.

COURSE RULES (requirements; the executor checks them):
{COURSE_RULES}
Return task_id, stage_programs_json (a JSON object mapping stage id to program), courses_json (a JSON array of
courses including full_task), course_audit_json and review_notes. Explain physical choices, alternatives and
limitations in the review notes.
"""
REWARD_PROMPT = REWARD_PROMPT.replace('{COURSE_RULES}\n', COURSE_RULES)


def state_interface(state):
    """Field shapes and every readable name, from an actual state."""
    import torch
    def shape(value):
        if torch.is_tensor(value):
            kind = 'bool' if value.dtype == torch.bool else 'float'
            return kind + (str(list(value.shape[1:])) if value.ndim > 1 else '')
        if isinstance(value, dict) and value and all(isinstance(key, tuple) for key in value):
            # Contact maps are keyed by entity pairs.
            return {'pairs': sorted(list(key) for key in value), 'value': shape(next(iter(value.values()))),
                    'read': 'a pair as a two-name list key, exactly as listed: ["state", "<group>", ["a", "b"]]'}
        if isinstance(value, dict):
            return {key: shape(item) for key, item in value.items()}
        return type(value).__name__
    result = {}
    for root, value in state.items():
        if isinstance(value, dict) and value and all(isinstance(v, dict) for v in value.values()):
            first = next(iter(value.values()))
            result[root] = {'names': sorted(value), 'fields_per_name': shape(first)}
        elif root == 'joints':
            result[root] = {'names': sorted(value), 'value': 'float scalar joint position (m or rad)'}
        else:
            result[root] = shape(value)
    return result


def check_reward_reads(program, entities, where):
    def walk(value):
        if isinstance(value, dict):
            if 'read' in value:
                path = value['read']
                if not path or path[0] not in REWARD_ROOTS:
                    raise ValueError(f'{where}: R0 reads only state, initial and its registers: {path}')
                if path[0] == 'initial' and (len(path) != 4 or path[1] != 'bodies'
                        or (path[2] not in entities and not str(path[2]).startswith('$')) or path[3] not in INITIAL_FIELDS):
                    raise ValueError(f'{where}: initial reads are initial.bodies.<entity>.bottom_z|height: {path}')
            for item in value.values():
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)
    walk(program)


def assemble_r0(native, decomposition, programs, decomposition_sha256):
    """Measured scene registry from the catalog; stages and obligations from the decomposition."""
    import copy
    from cadre.rewards.program import VERSION, validate_program
    stages = copy.deepcopy(decomposition['stages'])
    if set(programs) != {s['id'] for s in stages}:
        raise ValueError('R0 needs exactly one program per decomposition stage')
    for stage in stages:
        program = {'version': VERSION, 'memory': {}, **programs[stage['id']]}
        validate_program(program)
        check_reward_reads(program, native['entities'], stage['id'])
        stage['constraint']['program'] = program
    descriptor = copy.deepcopy(native)
    descriptor.pop('task_types', None)
    descriptor.update(stages=stages, final_constraints=copy.deepcopy(decomposition['final_constraints']),
        bindings=copy.deepcopy(decomposition['bindings']), issues=copy.deepcopy(decomposition['issues']),
        status='compiled', reward_version='R0',
        provenance={**native['provenance'], 'generator': GENERATOR, 'decomposition_sha256': decomposition_sha256,
                    'reward_source': 'shared initialization Agent', 'base_reward_reads': False,
                    'human_review': 'pending'})
    return descriptor


def check_decomposition_executes(native, decomposition, reward_config, state):
    """The frozen decomposition must run under the native evaluator before any reward is designed."""
    import copy
    from cadre.rewards.program import ProgramConstraintScoreSession, identity_program
    descriptor = copy.deepcopy(native)
    descriptor.update(stages=copy.deepcopy(decomposition['stages']),
                      final_constraints=copy.deepcopy(decomposition['final_constraints']), status='compiled')
    for stage in descriptor['stages']:
        stage['constraint']['program'] = identity_program()
    try:
        session = ProgramConstraintScoreSession(descriptor, reward_config, device='cpu', diagnostics_mode='preserve_v1')
        session.reset(state)
        session.step(state)
    except KeyError as error:
        raise ValueError(f'The decomposition is not executable by the native evaluator: missing field {error}. '
                         'Omit phase_contract, or supply every field its operator reads.') from error
    except (ValueError, TypeError) as error:
        raise ValueError(f'The decomposition is not executable by the native evaluator: {type(error).__name__}: {error}') from error


def compile_courses(courses, horizon):
    import copy
    from cadre.framework.curriculum_spec import DATA_ADAPTER, compile_program, validate_data_defined
    if not isinstance(courses, list) or not courses or courses[-1] != {'id': 'full_task', 'horizon': horizon}:
        raise ValueError(f'The curriculum ends with {{"id": "full_task", "horizon": {horizon}}}')
    compiled = [{**copy.deepcopy(c), 'program': compile_program(c['program'])} for c in courses[:-1]]
    compiled.append(copy.deepcopy(courses[-1]))
    for course in compiled[:-1]:
        if type(course.get('horizon')) is not int or not 1 <= course['horizon'] <= horizon:
            raise ValueError(f"Course {course.get('id')} horizon must be an integer in [1, {horizon}]")
    cfg = {'curriculum': {'course_adapter': DATA_ADAPTER, 'courses': compiled}}
    validate_data_defined(cfg)
    return cfg


def task_relations(decomposition):
    """(subject, destination) pairs of the final constraints that place a subject at a reference body or site."""
    return [(c['subject'], c.get('reference') or c['site'], c.get('site') or c['reference'])
            for c in decomposition['final_constraints']
            if isinstance(c.get('subject'), str) and (c.get('reference') or c.get('site')) and not c.get('joint')]


def check_course_audit(audit, courses, measurements, relations_of_task=(), require_order=True):
    """Course rules C1, C3, C4 and C5 from the audit; C1 also on the captured success state."""
    failures = []
    ids = [c['id'] for c in courses[:-1]]
    if not isinstance(audit, list) or sorted(row.get('id') for row in audit if isinstance(row, dict)) != sorted(ids):
        return ['course_audit_json must list every course except full_task exactly once']
    goal = measurements.get('instructed_goal', {}).get('courses', {})
    pair = lambda value, keys: isinstance(value, dict) and set(value) == set(keys) and all(
        isinstance(value[k], str) and value[k] for k in keys)
    alias = {name: body for _, body, site in relations_of_task for name in (body, site)}
    key = lambda subject, destination: (subject, alias.get(destination, destination))
    rows = {row['id']: row for row in audit}
    fields = {'id', 'new_event', 'success_relations', 'tolerances', 'grasp', 'transport', 'release', 'withdraw',
              'manner_constraints'}
    required, transports, grasps, placed, releases, withdraws, tools, pushed = [], {}, {}, {}, {}, {}, {}, set()
    for index, course in enumerate(ids):
        row, where = rows[course], 'course ' + course
        if set(row) != fields:
            failures.append(where + ': audit fields are ' + ', '.join(sorted(fields)))
            continue
        relations, transport, grasp, release = row['success_relations'], row['transport'], row['grasp'], row['release']
        withdraw = row['withdraw']
        if not isinstance(row['new_event'], str) or not row['new_event'].strip():
            failures.append(where + ': name its one new physical event (C2)')
        if row['manner_constraints'] != []:
            failures.append(where + ': requires a manner the task success does not require (C3): ' + json.dumps(row['manner_constraints']))
        if not isinstance(relations, list) or not all(pair(r, ('subject', 'relation', 'destination')) for r in relations):
            failures.append(where + ': success_relations lists {subject, relation, destination} objects')
            continue
        if transport is not None and not (pair(transport, ('subject', 'destination'))
                                          or pair(transport, ('subject', 'destination', 'tool'))
                                          or pair(transport, ('subject', 'destination', 'pushed_tool'))):
            failures.append(where + ': transport is {subject, destination}, {subject, destination, tool} (C9), '
                            '{subject, destination, pushed_tool} (C10) or null')
            continue
        if grasp is not None and not (pair(grasp, ('subject', 'step'))
                                      and grasp['step'] in ('approach', 'align', 'couple', 'lift', 'contact')):
            failures.append(where + ': grasp is {subject, step: approach|align|couple|lift|contact} or null')
            continue
        if row['tolerances'] not in (('none',) if not relations else ('as_success', 'looser')):
            failures.append(where + ': success_relations and tolerances disagree, or tolerances are tighter than success (C1)')
        if release is not None and not (pair(release, ('subject',))
                                        and release['subject'] in {r['subject'] for r in relations}):
            failures.append(where + ': release is {subject} of a subject whose success relation it keeps, or null')
            continue
        if release is not None:
            releases.setdefault(release['subject'], index)
        if withdraw is not None and not (pair(withdraw, ('subject',))
                                         and withdraw['subject'] in {r['subject'] for r in relations}):
            failures.append(where + ': withdraw is {subject} of a released subject whose relation it keeps, or null')
            continue
        if withdraw is not None:
            withdraws.setdefault(withdraw['subject'], index)
        moving = {x['subject'] for x in (grasp, transport) if x} | {transport[k] for k in ('tool', 'pushed_tool')
                                                                    if transport and k in transport}
        for relation in relations:
            if relation['subject'] in moving:
                failures.append(where + f": requires a success relation of {relation['subject']} while it is still being "
                                'aligned, coupled, lifted or transported (C1)')
            required.append((index, where, key(relation['subject'], relation['destination'])))
            if release is None and withdraw is None:
                placed.setdefault(relation['subject'], index)
        if relations and not moving and not goal.get(course, {}).get('complete'):
            failures.append(where + ': requires a success relation but does not hold in the instructed goal (success) state (C1)')
        if transport is not None:
            carried = key(transport['subject'], transport['destination'])
            if any(key(r['subject'], r['destination']) == carried for r in relations):
                failures.append(where + ': a transport course does not yet require its subject at that destination (C4)')
            transports.setdefault(carried, index)
            if 'tool' in transport:
                tools.setdefault(transport['subject'], transport['tool'])
            if 'pushed_tool' in transport:
                tools.setdefault(transport['subject'], transport['pushed_tool'])
                pushed.add(transport['pushed_tool'])
        if grasp is not None:
            grasps.setdefault(grasp['subject'], []).append((index, grasp['step']))
    if not require_order:
        return failures
    required += [(len(ids), 'full_task', key(subject, body)) for subject, body, _ in relations_of_task]
    for index, where, (subject, destination) in required:
        if transports.get((subject, destination), index) >= index:
            others = [d for (s, d) in transports if s == subject and d != destination]
            failures.append(f'{where}: {subject} reaches {destination} without an earlier transport course (C4)'
                            + (f'; the transport courses name {others}, use the same destination' if others else ''))
    for subject, index in placed.items():
        # A subject moved by a tool is never grasped, so it has no release course (C9, C10).
        if subject not in tools and releases.get(subject) != index + 1:
            failures.append(f'course {ids[index]}: placing {subject} is not directly followed by its release course (C6)')
    for subject, index in releases.items():
        later = [g for g, steps in grasps.items() if g != subject and any(i > index for i, _ in steps)]
        if later and withdraws.get(subject) != index + 1:
            failures.append(f'course {ids[index]}: releasing {subject} before {later[0]} is not directly followed by '
                            'its withdraw course (C7)')
    for subject, steps in grasps.items():
        align = [i for i, step in steps if step == 'align'][:1]
        earlier = any(i < align[0] for i in releases.values()) if align else False
        if earlier and (align[0] - 1, 'approach') not in steps:
            failures.append(f'course {ids[align[0]]}: aligning {subject} after another subject is not directly '
                            'preceded by its approach course (C8)')
    for (subject, destination), index in transports.items():
        # C9: a tool-moved subject's align, couple and lift chain is the tool's; C10: a pushed tool's align and contact.
        carrier = tools.get(subject, subject)
        order = ('align', 'contact') if carrier in pushed else ('align', 'couple', 'lift')
        steps = grasps.get(carrier, [])
        chain = [i for i, step in steps if step == 'align'][:1]
        chain = chain and [chain[0] + k for k in range(len(order))]
        if not chain or [(i, s) for i, s in steps if i in chain] != list(zip(chain, order)) or chain[-1] >= index:
            failures.append(f'course {ids[index]}: {subject} is transported without consecutive {", ".join(order[:-1])} '
                            f'and {order[-1]} courses{" of its tool " + carrier if carrier != subject else ""} before it '
                            + ('(C10)' if carrier in pushed else '(C5)'))
    return failures


def execute(descriptor, cfg, states, reward_config):
    """Run R0 and course targets on real states; return measurements and violated requirements."""
    import math
    from cadre.framework.curriculum import validate_descriptor
    from cadre.framework.curriculum_spec import evaluate_program, physical_programs
    from cadre.rewards.program import ProgramConstraintScoreSession
    validate_descriptor(descriptor, cfg)
    final = [s['id'] for s in descriptor['stages'] if s['persistent_final_goal']]
    targets = physical_programs(cfg)
    rows, failures = {}, []
    def unit(name, value, where):
        if not math.isfinite(value) or not -1e-6 <= value <= 1+1e-6:
            failures.append(f'{where}: {name}={value} is not finite in [0,1]')
    for label, state in states.items():
        session = ProgramConstraintScoreSession(descriptor, reward_config, device='cpu', diagnostics_mode='preserve_v1')
        session.reset(state)
        session.step(state)
        stages = {}
        for index, stage in enumerate(descriptor['stages']):
            outputs, diagnostics = session.program_results[index]
            values = {'score': float(outputs['score']), 'complete': bool(outputs['complete'])}
            values.update({name: float(value) for name, value in diagnostics.items()})
            for name, value in values.items():
                if name != 'complete':
                    unit(name, value, f'{label}/{stage["id"]}')
            stages[stage['id']] = values
        courses = {}
        for course in cfg['curriculum']['courses'][:-1]:
            output = evaluate_program(targets[course['id']], state)
            potential = sum(term['weight'] * (stages[term['stage']][term['name']] if term['source'] == 'diagnostic'
                            else float(evaluate_program(targets[term['course']], state)['score'])) for term in course['potential'])
            courses[course['id']] = {'score': float(output['score']), 'complete': bool(output['complete']), 'potential': potential}
            unit('score', courses[course['id']]['score'], f'{label}/course {course["id"]}')
            unit('potential', potential, f'{label}/course {course["id"]}')
        rows[label] = {'stages': stages, 'courses': courses}
        if label.startswith('official_initial'):
            failures += [f'{label}: final stage {s} is already complete' for s in final if stages[s]['complete']]
            failures += [f'{label}: course {c} is already complete' for c, v in courses.items() if v['complete']]
    if 'instructed_goal' in rows:
        failures += [f'instructed_goal: final stage {s} is not complete' for s in final
                     if not rows['instructed_goal']['stages'][s]['complete']]
    return rows, failures


class Capture:
    """A scene captured from Isaac by tools/capture_isaac_scene.py."""

    def __init__(self, folder):
        import torch
        self.folder = Path(folder).resolve()
        self.receipt = json.loads((self.folder/'capture.json').read_text())
        self.inputs = json.loads((self.folder/'input.json').read_text())
        self.registry = json.loads((self.folder/'registry_descriptor.json').read_text())
        self.task_id, self.instruction = self.inputs['task_id'], self.inputs['instruction']
        for name, digest in self.receipt['files'].items():
            if sha(self.folder/name) != digest:
                raise ValueError('Captured scene file changed: ' + name)
        self.states = torch.load(self.folder/'states.pt', map_location='cpu', weights_only=False)
        self.images = [self.folder/image_name(camera) for camera in CAMERAS]


def reward_curriculum(args, options, identity, scene, output):
    from cadre.framework.config import read
    from cadre.rewards.program import language_spec
    if not args.decomposition:
        raise ValueError('reward_curriculum needs --decomposition')
    decomposition = json.loads(args.decomposition.read_text())
    if decomposition['task_id'] != scene.task_id:
        raise ValueError('The decomposition belongs to another task')
    if scene.receipt.get('decomposition_sha256') != sha(args.decomposition):
        raise ValueError('Capture the scene with this decomposition: its instructed goal state is needed')
    review = args.decomposition.parent/'receipt.json'
    review_status = json.loads(review.read_text()).get('status') if review.exists() else 'unknown'
    reward_config = read(args.reward_config)
    samples = scene.states
    check_decomposition_executes(scene.registry, decomposition, reward_config, samples['official_initial_train'])
    language = language_spec()
    language['roots'] = list(REWARD_ROOTS)
    inputs = {'schema': 'cadre.initialization_reward_curriculum_input.v1', 'task_id': scene.task_id,
        'instruction': scene.instruction, 'decomposition_review_status': review_status,
        'decomposition': {key: decomposition[key] for key in ('stages', 'final_constraints', 'bindings', 'issues')},
        'scene': {key: scene.inputs[key] for key in ('coordinate_convention', 'scene_entities', 'articulated_parts', 'initial_state', 'robot')},
        'state_interface': {**state_interface(samples['official_initial_train']),
                            'action': {'raw': 'float[7]', 'applied': 'float[7]', 'rule': 'see language.action'}},
        'initial_interface': {'bodies': {name: list(INITIAL_FIELDS) for name in scene.registry['entities']}},
        'language': language,
        'reward_composition': {key: reward_config[key] for key in ('aggregation', 'reward_semantics', 'stable_steps', 'gamma')},
        'curriculum_contract': {'adapter': 'data_defined_courses_v1', 'full_task_horizon_H': args.horizon,
            'prefix_reward': 'gamma * Phi_next - Phi_previous + 1 on reaching the course target; Phi is the course potential',
            'course_target_hold': 'the target counts as reached when complete holds for hold_steps consecutive control steps',
            'course_id_pattern': '^[a-z][a-z0-9_]{0,47}$', 'reserved_ids': ['open_alignment', 'stable_grasp', 'lift', 'full_task']},
        'demonstrations_provided': False, 'old_reward_implementation_provided': False}
    write(output/'input.json', inputs)
    schema = {'type': 'object', 'properties': {'task_id': {'type': 'string'},
        'stage_programs_json': {'type': 'string'}, 'courses_json': {'type': 'string'},
        'course_audit_json': {'type': 'string'},
        'review_notes': {'type': 'array', 'items': {'type': 'string'}}},
        'required': ['task_id', 'stage_programs_json', 'courses_json', 'course_audit_json', 'review_notes'],
        'additionalProperties': False}
    receipt = {'schema': 'cadre.initialization_agent_call.v1', 'phase': 'reward_curriculum', 'task_id': scene.task_id,
        **identity, 'decomposition_sha256': sha(args.decomposition), 'decomposition_review_status': review_status,
        'input_sha256': sha(output/'input.json'), 'reward_config_sha256': sha(args.reward_config),
        'scene_capture_sha256': sha(scene.folder/'capture.json'), 'reset_bank_sha256': scene.receipt['reset_bank_sha256'],
        'eligible_for_feedback_memory': False, 'user_review_required': True, 'status': 'failed', 'attempts': []}
    errors = []
    references, reference_receipt = skill_references(args, output)
    success, success_text, success_receipt = task_success(args, scene.task_id)
    receipt.update(reference_receipt, **success_receipt)
    if success:
        inputs['task_success'] = success
        write(output/'input.json', inputs)
        receipt['input_sha256'] = sha(output/'input.json')
    prompt = REWARD_PROMPT+success_text+references+'\nINPUT:\n'+json.dumps(inputs, indent=2)
    for attempt in range(args.attempts):
        folder = output/f'attempt_{attempt:02d}'
        folder.mkdir()
        write(folder/'response.schema.json', schema)
        text = prompt + ('\nVALIDATION ERRORS FROM THE PREVIOUS ATTEMPT:\n' + '\n'.join(errors) if errors else '')
        response, fields = call(options, folder, text, [], args.timeout)
        receipt['attempts'].append(fields)
        receipt['resolved_model'] = fields['resolved_model']
        if response is None:
            errors = ['The provider returned no accepted response.']
            continue
        try:
            value = json.loads(response)
            if value['task_id'] != scene.task_id:
                raise ValueError('Response task_id differs from the decomposition')
            descriptor = assemble_r0(scene.registry, decomposition, json.loads(value['stage_programs_json']),
                                     sha(args.decomposition))
            cfg = compile_courses(json.loads(value['courses_json']), args.horizon)
            measurements, failures = execute(descriptor, cfg, samples, reward_config)
            audit = json.loads(value['course_audit_json'])
            failures += check_course_audit(audit, cfg['curriculum']['courses'], measurements, task_relations(decomposition))
        except Exception as error:
            errors = [f'{type(error).__name__}: {error}']
            write(folder/'rejected.json', {'errors': errors})
            continue
        if failures:
            errors = failures
            write(folder/'rejected.json', {'errors': errors, 'measurements': measurements})
            continue
        write(output/'r0_descriptors.json', {scene.task_id: descriptor})
        write(output/'courses.json', cfg['curriculum']['courses'])
        write(output/'execution_checks.json', {'states': sorted(samples), 'measurements': measurements,
            'requirements': ['finite [0,1] scores, diagnostics and potentials', 'no final stage or course complete initially',
                             'every final stage complete at the instructed goal']})
        write(output/'review_notes.json', value['review_notes'])
        write(output/'course_audit.json', audit)
        receipt.update(status='awaiting_reward_review', accepted_attempt=attempt,
                       r0_sha256=sha(output/'r0_descriptors.json'), courses_sha256=sha(output/'courses.json'))
        return receipt
    receipt['validation_error'] = {'message': errors}
    return receipt


def task_success(args, task_id):
    """The frozen success evaluator, when a versioned contract replaces the native predicate."""
    if not args.success_contract:
        return None, '', {'success_contract': None}
    contract = json.loads(args.success_contract.read_text())
    definition = contract['tasks'][task_id]
    value = {'namespace': contract['namespace'], 'terms': definition['terms'],
             'release_requirement': definition.get('release_requirement')}
    text = ('\n\nTASK SUCCESS: INPUT.task_success is the frozen evaluator. The final stage and full_task must reach '
            'exactly this state. A release_requirement means the subject must end released by both fingers, with the '
            'gripper open and the subject at rest; a subject still held never succeeds.')
    return value, text, {'success_contract': {'path': str(args.success_contract), 'sha256': sha(args.success_contract)}}


def skill_references(args, output):
    """Reference text appended to both phases' prompts, copied beside the call and hashed."""
    if args.no_skill_references:
        return '', {'skill_references': None}
    target = Path(shutil.copyfile(SKILL_REFERENCES, output/'skill_references.md'))
    text = ('\n\nSKILL REFERENCES (reference only: testable priors, not task obligations or constraints; adapt them to '
            'the measured scene and instruction, and say in review_notes where your design departs from an entry):\n'
            + target.read_text())
    return text, {'skill_references': {'path': str(SKILL_REFERENCES.relative_to(ROOT)), 'sha256': sha(target)}}


def call(options, folder, prompt, images, timeout):
    """One read-only, schema-bound Agent call; returns (response text or None, receipt fields)."""
    from cadre.framework import agent_transport as transport
    (folder/'prompt.txt').write_text(prompt)
    response_file = folder/'response.json'
    command = transport.command(options, schema=folder/'response.schema.json', response=response_file,
                                workdir=folder, images=images)
    started = time.monotonic()
    result = subprocess.run(command, input=transport.stdin(options, prompt, images), text=True, capture_output=True,
                            timeout=timeout, **transport.process_options(options, folder))
    (folder/'agent_steps.jsonl').write_text(result.stdout)
    (folder/'stderr.log').write_text(result.stderr)
    if result.returncode == 0:
        transport.collect_response(options, result.stdout, response_file)
    events = transport.events(result.stdout)
    observed_tools = any(transport.tool_event(e) for e in events)
    resolved = transport.resolved_model(events)
    fields = {'resolved_model': resolved, 'duration_seconds': time.monotonic()-started, 'returncode': result.returncode,
              'tool_access_observed': observed_tools, 'prompt_sha256': sha(folder/'prompt.txt'),
              'usage': [u for u in map(transport.usage, events) if u is not None]}
    accepted = (result.returncode == 0 and not observed_tools and resolved in (None, options['model'])
                and response_file.exists())
    return (response_file.read_text() if accepted else None), fields


def main():
    from cadre.framework import agent_transport as transport
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--scene', type=Path, required=True, help='folder written by tools/capture_isaac_scene.py')
    parser.add_argument('--phase', choices=['decomposition', 'reward_curriculum'], default='decomposition')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--provider', choices=transport.PROVIDERS, required=True)
    parser.add_argument('--cli', help='claude or codex executable name or path (default: by provider, found on PATH)')
    parser.add_argument('--model', help='Codex default: gpt-6-astra; required for Claude')
    parser.add_argument('--effort', help='Codex default: high; required for Claude')
    parser.add_argument('--timeout', type=float, default=900)
    parser.add_argument('--decomposition', type=Path, help='reward_curriculum: the shared decomposition.json')
    parser.add_argument('--reward-config', type=Path, help="default: the captured taskpack's reward_config.json")
    parser.add_argument('--horizon', type=int, default=300)
    parser.add_argument('--attempts', type=int, default=3)
    parser.add_argument('--success-contract', type=Path,
                        help='versioned success contract shown to both phases instead of the native predicate')
    parser.add_argument('--no-skill-references', action='store_true',
                        help=f'omit {SKILL_REFERENCES.relative_to(ROOT)} from both phases')
    args = parser.parse_args()
    if args.provider == 'codex_cli':
        args.model = args.model or transport.DEFAULT_CODEX_MODEL
        args.effort = args.effort or transport.DEFAULT_CODEX_EFFORT
    elif not args.model:
        parser.error('--model is required for claude_cli')
    options = {'provider': args.provider, 'cli_path': args.cli or ('codex' if args.provider == 'codex_cli' else 'claude'),
               'model': args.model, 'effort': args.effort}
    # The initialization call uses the agent model-call path.
    transport.validate(options, agent_runtime=True)
    scene = Capture(args.scene)
    args.reward_config = args.reward_config or PROJECT/scene.receipt['taskpack']/'inputs/reward_config.json'
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    identity = {**transport.identity(options), 'requested_model': args.model, 'effort': args.effort}
    if args.phase == 'reward_curriculum':
        receipt = reward_curriculum(args, options, identity, scene, output)
    else:
        receipt = decompose(args, options, identity, scene, output)
    write(output/'receipt.json', receipt)
    print(json.dumps({k: receipt.get(k) for k in ('status', 'task_id', 'provider', 'resolved_model', 'validation_error')}), flush=True)
    if receipt['status'] == 'failed':
        raise SystemExit(1)


def decompose(args, options, identity, scene, output):
    rules = ROOT/'runtime/source/cadre/prompts/task_agent.md'
    shutil.copyfile(rules, output/'task_agent_rules.md')
    inputs = scene.inputs
    success, success_text, success_receipt = task_success(args, scene.task_id)
    if success:
        inputs = {**inputs, 'task_success': success}
    write(output/'input.json', inputs)
    images = []
    for source in scene.images:
        images.append(Path(shutil.copyfile(source, output/source.name)))
    references, reference_receipt = skill_references(args, output)
    descriptor_schema = ROOT/'runtime/source/cadre/configs/descriptor.schema.json'
    schema = {'type': 'object', 'properties': {'task_id': {'type': 'string'}, 'descriptor_json': {'type': 'string'},
        'review_notes': {'type': 'array', 'items': {'type': 'string'}}},
        'required': ['task_id', 'descriptor_json', 'review_notes'], 'additionalProperties': False}
    prompt = (rules.read_text()+'\n\nGenerate only a task decomposition for human review, never a reward, curriculum schedule or policy. '
        'Use only the supplied instruction, labelled initial images and measured scene facts. Entity IDs in the side panels label the images. '
        'Do not use any tool, read other files, browse, access prior runs or retrieve memory. '
        'This decomposition is the shared initialization of several compared methods; do not tailor it to one training framework. '
        'Set status=needs_review and reward_version=pending_R0. Keep optional execution prerequisites distinct from instruction-required final obligations. '
        'A stage is not automatically a training course: in review_notes, name which intermediate stages could be optional curriculum courses '
        'and the measured physical predicate that would certify each. '
        'All geometry is already measured; copy facts rather than infer sizes from pixels. Follow operator_field_contracts exactly. '
        'Return a JSON object with task_id, descriptor_json (a JSON-encoded cadre.descriptor.v1 object), review_notes. '
        'Use null dataset/BDDL paths and the filenames in INITIAL INPUT.images as source.preview_paths. '
        'articulated_parts lists the measured geoms of each moving body; use them for interaction regions instead of guessing. '
        f'Set provenance.generator={GENERATOR}, visual_agent_used=true, goal_section_used=false, obj_of_interest_used=false. '
        'The descriptor must satisfy this schema (needs_review is valid at this phase):\n'+descriptor_schema.read_text()+
        success_text+references+'\nINITIAL INPUT\n'+json.dumps(inputs, indent=2))
    from cadre.framework.config import read
    reward_config = read(args.reward_config)
    receipt = {'schema': 'cadre.initialization_agent_call.v1', 'phase': 'task_decomposition', 'task_id': scene.task_id,
        **identity, 'input_sha256': sha(output/'input.json'), 'rules_sha256': sha(rules), **reference_receipt, **success_receipt,
        'scene_capture_sha256': sha(scene.folder/'capture.json'), 'reward_config_sha256': sha(args.reward_config),
        'image_sha256': {p.name: sha(p) for p in images}, 'eligible_for_feedback_memory': False,
        'reward_generation_performed': False, 'user_review_required': True, 'status': 'failed', 'attempts': []}
    errors = []
    for attempt in range(args.attempts):
        folder = output/f'attempt_{attempt:02d}'
        folder.mkdir()
        write(folder/'response.schema.json', schema)
        text = prompt + ('\nVALIDATION ERRORS FROM THE PREVIOUS ATTEMPT:\n' + '\n'.join(errors) if errors else '')
        text, fields = call(options, folder, text, images, args.timeout)
        receipt['attempts'].append(fields)
        receipt['resolved_model'] = fields['resolved_model']
        if text is None:
            errors = ['The provider returned no accepted response.']
            continue
        try:
            response = json.loads(text)
            descriptor = validate(response, scene.task_id, inputs, json.loads(descriptor_schema.read_text()))
            # The decomposition must run under the native evaluator before any reward is designed.
            check_decomposition_executes(scene.registry, descriptor, reward_config, scene.states['official_initial_train'])
        except Exception as error:
            errors = [f'{type(error).__name__}: {error}']
            write(folder/'rejected.json', {'errors': errors})
            continue
        write(output/'decomposition.json', descriptor)
        write(output/'review_notes.json', response['review_notes'])
        receipt.update(status='awaiting_decomposition_review', accepted_attempt=attempt,
                       descriptor_sha256=sha(output/'decomposition.json'))
        return receipt
    receipt['validation_error'] = {'message': errors}
    return receipt

if __name__ == '__main__':
    main()
