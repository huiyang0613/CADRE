"""Feedback reads and edits stage programs whether or not stages carry a phase contract."""
import copy
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'runtime/source'))
from cadre.feedback import program as protocol
from cadre.feedback.stage_interface import contract, template_id
from cadre.framework.config import digest
from cadre.rewards.program import VERSION

TASK = 'suite/task'


def program(scale):
    return {'version': VERSION, 'memory': {}, 'definitions': {
        'height': {'op': 'dot', 'args': [{'read': ['state', 'bodies', 'obj', 'position']}, {'const': [0., 0., 1.]}]},
        'lift': {'op': 'clamp', 'args': [{'op': 'div', 'args': [{'ref': 'height'}, {'const': scale}]}, {'const': 0.}, {'const': 1.}]}},
        'outputs': {'score': {'ref': 'lift'}, 'complete': {'op': 'ge', 'args': [{'ref': 'lift'}, {'const': 1.}]}},
        'diagnostics': {'lift': {'ref': 'lift'}}}


def descriptor(contracts=False):
    stages = []
    for index, name in enumerate(('grasp', 'place')):
        constraint = {'operator': 'grasp_lift', 'subject': 'obj', 'reference': 'gripper', 'program': program(.1 + index)}
        if contracts:
            constraint['phase_contract'] = {'template_id': 'shared_template'} if index == 0 else {'template_id': 'place_template'}
        stages.append({'id': name, 'depends_on': [] if index == 0 else ['grasp'], 'constraint': constraint})
    return {TASK: {'task_id': TASK, 'stages': stages}}


class StageInterfaceTests(unittest.TestCase):
    def test_declared_stages_are_named_by_their_id(self):
        descriptors = descriptor()
        stage = descriptors[TASK]['stages'][0]
        self.assertIsNone(contract(stage))
        self.assertEqual(template_id(stage), 'grasp')
        catalog = protocol.programs(descriptors)
        self.assertEqual(sorted(catalog), ['grasp', 'place'])
        self.assertEqual(catalog['grasp']['locations'], [{'task_id': TASK, 'stage_id': 'grasp'}])

    def test_declared_stage_program_edit_applies(self):
        import json
        # A frozen declared R0 (two stages, each with its own program) used as test data.
        descriptors = json.loads((ROOT/'tests/fixtures/declared_salad_r0.json').read_text())
        task = next(iter(descriptors))
        catalog = protocol.programs(descriptors)
        self.assertEqual(sorted(catalog), ['pick_up_salad_dressing', 'place_salad_dressing_in_basket'])
        path = '/definitions/lift_while_held/args/1/args/0/args/1'
        response = {'summary': 'shorten the lift scale', 'decision': 'revise', 'unavailable_measurements': [], 'edits': [{
            'template_id': 'pick_up_salad_dressing', 'parent_program_hash': catalog['pick_up_salad_dressing']['program_hash'],
            'hypothesis': 'h', 'alternatives': 'a', 'expected_online_effect': 'e', 'evidence_refs': ['ref:1'], 'checks': [],
            'operations': [{'op': 'replace', 'path': path, 'value_json': '{"const": 0.03}'}]}]}
        revised, deltas = protocol.apply_response(response, descriptors, {'ref:1': {'task_id': task}}, require_checks=False)
        stages = {s['id']: s for s in revised[task]['stages']}
        self.assertEqual(stages['pick_up_salad_dressing']['constraint']['program']['definitions']['lift_while_held']['args'][1]['args'][0]['args'][1],
                         {'const': 0.03})
        self.assertEqual([d['template_id'] for d in deltas], ['pick_up_salad_dressing'])
        original = {s['id']: s for s in descriptors[task]['stages']}
        self.assertEqual(stages['place_salad_dressing_in_basket'], original['place_salad_dressing_in_basket'])


if __name__ == '__main__':
    unittest.main()
