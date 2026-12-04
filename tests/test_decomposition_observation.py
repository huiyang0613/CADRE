"""Observation bindings derived from the shared decomposition, one rule for every task."""
import copy
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'runtime/source'))
from cadre.envs.observation import (JOINT_PROFILE, ObservationSpec, decomposition_bindings,
                                    decomposition_observation)

TASK = 'libero_goal/open_the_middle_drawer_of_the_cabinet'
DRAWER = json.loads((ROOT/'tests/fixtures/descriptors/open_the_middle_drawer_of_the_cabinet.json').read_text())


class DecompositionObservationTests(unittest.TestCase):
    def test_drawer_observes_its_cabinet_and_drawer_joint(self):
        self.assertEqual(decomposition_bindings(DRAWER), (['wooden_cabinet_1'], [], ['wooden_cabinet_1_middle_level']))
        config = decomposition_observation({TASK: DRAWER})
        spec = ObservationSpec.from_descriptors([DRAWER], config)
        # Robot 25 + one entity slot 10 + one joint slot 2.
        self.assertEqual(spec.dimension, 37)
        self.assertEqual(spec.names(DRAWER), (['wooden_cabinet_1'], [], ['wooden_cabinet_1_middle_level']))
        layout = spec.to_dict()
        self.assertEqual(layout['profile'], JOINT_PROFILE)
        self.assertEqual(layout['joints_by_task'], {TASK: ['wooden_cabinet_1_middle_level']})
        self.assertEqual(layout['joint_fields'], ['normalized_position:1', 'valid:1'])

    def test_bindings_follow_first_use_and_skip_the_gripper(self):
        descriptor = {'task_id': 't', 'entities': {'bowl': {}, 'drawer': {}},
            'stages': [{'constraint': {'operator': 'joint_target', 'subject': 'drawer', 'reference': 'drawer', 'joint': 'slide'}},
                       {'constraint': {'operator': 'grasp_lift', 'subject': 'bowl', 'reference': 'gripper'}},
                       {'constraint': {'operator': 'in_region', 'subject': 'bowl', 'reference': 'drawer', 'site': 'inside'}}],
            'final_constraints': []}
        self.assertEqual(decomposition_bindings(descriptor), (['drawer', 'bowl'], ['inside'], ['slide']))

    def test_invalid_joint_bindings_are_rejected(self):
        config = decomposition_observation({TASK: DRAWER})
        unknown = copy.deepcopy(config); unknown['joints_by_task'][TASK] = ['wooden_cabinet_1_handle']
        with self.assertRaisesRegex(ValueError, 'Unknown observation joints'):
            ObservationSpec.from_descriptors([DRAWER], unknown)
        missing = copy.deepcopy(config); missing['joints_by_task'] = {}
        with self.assertRaisesRegex(ValueError, 'joint bindings must cover'):
            ObservationSpec.from_descriptors([DRAWER], missing)
        with self.assertRaisesRegex(ValueError, 'require the task entity/site/joint schema'):
            ObservationSpec(1, 0, 1, version='cadre.task_entity_sites.v1', entity_bindings=((TASK, ('a',)),),
                            site_bindings=((TASK, ()),), joint_bindings=((TASK, ('j',)),))


if __name__ == '__main__':
    unittest.main()
