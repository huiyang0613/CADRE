"""Every shipped backend implements cadre/envs/interface.py, and validate_state enforces the state contract."""
import ast
from pathlib import Path
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'runtime/source'
sys.path.insert(0, str(SOURCE))
sys.path.insert(0, str(ROOT/'tests'))
from cadre.envs.interface import BACKEND_FUNCTIONS, validate_state


def definitions(path):
    """Top-level functions and {class: methods} of a source file, without importing it (Isaac needs Kit)."""
    tree = ast.parse(path.read_text())
    functions = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    classes = {n.name: {m.name for m in n.body if isinstance(m, ast.FunctionDef)}
               for n in tree.body if isinstance(n, ast.ClassDef)}
    return functions, classes


def state(n=2, entities=('cube',)):
    eye = torch.eye(3).expand(n, 3, 3).clone()
    return {'bodies': {e: {'position': torch.zeros(n, 3), 'rotation': eye.clone(), 'corners': torch.zeros(n, 8, 3),
                           'velocity': torch.zeros(n, 3)} for e in entities},
            'sites': {'bin_region': {'position': torch.zeros(n, 3), 'rotation': eye.clone(), 'half_size': torch.ones(n, 3)}},
            'joints': {},
            'gripper': {'position': torch.zeros(n, 3), 'rotation': eye.clone(), 'aperture_fraction': torch.ones(n)},
            'robot': {'arm_joint_position': torch.zeros(n, 7), 'arm_joint_velocity': torch.zeros(n, 7),
                      'finger_joint_position': torch.zeros(n, 2), 'finger_joint_velocity': torch.zeros(n, 2)},
            'finger_contacts': {e: {'left': torch.zeros(n, dtype=torch.bool), 'right': torch.zeros(n, dtype=torch.bool)}
                                for e in entities},
            'contacts': {}, 'support_contacts': {}}


class BackendConformanceTests(unittest.TestCase):
    def test_every_backend_module_provides_the_framework_functions(self):
        for name in ('isaac', 'isaaclab'):
            functions, _ = definitions(SOURCE/f'cadre/framework/backends/{name}.py')
            with self.subTest(backend=name):
                self.assertTrue(set(BACKEND_FUNCTIONS) <= functions, set(BACKEND_FUNCTIONS) - functions)

    def test_runtimes_groups_and_bridges_provide_their_methods(self):
        required = {'runtime': {'advance', 'close'}, 'group': {'reset', 'native_success'},
                    'bridge': {'snapshot', 'observations', 'invalidate'}}
        cases = {'cadre_libero': (('runtime.py', 'IsaacRuntime', 'runtime'), ('runtime.py', 'TaskGroup', 'group'),
                                 ('bridge.py', 'StateBridge', 'bridge'))}
        for package, rows in cases.items():
            for filename, cls, role in rows:
                _, classes = definitions(SOURCE/package/filename)
                with self.subTest(package=package, cls=cls):
                    self.assertTrue(required[role] <= classes[cls], required[role] - classes[cls])

    def test_isaaclab_runtime_reuses_the_isaac_runtime(self):
        for package, cls in (('cadre_isaaclab', 'IsaacLabRuntime'),):
            tree = ast.parse((SOURCE/package/'runtime.py').read_text())
            bases = {n.name: [ast.unparse(b) for b in n.bases] for n in tree.body if isinstance(n, ast.ClassDef)}
            self.assertEqual(bases[cls], ['IsaacRuntime'])


class StateContractTests(unittest.TestCase):
    def test_a_conforming_state_has_no_problems(self):
        descriptor = {'entities': {'cube': {'sites': {}}, 'bin': {'sites': {'bin_region': {}}}}}
        self.assertEqual(validate_state(state(entities=('cube', 'bin')), 2, descriptor), [])

    def test_each_violation_is_reported(self):
        cases = {
            'missing key': (lambda s: s.pop('support_contacts'), 'missing support_contacts'),
            'wrong shape': (lambda s: s['bodies']['cube'].update(position=torch.zeros(2, 2)), 'bodies.cube.position has shape'),
            'not finite': (lambda s: s['gripper']['position'].fill_(float('nan')), 'gripper.position is not finite'),
            'aperture range': (lambda s: s['gripper']['aperture_fraction'].fill_(2.), 'aperture_fraction leaves [0, 1]'),
            'contact dtype': (lambda s: s['finger_contacts']['cube'].update(left=torch.zeros(2)), 'finger_contacts.cube.left has dtype'),
            'pair key': (lambda s: s['contacts'].update(cube=torch.zeros(2, dtype=torch.bool)), 'is not an entity pair'),
            'robot field': (lambda s: s['robot'].pop('arm_joint_velocity'), 'robot is missing arm_joint_velocity'),
            'robot shape': (lambda s: s['robot'].update(arm_joint_position=torch.zeros(2)), 'robot.arm_joint_position has shape'),
        }
        for label, (edit, expected) in cases.items():
            value = state(); edit(value)
            with self.subTest(label):
                self.assertTrue(any(expected in p for p in validate_state(value, 2)), validate_state(value, 2))

    def test_registry_entities_must_match_the_bodies(self):
        problems = validate_state(state(), 2, {'entities': {'cube': {}, 'bin': {}}})
        self.assertTrue(any('are not the registry entities' in p for p in problems))

    def test_moving_links_of_registry_joints_may_be_bodies(self):
        value = state(entities=('cube', 'bin'))
        value['bodies']['bin_lid'] = value['bodies']['bin']
        value['joints'] = {'bin_hinge': torch.zeros(2)}
        joint = {'bin_hinge': {'body_name': 'bin_lid'}}
        descriptor = {'entities': {'cube': {'sites': {}}, 'bin': {'sites': {'bin_region': {}}, 'joints': joint}}}
        self.assertEqual(validate_state(value, 2, descriptor), [])
        value['bodies']['stray'] = value['bodies']['bin']
        self.assertTrue(any('are not the registry entities' in p for p in validate_state(value, 2, descriptor)))


class TaskpackCheckTests(unittest.TestCase):
    def test_a_shipped_taskpack_passes_and_damage_is_reported(self):
        import json, shutil, tempfile
        sys.path.insert(0, str(ROOT/'tools'))
        from check_environment import check_taskpack
        pack = ROOT/'taskpacks/stack_two_cubes'
        self.assertEqual(check_taskpack(pack)[0], [])
        with tempfile.TemporaryDirectory() as folder:
            copy = Path(folder)/pack.name
            shutil.copytree(pack, copy)
            (copy/'inputs/initial_states/test.json').unlink()
            pool = copy/'inputs/initial_states/validation.json'
            value = json.loads(pool.read_text()); value['rows'] = value['rows'][:10]
            pool.write_text(json.dumps(value))
            problems = check_taskpack(copy)[0]
        self.assertIn('missing inputs/initial_states/test.json', problems)
        self.assertTrue(any('validation.json has 10 states' in p for p in problems), problems)

if __name__ == '__main__':
    unittest.main()
