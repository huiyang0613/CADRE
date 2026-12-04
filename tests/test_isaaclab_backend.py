"""Official Isaac Lab adapter: reset sampling semantics and frozen state-pool contracts (CPU only)."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'runtime/source'))
from cadre_isaaclab.scene import cube_pairs, sample_poses
from cadre_isaaclab import initial_states, reset_curriculum


OFFICIAL_RANGE = {'x': (0.4, 0.6), 'y': (-0.10, 0.10), 'z': (0.0203, 0.0203), 'yaw': (-1.0, 1, 0)}


def row(kind, seed, offset=0.):
    state = {'robot': {'joint_pos': [0.] * 9, 'joint_vel': [0.] * 9},
             'objects': {c: [0.5 + offset, 0., .02, 1., 0., 0., 0.] + [0.] * 6 for c in ('cube_1', 'cube_2', 'cube_3')}}
    return {'id': f'{kind}_seed_{seed}', 'seed': seed, 'state': state, 'state_sha256': initial_states.digest(state)}


class OfficialSampling(unittest.TestCase):
    def test_ranges_order_and_separation_follow_the_official_sampler(self):
        generator = torch.Generator().manual_seed(0)
        poses = sample_poses(512, 3, .1, OFFICIAL_RANGE, 5000, generator, 'cpu')
        self.assertEqual(tuple(poses.shape), (512, 3, 6))
        self.assertTrue(bool(((poses[..., 0] >= .4) & (poses[..., 0] <= .6)).all()))
        self.assertTrue(bool(((poses[..., 1] >= -.1) & (poses[..., 1] <= .1)).all()))
        self.assertTrue(bool((poses[..., 2] == .0203).all()))
        # The malformed official yaw tuple (-1.0, 1, 0) reads as (-1, 1).
        self.assertTrue(bool(((poses[..., 5] >= -1) & (poses[..., 5] <= 1)).all()))
        self.assertTrue(bool((poses[..., 3:5] == 0).all()))
        for i in range(3):
            for j in range(i):
                self.assertTrue(bool(((poses[:, i, :3] - poses[:, j, :3]).norm(dim=-1) > .1).all()))

    def test_the_last_allowed_try_is_accepted(self):
        # Two objects cannot be 1 m apart in a 0.2 m box: the official sampler keeps its last try.
        poses = sample_poses(8, 2, 1., OFFICIAL_RANGE, 3, torch.Generator().manual_seed(1), 'cpu')
        self.assertTrue(bool(torch.isfinite(poses).all()))
        self.assertTrue(bool(((poses[:, 1, :3] - poses[:, 0, :3]).norm(dim=-1) < 1.).all()))

    def test_seeded_generators_reproduce_and_differ(self):
        a = sample_poses(4, 3, .1, OFFICIAL_RANGE, 5000, torch.Generator().manual_seed(7), 'cpu')
        b = sample_poses(4, 3, .1, OFFICIAL_RANGE, 5000, torch.Generator().manual_seed(7), 'cpu')
        c = sample_poses(4, 3, .1, OFFICIAL_RANGE, 5000, torch.Generator().manual_seed(8), 'cpu')
        self.assertTrue(torch.equal(a, b))
        self.assertFalse(torch.equal(a, c))

    def test_pair_sensors_cover_every_lower_upper_pair_once(self):
        self.assertEqual(cube_pairs(), [('cube_2', 'cube_1'), ('cube_3', 'cube_1'), ('cube_3', 'cube_2')])


class StateContracts(unittest.TestCase):
    def setUp(self):
        self.folder = Path(tempfile.mkdtemp())
        self.contract = self.folder/'environment_contract.json'
        self.contract.write_text('{}\n')
        import hashlib
        contract_sha = hashlib.sha256(self.contract.read_bytes()).hexdigest()
        self.pools = {}
        for kind, seeds in (('validation', initial_states.VALIDATION_SEEDS), ('test', initial_states.TEST_SEEDS)):
            value = {'schema': initial_states.SCHEMA, 'task_id': 'Isaac-Stack-Cube-Franka-v0', 'kind': kind,
                     'environment_contract_sha256': contract_sha,
                     'rows': [row(kind, seed, offset=seed * 1e-9) for seed in seeds]}
            path = self.folder/f'{kind}.json'
            path.write_text(json.dumps(value))
            self.pools[kind] = (path, value)

    def cfg(self):
        return {'tasks': ['Isaac-Stack-Cube-Franka-v0'], 'eval_episodes': 50,
                'isaaclab': {'environment_contract': str(self.contract)},
                'initial_states': {'training': {'sampler': initial_states.SAMPLER, 'seed_range': list(initial_states.TRAIN_SEEDS)},
                                   'pools': {k: {'path': str(p), 'sha256': initial_states.digest(v), 'count': len(v['rows'])}
                                             for k, (p, v) in self.pools.items()},
                                   'evaluation_coverage': initial_states.ORDERED}}

    def test_declared_pools_validate(self):
        initial_states.validate(self.cfg())

    def test_training_sampler_and_leakage_are_rejected(self):
        cfg = self.cfg()
        cfg['initial_states']['training'] = {'sampler': 'demonstrations', 'seed_range': [0, 1]}
        with self.assertRaises(ValueError):
            initial_states.validate(cfg)
        path, value = self.pools['test']
        leaked = copy.deepcopy(value)
        leaked['rows'][0] = copy.deepcopy(self.pools['validation'][1]['rows'][0])
        path.write_text(json.dumps(leaked))
        cfg = self.cfg()
        with self.assertRaises(ValueError):
            initial_states.validate(cfg)

    def test_reset_bank_partition_and_levels(self):
        rows = []
        for split, seeds in (('train', range(100, 110)), ('heldout', initial_states.VALIDATION_SEEDS[:10])):
            for level, distance in (('near', .07), ('middle', .15), ('far', .3)):
                for seed in seeds:
                    entry = row(split, seed)
                    entry.update(id=f'{split}_{level}_seed_{seed}', level=level, split=split, distance_m=distance)
                    rows.append(entry)
        import hashlib
        bank = {'schema': initial_states.SCHEMA, 'task_id': 'Isaac-Stack-Cube-Franka-v0', 'kind': 'reset_bank',
                'generator': {'demonstrations_used': False},
                'validation_pool_sha256': hashlib.sha256(self.pools['validation'][0].read_bytes()).hexdigest(), 'rows': rows}
        path = self.folder/'reset_bank.json'
        path.write_text(json.dumps(bank))
        cfg = self.cfg()
        cfg['curriculum'] = {'reset': {'mode': reset_curriculum.STATE_BANK, 'original_fraction': .3, 'bank': str(path),
            'bank_hash': initial_states.digest(bank), 'levels': [{'id': 'near', 'distance_m': [.05, .1]},
            {'id': 'middle', 'distance_m': [.1, .2]}, {'id': 'far', 'distance_m': [.2, .35]}, {'id': 'original', 'distance_m': None}]}}
        reset_curriculum.validate(cfg)
        bank['rows'][0]['distance_m'] = .5
        path.write_text(json.dumps(bank))
        cfg['curriculum']['reset']['bank_hash'] = initial_states.digest(bank)
        with self.assertRaises(ValueError):
            reset_curriculum.validate(cfg)


if __name__ == '__main__':
    unittest.main()
