"""Declared Isaac initial states, evaluation pools and the demonstration-free state bank."""
import copy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'runtime/source'))
from cadre.framework.backends.isaac import training_rows, validate_initial_states
from cadre.framework.config import digest
from cadre_libero import initial_states, reset_curriculum

TASK = 'suite/task'
LEVELS = [{'id': 'near', 'distance_m': [.05, .1]}, {'id': 'middle', 'distance_m': [.1, .2]},
          {'id': 'far', 'distance_m': [.2, .35]}, {'id': 'original', 'distance_m': None}]


def states(kind, count, **extra):
    rows = [{'id': f'{kind}_{i}', 'robot_joint_position': [0.]*9, 'objects': {}} for i in range(count)]
    return {'schema': initial_states.SETTLED, 'task_id': TASK, 'robot_joint_names': [], 'assets': {}, 'rows': rows, **extra}


def bank(**partition):
    rows = [{'id': f'{level["id"]}/{split}/{init}/{sample}', 'init_index': init, 'sample': sample, 'split': split,
             'level': level['id'], 'distance_m': level['distance_m'][0], 'robot_joint_position': [0.]*9, 'objects': {}}
            for level in LEVELS[:-1] for split, inits in (('train', range(8)), ('heldout', range(8, 10)))
            for init in inits for sample in range(5)]
    return states('bank', 0, generator={'demonstrations_used': False}, levels=LEVELS[:-1],
                  partition={'train_init_fraction': .8, 'training_inits': list(range(8)), 'heldout_inits': [8, 9], **partition}) | {'rows': rows}


class DeclarationTests(unittest.TestCase):
    def config(self, **top):
        return {'tasks': [TASK], 'eval_episodes': 50, **top, 'initial_states': {
            'official': {'path': 'o.json', 'sha256': 'o', 'train_fraction': .8},
            'pools': {'validation': {'path': 'v.json', 'sha256': 'v', 'count': 50},
                      'test': {'path': 't.json', 'sha256': 't', 'count': 4096}},
            'evaluation_coverage': 'ordered_v1'}}

    def test_declarations(self):
        validate_initial_states(self.config())
        validate_initial_states({**self.config(), 'evaluation_pool': 'test', 'eval_episodes': 4096})
        validate_initial_states({'tasks': [TASK], 'eval_episodes': 10})
        def changed(edit):
            cfg = self.config(); edit(cfg); return cfg
        cases = {
            'exactly once': changed(lambda c: c.update(eval_episodes=10)),
            'validation and test': changed(lambda c: c['initial_states']['pools'].pop('test')),
            'exactly 4096 states': changed(lambda c: c['initial_states']['pools']['test'].update(count=200)),
            'Unknown evaluation pool': changed(lambda c: c.update(evaluation_pool='train')),
            'Unknown evaluation coverage': changed(lambda c: c['initial_states'].update(evaluation_coverage='random')),
            'training fraction': changed(lambda c: c['initial_states']['official'].update(train_fraction=1)),
        }
        for message, cfg in cases.items():
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                validate_initial_states(cfg)
        with self.assertRaisesRegex(ValueError, 'requires declared initial states'):
            validate_initial_states({'tasks': [TASK], 'eval_episodes': 10, 'evaluation_pool': 'test'})

    def test_training_partition_matches_the_mujoco_split(self):
        options = {'official': {'train_fraction': .8}}
        self.assertEqual(training_rows(options, 50), 40)
        self.assertEqual(training_rows(options, 10), 8)


class BankFiles(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def config(self, value, official=None):
        official = official or states('official', 10)
        for name, item in (('bank', value), ('official', official)):
            (self.root/f'{name}.json').write_text(json.dumps(item))
        return {'tasks': [TASK], 'eval_episodes': 4, 'seed': 0,
                'initial_states': {'official': {'path': str(self.root/'official.json'), 'sha256': digest(official), 'train_fraction': .8}},
                'curriculum': {'reset': {'mode': reset_curriculum.STATE_BANK, 'bank': str(self.root/'bank.json'),
                                         'bank_hash': digest(value), 'original_fraction': .3, 'levels': copy.deepcopy(LEVELS)}}}


class StateBankTests(BankFiles):
    def test_valid_and_invalid_banks(self):
        reset_curriculum.validate(self.config(bank()))
        def changed(edit):
            value = bank(); edit(value); return value
        cases = {
            'partition differs': changed(lambda b: b['partition'].update(training_inits=list(range(9)))),
            'used demonstrations': changed(lambda b: b['generator'].update(demonstrations_used=True)),
            'outside configured level': changed(lambda b: b['rows'][0].update(distance_m=.3)),
        }
        for message, value in cases.items():
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                reset_curriculum.validate(self.config(value))
        value = bank(); value['rows'] = [r for r in value['rows'] if not (r['split'] == 'heldout' and r['level'] == 'far')]
        with self.assertRaisesRegex(ValueError, 'insufficient'):
            reset_curriculum.validate(self.config(value))
        with self.assertRaisesRegex(ValueError, 'changed'):
            cfg = self.config(bank()); cfg['curriculum']['reset']['bank_hash'] = 'x'
            reset_curriculum.validate(cfg)


class FakeWriter:
    def __init__(self, group, value):
        self.ids = [r['id'] for r in value['rows']]
        self.writes = []

    def __len__(self):
        return len(self.ids)

    def write(self, env_ids, rows):
        self.writes.append((env_ids.tolist(), rows.tolist()))


class ResetSelectionTests(BankFiles):
    def group(self, cfg, n=8):
        group = SimpleNamespace(device='cpu', seed=0, num_envs=n)
        with mock.patch.object(initial_states, 'StateWriter', FakeWriter):
            group.initial_states = initial_states.DeclaredStates(group, cfg)
            made = reset_curriculum.make(group, cfg)
        return group, made

    def test_training_draws_official_training_states_then_bank_rows(self):
        cfg = self.config(bank())
        group, made = self.group(cfg)
        self.assertIsInstance(made, reset_curriculum.StateBankReset)
        ids = torch.arange(8)
        group.initial_states.reset(ids)
        (worlds, rows), = group.initial_states.writer.writes
        self.assertEqual(worlds, list(range(8)))
        self.assertTrue(all(0 <= r < 8 for r in rows))  # official states 0..7 of 10
        made.reset(ids)
        written = made.writer.writes[-1]
        near_train = {i for i, r in enumerate(made.rows) if r['level'] == 'near' and r['split'] == 'train'}
        self.assertTrue(set(written[1]) <= near_train)
        self.assertEqual(int(made.counts[0] + made.counts[-1]), 8)
        world = written[0][0]
        self.assertEqual(made.initial_id(world), made.rows[written[1][0]]['id'])

    def test_evaluation_is_ordered_and_keeps_the_original_cohort(self):
        validation = states('validation', 4)
        (self.root/'validation.json').write_text(json.dumps(validation))
        cfg = self.config(bank())
        cfg.update(runtime_mode='evaluation')
        cfg['initial_states'].update(pools={'validation': {'path': str(self.root/'validation.json'),
                                                           'sha256': digest(validation), 'count': 4}})
        group, made = self.group(cfg)
        ids = torch.arange(8)
        group.initial_states.reset(ids)
        self.assertEqual(group.initial_states.writer.writes[-1], (list(range(8)), [0, 1, 2, 3, 0, 1, 2, 3]))
        made.reset(ids)
        heldout = [i for i, r in enumerate(made.rows) if r['level'] == 'near' and r['split'] == 'heldout']
        self.assertEqual(made.writer.writes[-1], ([0, 1, 2, 3], heldout[:4]))
        self.assertEqual(made.initial_id(5), 'validation_1')
        made.level = 3
        before = len(made.writer.writes)
        made.reset(ids)
        self.assertEqual(len(made.writer.writes), before)


if __name__ == '__main__':
    unittest.main()
