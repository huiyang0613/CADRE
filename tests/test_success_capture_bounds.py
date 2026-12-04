"""Bounded success capture and representative success videos."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'runtime/source'))
from cadre.framework.success_archive import SuccessArchive
from cadre.framework.video_archive import is_original_start, validate_options

VIDEO = {'video': 'representative_async_v1', 'representatives_per_task': 3}


class OptionTests(unittest.TestCase):
    def test_options(self):
        validate_options({'enabled': True, 'selection': 'all', **VIDEO})
        validate_options({'enabled': True, 'selection': 'bounded_v1', 'training_per_window': 10, **VIDEO})
        validate_options({'enabled': True, 'selection': 'all', 'video': 'recorded_states_at_evaluation'})
        cases = {
            'between 1 and 1000': {'enabled': True, 'selection': 'bounded_v1', **VIDEO},
            'bounded_v1': {'enabled': True, 'selection': 'some', **VIDEO},
            'per-task limit': {'enabled': True, 'selection': 'all', 'training_per_window': 10, **VIDEO},
        }
        for message, options in cases.items():
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                validate_options(options)

    def test_original_start_cohorts(self):
        for value in ('original_seed_42_world_3', 'official_init_7', 'validation_state_3', None):
            self.assertTrue(is_original_start(value))
        for value in ('near/heldout/official_init_40/sample_1', 'middle/train/demo_3/frame_20'):
            self.assertFalse(is_original_start(value))


class Ring:
    def __init__(self, hits):
        self.hits, self.saved = hits, [False]*8

    def step(self, *args):
        return self.hits.pop(0)


class BoundedTrainingTests(unittest.TestCase):
    def archive(self, mode, hits):
        archive = object.__new__(SuccessArchive)
        group = SimpleNamespace(num_envs=8)
        archive.runtime = SimpleNamespace(groups=[group], cfg={'eval_every': 10})
        archive.mode, archive.rings, archive.committed = mode, [Ring(hits)], []
        archive.limit = 3 if mode == 'training' else None
        archive.window, archive.window_count, archive.skipped = None, 0, 0
        archive.commit = lambda gi, ei, update: archive.committed.append((update, ei))
        return archive

    def observe(self, archive, update):
        import cadre.framework.success_archive as module
        original = module.physical_state
        module.physical_state = lambda group: (None, None)
        try:
            n = 8
            result = {'success': torch.zeros(n, dtype=torch.bool), 'states': [None], 'terminal_observations': torch.zeros(n, 1),
                      'info': [None], 'terminated': torch.zeros(n, dtype=torch.bool), 'truncated': torch.zeros(n, dtype=torch.bool)}
            return archive.observe(result, torch.zeros(n, 7), update)
        finally:
            module.physical_state = original

    def test_training_successes_are_capped_per_evaluation_window(self):
        archive = self.archive('training', [[0, 1], [2, 3], [4], [5, 6]])
        self.assertEqual(self.observe(archive, 1), 2)
        self.assertEqual(self.observe(archive, 2), 1)   # window 0 reaches its cap of 3
        self.assertEqual(self.observe(archive, 3), 0)
        self.assertEqual(self.observe(archive, 11), 2)  # a new window starts at update 11
        self.assertEqual(archive.committed, [(1, 0), (1, 1), (2, 2), (11, 5), (11, 6)])
        self.assertEqual(archive.skipped, 2)
        self.assertTrue(all(archive.rings[0].saved[i] for i in range(7)))

    def test_evaluation_keeps_every_success(self):
        archive = self.archive('evaluation', [[0, 1, 2, 3, 4]])
        self.assertEqual(self.observe(archive, 1), 5)


if __name__ == '__main__':
    unittest.main()
