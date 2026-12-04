"""A learner that dies of a GPU or simulator failure resumes from its checkpoint a bounded number of times."""
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tools'))
sys.path.insert(0, str(ROOT/'runtime/source'))
import launch_training as launch
import lifecycle_repair as lifecycle
from cadre.framework import gpu_guard


class TransientResumeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.run = Path(self.tmp.name)/'run'
        target = self.run/'runtime/source/cadre/framework'
        target.mkdir(parents=True)
        shutil.copy(ROOT/'runtime/source/cadre/framework/gpu_guard.py', target/'gpu_guard.py')
        launch.write(self.run/'status.json', {'status': 'training', 'last_logged_update': 1700})
        launch.write(self.run/'launch.json', {'started_at': time.time() - 5})
        (self.run/'latest.pt').write_bytes(b'saved learning state')
        self.log = self.run/'launcher.log'

    def resume(self, text, revision=None):
        self.log.write_text(text)
        with patch.object(launch.time, 'sleep'), patch.object(gpu_guard, 'wait_for_room'), \
             patch('subprocess.run', side_effect=OSError):
            return launch.resume_after_transient_failure(self.run, {'device': 'cuda:0'}, self.log, revision)

    def test_simulator_failures_resume_at_most_three_times_per_checkpoint(self):
        failure = "RuntimeError: PhysX reported invalid interactions: PhysX Internal CUDA error"
        self.assertEqual([self.resume(failure) for _ in range(4)], [True, True, True, False])
        launch.write(self.run/'status.json', {'status': 'training', 'last_logged_update': 1800})
        self.assertTrue(self.resume(failure))

    def test_other_failures_and_revisions_are_kept_for_inspection(self):
        self.assertFalse(self.resume('ValueError: Evaluation reward changed without a recorded activation'))
        self.assertFalse(self.resume('torch.OutOfMemoryError: CUDA out of memory', revision=self.run/'method_revisions/r'))

    def test_failure_records_of_earlier_processes_are_ignored(self):
        old = self.run/'failed_train_rank_0.json'
        old.write_text('"Failed to get DOF velocities from backend"')
        past = time.time() - 3600
        os.utime(old, (past, past))
        self.assertFalse(self.resume('ValueError: unrelated'))
        old.touch()
        self.assertTrue(self.resume('ValueError: unrelated'))

    def test_simulator_start_and_non_finite_state_signatures(self):
        for text in ("AttributeError: 'NoneType' object has no attribute 'create_articulation_view'",
                     'FloatingPointError: Non-finite simulator state; refuse to train corrupted transitions'):
            with self.subTest(text=text):
                self.assertTrue(gpu_guard.is_transient(text.lower()))

    def test_an_early_stop_is_a_terminal_state_for_the_monitor(self):
        self.assertIn('completed_early_stop', lifecycle.TERMINAL)


if __name__ == '__main__':
    unittest.main()
