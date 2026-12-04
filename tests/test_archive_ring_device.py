"""The success-archive episode ring may live in host memory; it records the same episode."""
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'runtime/source'))
from cadre.framework.success_archive import EpisodeRing
from cadre.framework.video_archive import validate_options


def run(device):
    n = 3
    state = {'bodies': {'bowl': {'position': torch.zeros(n, 3)}}}
    ring = EpisodeRing(5, state, torch.zeros(n, 4), torch.zeros(n, 2), device=device)
    for t in range(1, 4):
        s = {'bodies': {'bowl': {'position': torch.full((n, 3), float(t))}}}
        ring.step(s, torch.full((n, 4), float(t)), torch.full((n, 2), float(t)), {'r': torch.full((n,), float(t))},
                  torch.zeros(n, 7), torch.tensor([False, t == 3, False]), torch.zeros(n, dtype=torch.bool),
                  torch.zeros(n, dtype=torch.bool), update=t, policy_update=t, active=[True] * n)
    ring.reset([0], state, torch.zeros(n, 4), torch.zeros(n, 2), [False])
    return ring, ring.extract(1)


class RingDeviceTests(unittest.TestCase):
    def test_a_host_ring_records_the_same_episode(self):
        gpu_like, expected = run(None)
        host, episode = run('cpu')
        self.assertEqual(host.tensors['states'].device.type, 'cpu')
        self.assertEqual(set(episode), set(expected))
        for key in expected:
            self.assertTrue(torch.equal(episode[key], expected[key]), key)

    def test_only_cpu_is_accepted(self):
        base = {'enabled': True, 'selection': 'all', 'video': 'recorded_states_at_evaluation'}
        validate_options({**base, 'ring_device': 'cpu'})
        with self.assertRaises(ValueError):
            validate_options({**base, 'ring_device': 'cuda:1'})


if __name__ == '__main__':
    unittest.main()
