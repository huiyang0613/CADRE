"""A seed-retry branch reseeds policy sampling and reset samplers only when it starts from its own continuation."""
import copy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'runtime/source'))
from cadre.framework import stall_reseed
from test_reseed_branches import with_policy
from test_promotion_regression import configured


class StallReseedTests(unittest.TestCase):
    def test_only_a_fresh_reseed_continuation_reseeds_policy_and_reset_samplers(self):
        cfg = with_policy()
        seed = cfg['seed'] + 1000
        # The marker a seed-retry branch writes into its restored learning state (reseed_branches.prepare).
        snapshot = {'update': 600, 'reseed': {'policy_id': stall_reseed.BRANCHES, 'seed': seed, 'update': 600, 'slot': 3}}
        group = SimpleNamespace(reset_generator=torch.Generator().manual_seed(0),
                                reset_curriculum=SimpleNamespace(generator=torch.Generator().manual_seed(0)))
        runtime = SimpleNamespace(groups=[group])
        receipt = stall_reseed.apply(torch, cfg, snapshot, runtime)
        self.assertEqual(receipt['seed'], seed)
        self.assertTrue(torch.equal(torch.rand(3), torch.rand(3, generator=torch.Generator().manual_seed(seed))))
        self.assertTrue(torch.equal(torch.rand(3, generator=group.reset_generator),
                                    torch.rand(3, generator=torch.Generator().manual_seed(seed))))
        self.assertTrue(torch.equal(torch.rand(3, generator=group.reset_curriculum.generator),
                                    torch.rand(3, generator=torch.Generator().manual_seed(seed + 271828))))
        later = {**copy.deepcopy(snapshot), 'update': 700}
        self.assertIsNone(stall_reseed.apply(torch, cfg, later, runtime))
        self.assertIsNone(stall_reseed.apply(torch, configured(), snapshot, runtime))


if __name__ == '__main__':
    unittest.main()
