"""Prior-course completion states: recorded on first hold, sampled as starts, frozen once as an evaluation pool."""
from pathlib import Path
import sys
import tempfile
import types
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'runtime/source'))
from cadre.framework import entry_states as entry

OPTIONS = {'policy_id': entry.POLICY, 'fraction': .5, 'capacity': 8, 'evaluation_states': 2}


class Module:
    @staticmethod
    def capture(group, ids):
        return {'joint_pos': group.q[ids].clone()}


def manager():
    m = entry.EntryStates.__new__(entry.EntryStates)
    m.options, m.module, m.caches, m.reached = OPTIONS, Module, {}, {}
    return m


def session(reached, steps, index=1):
    return types.SimpleNamespace(current_reached=torch.tensor(reached), steps=torch.tensor(steps), extra_programs=['a', 'b'],
                                 fixed_goals=0, course_ids=['a', 'b', 'full_task'], course_index=index)


class EntryStateTests(unittest.TestCase):
    def test_options_are_validated(self):
        self.assertIsNone(entry.options({'curriculum': {}}))
        self.assertEqual(entry.options({'curriculum': {'entry_states': OPTIONS}}), OPTIONS)
        with self.assertRaises(ValueError):
            entry.options({'curriculum': {'entry_states': {**OPTIONS, 'fraction': 1.}}})

    def test_only_the_first_hold_in_an_episode_is_recorded(self):
        m, group = manager(), types.SimpleNamespace(q=torch.arange(3.)[:, None])
        group.reward = session([[True, False], [False, False], [True, True]], [5, 5, 5]); m.observe(group)
        self.assertEqual(m.caches[0].size, 2)
        self.assertEqual(m.caches[1].size, 1)
        group.reward = session([[True, False], [True, False], [True, True]], [6, 6, 1]); m.observe(group)
        # World 0 still holds (no new record); world 1 reached now; world 2 restarted and reached again.
        self.assertEqual(m.caches[0].size, 4)
        self.assertEqual(m.caches[0].take(torch.arange(4))['joint_pos'].flatten().tolist(), [0., 2., 1., 2.])

    def test_the_pool_is_frozen_once_before_the_course_is_evaluated(self):
        m, group = manager(), types.SimpleNamespace(q=torch.arange(4.)[:, None])
        group.reward = session([[True, False]] * 4, [3] * 4); m.observe(group)
        coordinator = types.SimpleNamespace(courses=['a', 'b', 'full_task'],
                                            state={'course_index': 1, 'last_review_update': 200, 'course_started_update': 200})
        with tempfile.TemporaryDirectory() as temp:
            pool = m.freeze_if_due(coordinator, temp, 300)
            self.assertEqual((pool['count'], pool['from_course']), (2, 'a'))
            self.assertEqual(len(entry.load_pool(pool, 'cpu')['joint_pos']), 2)
            self.assertIsNone(m.freeze_if_due(coordinator, temp, 400))
            coordinator.state.update(entry_pools={}, last_review_update=300)
            self.assertIsNone(m.freeze_if_due(coordinator, temp, 400))


if __name__ == '__main__':
    unittest.main()
