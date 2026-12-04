"""Programs read pair-keyed contact maps with a two-name list key."""
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'runtime/source'))
from cadre.rewards.program import VERSION, Program, validate_program


def specification(read):
    return {'version': VERSION, 'definitions': {}, 'memory': {},
            'outputs': {'score': {'op': 'where', 'args': [{'read': read}, {'const': 1.}, {'const': 0.}]},
                        'complete': {'read': read}}}


class PairReadTests(unittest.TestCase):
    def state(self):
        on = torch.tensor([True, False])
        return {'state': {'gripper': {'aperture_fraction': torch.zeros(2)},
                          'support_contacts': {('cube_2', 'cube_1'): on, ('cube_1', 'cube_2'): ~on},
                          'contacts': {('cube_1', 'cube_2'): on}}, 'base': {}}

    def test_support_pair_reads_its_directed_entry(self):
        for read, expected in ((['state', 'support_contacts', ['cube_2', 'cube_1']], [True, False]),
                               (['state', 'support_contacts', ['$subject', '$support']], [True, False]),
                               (['state', 'contacts', ['cube_1', 'cube_2']], [True, False])):
            with self.subTest(read=read):
                spec = specification(read)
                validate_program(spec)
                program = Program(spec, {'subject': 'cube_2', 'support': 'cube_1'})
                outputs, _ = program.evaluate(self.state(), torch.ones(2, dtype=torch.bool))
                self.assertEqual(outputs['complete'].tolist(), expected)

    def test_recorded_states_read_absent_pairs_as_no_contact(self):
        from cadre.feedback.program import tensor_state
        recorded = {'gripper': {'aperture_fraction': 0.}, 'support_contacts': [['cube_2', 'cube_1']], 'contacts': []}
        state = {'state': tensor_state(recorded), 'base': {}}
        for read, expected in ((['state', 'support_contacts', ['cube_2', 'cube_1']], [True]),
                               (['state', 'support_contacts', ['cube_3', 'cube_2']], [False]),
                               (['state', 'contacts', ['cube_1', 'cube_2']], [False])):
            with self.subTest(read=read):
                outputs, _ = Program(specification(read), {'subject': 'cube_2'}).evaluate(state, torch.ones(1, dtype=torch.bool))
                self.assertEqual(outputs['complete'].tolist(), expected)
        self.assertNotIn(('cube_3', 'cube_2'), state['state']['support_contacts'])

    def test_live_states_keep_unknown_pairs_an_error(self):
        spec = specification(['state', 'support_contacts', ['cube_3', 'cube_1']])
        with self.assertRaisesRegex(ValueError, 'Unavailable observation'):
            Program(spec, {'subject': 'cube_2'}).evaluate(self.state(), torch.ones(2, dtype=torch.bool))

    def test_pair_keys_only_index_contact_maps(self):
        for read in (['state', 'bodies', ['cube_2', 'cube_1']], ['state', 'support_contacts', ['cube_2']],
                     ['state', 'support_contacts', ['cube_2', 'cube_1', 'cube_3']], ['state', ['a', 'b'], 'x']):
            with self.subTest(read=read), self.assertRaisesRegex(ValueError, 'observation path|input root'):
                validate_program(specification(read))


if __name__ == '__main__':
    unittest.main()
