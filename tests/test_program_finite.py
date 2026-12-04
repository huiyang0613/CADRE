"""Every reward program output is finite for every state: division, square root and exp are total."""
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'runtime/source'))
from cadre.rewards.program import DIV_EPSILON, VERSION, Program


def run(score, fields):
    n = len(next(iter(fields.values())))
    spec = {'version': VERSION, 'definitions': {}, 'memory': {}, 'diagnostics': {},
            'outputs': {'score': score, 'complete': {'read': ['base', 'complete']}}}
    context = {'state': {'gripper': {'aperture_fraction': torch.zeros(n)}, 'probe': fields},
               'base': {'score': torch.zeros(n), 'complete': torch.zeros(n, dtype=torch.bool)}}
    outputs, _ = Program(spec, {'subject': 'object'}).evaluate(context, torch.ones(n, dtype=torch.bool))
    return outputs['score']


def read(name):
    return {'read': ['state', 'probe', name]}


def clamp01(e):
    return {'op': 'clamp', 'args': [e, {'const': 0.}, {'const': 1.}]}


class FiniteProgramTests(unittest.TestCase):
    def test_zero_over_zero_is_finite(self):
        # (bottom - z0) / (rim - z0) with a start state exactly at the rim.
        z = torch.tensor([.10, .10, .12])
        rim = torch.tensor([.10, .14, .14])
        ratio = {'op': 'div', 'args': [{'op': 'sub', 'args': [read('z'), {'const': .10}]},
                                       {'op': 'sub', 'args': [read('rim'), {'const': .10}]}]}
        score = run(clamp01(ratio), {'z': z, 'rim': rim})
        self.assertTrue(torch.isfinite(score).all())
        torch.testing.assert_close(score, torch.tensor([0., 0., .5]))

    def test_small_denominators_keep_their_sign(self):
        d = torch.tensor([0., 1e-9, -1e-9, .5])
        quotient = {'op': 'div', 'args': [{'const': 1e-7}, read('d')]}
        score = run(clamp01({'op': 'add', 'args': [{'const': .5}, quotient]}), {'d': d})
        torch.testing.assert_close(score, torch.tensor([.5 + 1e-7/DIV_EPSILON, .5 + 1e-7/DIV_EPSILON,
                                                        .5 - 1e-7/DIV_EPSILON, .5 + 2e-7]))

    def test_sqrt_of_a_rounding_negative_and_large_exp_are_finite(self):
        x = torch.tensor([-1e-9, 4., 200.])
        score = run(clamp01({'op': 'add', 'args': [{'op': 'sqrt', 'args': [read('x')]},
                                                   {'op': 'exp', 'args': [read('x')]}]}), {'x': x})
        self.assertTrue(torch.isfinite(score).all())
        self.assertEqual(score.tolist()[0], 1.)


if __name__ == '__main__':
    unittest.main()
