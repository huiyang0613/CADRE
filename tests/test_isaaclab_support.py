"""Cube support needs a seat on the lower top face; a side contact is not support."""
import importlib.util
from pathlib import Path
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('support', ROOT/'runtime/source/cadre_isaaclab/support.py')
support = importlib.util.module_from_spec(spec); spec.loader.exec_module(support)

HALF = .0235
CUBE = torch.tensor([[x, y, z] for x in (-HALF, HALF) for y in (-HALF, HALF) for z in (-HALF, HALF)])


def body(x, y, z):
    position = torch.tensor([[x, y, z]])
    return {'position': position, 'rotation': torch.eye(3)[None], 'corners': CUBE[None] + position[:, None]}


def seated(top, base):
    return bool(support.seated(top, base, CUBE)[0])


class SupportSeatTests(unittest.TestCase):
    def test_a_cube_on_the_top_face_is_seated(self):
        self.assertTrue(seated(body(.01, -.01, 2*HALF + .003), body(0, 0, 0)))

    def test_side_contact_overhang_and_hovering_are_not_seated(self):
        self.assertFalse(seated(body(2*HALF, 0, 0), body(0, 0, 0)))
        self.assertFalse(seated(body(HALF + .005, 0, 2*HALF), body(0, 0, 0)))
        self.assertFalse(seated(body(0, 0, 2*HALF + .02), body(0, 0, 0)))


if __name__ == '__main__':
    unittest.main()
