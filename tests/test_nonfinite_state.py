"""A non-finite simulator state names its fields and environments before the transition is refused."""
from pathlib import Path
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'runtime/source'))
from cadre.framework.train import floating_fields, nonfinite_report


def snapshot():
    return {'bodies': {'cube': {'position': torch.zeros(3, 3), 'rotation': torch.eye(3).repeat(3, 1, 1)}},
            'gripper': {'aperture_fraction': torch.ones(3)},
            'finger_contacts': {'cube': {'left': torch.zeros(3, dtype=torch.bool), 'left_force': torch.zeros(3, 3)}},
            'support_contacts': {('cube', 'table'): torch.zeros(3, dtype=torch.bool)}}


class NonfiniteStateTests(unittest.TestCase):
    def test_every_floating_per_environment_field_is_checked(self):
        names = [name for name, _ in floating_fields(snapshot(), 3)]
        self.assertEqual(names, ['bodies/cube/position', 'bodies/cube/rotation', 'gripper/aperture_fraction',
                                 'finger_contacts/cube/left_force'])

    def test_the_report_names_fields_environments_and_values(self):
        state = snapshot()
        state['bodies']['cube']['rotation'][2, 0, 0] = float('nan')
        state['gripper']['aperture_fraction'][2] = float('inf')
        fields = list(floating_fields(state, 3))
        finite = torch.stack([torch.isfinite(v).reshape(3, -1).all(-1) for _, v in fields]).all(0)
        self.assertEqual(finite.tolist(), [True, True, False])
        report = nonfinite_report(fields, finite, 3)
        self.assertIn("['bodies/cube/rotation', 'gripper/aperture_fraction']", report)
        self.assertIn('1 environments [2]', report)
        self.assertIn("'gripper/aperture_fraction': inf", report)


if __name__ == '__main__':
    unittest.main()
