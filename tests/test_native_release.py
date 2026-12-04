"""Released-and-at-rest success: the LIBERO goal holds only after the gripper lets go and the object settles."""
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'runtime/source'))
from cadre_libero.native import released, validate_release_requirement

REQUIREMENT = {"policy_id": "released_settled_v1", "subject": "bowl", "min_aperture_fraction": .8,
               "require_no_finger_contact": True, "max_subject_speed": .05}


def state(aperture, left, right, speed):
    n = len(aperture)
    velocity = torch.zeros(n, 3)
    velocity[:, 0] = torch.tensor(speed)
    return {"gripper": {"aperture_fraction": torch.tensor(aperture)},
            "finger_contacts": {"bowl": {"left": torch.tensor(left), "right": torch.tensor(right)}},
            "bodies": {"bowl": {"velocity": velocity}}}


class ReleaseRequirementTests(unittest.TestCase):
    def test_each_condition_is_required(self):
        value = state(aperture=[.9, .7, .9, .9, .9],
                      left=[False, False, True, False, False],
                      right=[False, False, False, True, False],
                      speed=[.01, .01, .01, .01, .2])
        self.assertEqual(released(value, REQUIREMENT).tolist(), [True, False, False, False, False])

    def test_thresholds_are_inclusive(self):
        value = state(aperture=[.8], left=[False], right=[False], speed=[.05])
        self.assertTrue(bool(released(value, REQUIREMENT)[0]))

    def test_requirement_fields_are_validated(self):
        definition = {"terms": [{"subject": "bowl"}], "release_requirement": dict(REQUIREMENT)}
        validate_release_requirement(definition)
        validate_release_requirement({"terms": [{"subject": "bowl"}]})
        for change in ({"subject": "plate"}, {"policy_id": "other"}, {"min_aperture_fraction": 0},
                       {"max_subject_speed": float("nan")}, {"require_no_finger_contact": False}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_release_requirement({"terms": [{"subject": "bowl"}],
                                              "release_requirement": {**REQUIREMENT, **change}})
        missing = dict(REQUIREMENT)
        del missing["max_subject_speed"]
        with self.assertRaises(ValueError):
            validate_release_requirement({"terms": [{"subject": "bowl"}], "release_requirement": missing})


if __name__ == '__main__':
    unittest.main()
