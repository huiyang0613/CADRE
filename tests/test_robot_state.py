"""Programs read the robot's joint state, e.g. to require a static robot, live and from recorded evidence."""
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'runtime/source'))
from cadre.rewards.program import VERSION, Program, validate_program

# The robot is static when every arm joint speed is at most 0.2 rad/s.
STATIC = {'op': 'le', 'args': [{'op': 'amax', 'args': [{'op': 'abs', 'args': [
    {'read': ['state', 'robot', 'arm_joint_velocity']}]}]}, {'const': .2}]}
SPEC = {'version': VERSION, 'definitions': {}, 'memory': {},
        'outputs': {'score': {'op': 'where', 'args': [STATIC, {'const': 1.}, {'const': 0.}]}, 'complete': STATIC}}


def robot(velocity):
    velocity = torch.as_tensor(velocity, dtype=torch.float32)
    return {'arm_joint_position': torch.zeros_like(velocity), 'arm_joint_velocity': velocity,
            'finger_joint_position': torch.zeros(len(velocity), 2), 'finger_joint_velocity': torch.zeros(len(velocity), 2)}


class RobotStateTests(unittest.TestCase):
    def test_a_program_requires_a_static_robot(self):
        validate_program(SPEC)
        velocity = torch.zeros(2, 7); velocity[1, 3] = -.5
        state = {'state': {'gripper': {'aperture_fraction': torch.ones(2)}, 'robot': robot(velocity)}, 'base': {}}
        outputs, _ = Program(SPEC, {'subject': 'cube'}).evaluate(state, torch.ones(2, dtype=torch.bool))
        self.assertEqual(outputs['complete'].tolist(), [True, False])

    def test_recorded_evidence_keeps_the_robot_state(self):
        from cadre.feedback.program import tensor_state
        from cadre.framework.state import portable_state
        velocity = torch.zeros(2, 7); velocity[0, 0] = .3
        recorded = portable_state({'gripper': {'aperture_fraction': torch.ones(2)}, 'robot': robot(velocity)}, 0)
        self.assertEqual(recorded['robot']['arm_joint_velocity'], velocity[0].tolist())
        state = {'state': tensor_state(recorded), 'base': {}}
        outputs, _ = Program(SPEC, {'subject': 'cube'}).evaluate(state, torch.ones(1, dtype=torch.bool))
        self.assertEqual(outputs['complete'].tolist(), [False])


if __name__ == '__main__':
    unittest.main()
