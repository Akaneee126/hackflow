import math
import unittest

from hackflow import kinematics
from hackflow.arm import CartesianArm, JointArm

G = kinematics.A6


class TestKinematics(unittest.TestCase):
    def test_fk_ik_roundtrip(self):
        for target in [(200, 0, 60), (150, 120, 40), (80, -140, 120), (250, 60, 30)]:
            q = kinematics.inverse(*target, G)
            p = kinematics.forward(q, G)
            for got, want in zip(p, target):
                self.assertAlmostEqual(got, want, delta=1e-6)

    def test_zero_pose_and_offset(self):
        self.assertEqual(kinematics.forward([0]*4), (256.5, -28.5, 265.0))

    def test_roll_preserves_tcp(self):
        q = kinematics.inverse(180, 40, 50, G)
        self.assertAlmostEqual(q[3], math.pi/2)
        self.assertEqual(kinematics.forward(q), kinematics.forward(q[:3]+[0]))
        with self.assertRaises(ValueError):
            kinematics.inverse(180, 40, 50, roll=3.0)

    def test_unreachable_rejected(self):
        with self.assertRaises(ValueError):
            kinematics.inverse(1000, 0, 0, G)
        # Inside the lateral offset radius.
        with self.assertRaises(ValueError):
            kinematics.inverse(5, 0, 20, G)


class RecordingJointArm(JointArm):
    def __init__(self):
        self.calls = []

    def set_joints(self, joints_rad, gripper, speed_cap=0.0):
        self.calls.append(("set_joints", tuple(joints_rad), gripper, speed_cap))

    def home(self):
        self.calls.append(("home",))

    def stop(self):
        self.calls.append(("stop",))


class TestCartesianArm(unittest.TestCase):
    def test_cartesian_move_sends_joint_command(self):
        joint = RecordingJointArm()
        CartesianArm(joint, G).move_to(200, 0, 60, speed=100)
        name, joints, _, _ = joint.calls[-1]
        self.assertEqual(name, "set_joints")
        for got, want in zip(joints, kinematics.inverse(200, 0, 60, G)):
            self.assertAlmostEqual(got, want, places=5)

    def test_grip_and_home(self):
        joint = RecordingJointArm()
        arm = CartesianArm(joint, G)
        arm.grip(True)
        self.assertEqual(joint.calls[-1][2], 1.0)
        arm.home()
        self.assertEqual(joint.calls[-1], ("home",))

    def test_unreachable_target_sends_nothing(self):
        joint = RecordingJointArm()
        with self.assertRaises(ValueError):
            CartesianArm(joint, G).move_to(9999, 0, 0, 100)
        self.assertEqual(joint.calls, [])


if __name__ == "__main__":
    unittest.main()
