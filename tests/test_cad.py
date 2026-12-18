import unittest

import numpy as np

from sim.cad_arm import CadArm


class CadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.arm = CadArm()

    def test_zero_geometry(self):
        self.assertEqual(self.arm.model.nmesh, 8)
        np.testing.assert_allclose(self.arm.check(np.zeros(4)), [256.5, -28.5, 265])

    def test_inverse(self):
        for target in ([250, 80, 100], [250, -80, 100], [0, 200, 150]):
            q = self.arm.plan(target)
            np.testing.assert_allclose(self.arm.check(q), target, atol=1e-6)

    def test_unreachable_and_table(self):
        before = self.arm.data.qpos.copy()
        for target, reason in [([500, 0, 100], "outside"), ([0, 0, 130], "outside"),
                               ([300, 0, 20], "table_floor")]:
            with self.assertRaisesRegex(ValueError, reason):
                self.arm.move(target)
        np.testing.assert_array_equal(before, self.arm.data.qpos)

    def test_self_collision(self):
        with self.assertRaisesRegex(ValueError, "forearm_col / shoulder_col"):
            self.arm.check([0, -1.5, -2, 0])

    def test_limits(self):
        for q in ([3, 0, 0, 0], [0, -1.58, 0, 0], [0, 0, 2.1, 0], [0, 0, 0, 3]):
            with self.assertRaisesRegex(ValueError, "joint limit"):
                self.arm.check(q)

    def test_actuator_tracking(self):
        arm = CadArm()
        for target in ([250, 80, 100], [250, -80, 100], [300, 0, 100], [200, 0, 50]):
            arm.move(target)
            actual = arm.data.site("tcp_site").xpos * 1000
            self.assertLess(np.linalg.norm(actual - target), 2)
