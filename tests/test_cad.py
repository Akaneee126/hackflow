import unittest

import numpy as np

from sim.cad_arm import CadArm


class CadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.arm = CadArm()

    def test_shared_fk_ik_against_mjcf(self):
        import mujoco as mj
        from hackflow import kinematics as k
        m = self.arm.model
        d = mj.MjData(m)
        low, high = np.array(k.A6.limits).T
        samples = np.random.default_rng(42).uniform(low, high, (256, 4))
        for q in (low, high, np.zeros(4), *samples):
            d.qpos[self.arm.index] = q
            mj.mj_forward(m, d)
            tcp = d.site("tcp_site")
            xyz = tcp.xpos * 1000
            np.testing.assert_allclose(k.forward(q), xyz, atol=1e-8)
            np.testing.assert_allclose(k.orientation(q), tcp.xmat.reshape(3, 3), atol=1e-10)
            result = k.inverse(*xyz, roll=q[3], seed=q)
            np.testing.assert_allclose(result, q, atol=1e-8)

    def test_cartesian_driver_and_cad_choose_same_branch(self):
        from unittest.mock import Mock
        from hackflow.arm import CartesianArm
        driver = Mock()
        adapter = CartesianArm(driver)
        cad = CadArm()
        for pos in [(250,80,100), (250,-80,100), (300,0,100)]:
            cad.data.qpos[cad.index] = adapter.joints
            expected = cad.plan(pos)
            adapter.move_to(*pos, speed=50)
            np.testing.assert_allclose(driver.set_joints.call_args.args[0], expected)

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
