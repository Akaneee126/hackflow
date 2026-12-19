import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from hackflow.motion import CadCollisionCheck, DT, Limits, MotionController, profile
from hackflow.safety import Safety, SafetyError, Stopped
from hackflow.arm import CartesianArm
from hackflow.kinematics import forward

ZERO = (0.,)*5
LIMITS = Limits((1.,)*5, (4.,)*5, (.05,)*5, (.001,)*5, (.01,)*5, .08, 10.)


class Plant:
    def __init__(self):
        self.q = ZERO
        self.speed = ZERO
        self.stopped = False
        self.commands = []
        self.follow = True

    def set_joints(self, q, grip):
        self.commands.append((*q, grip))
        if self.follow:
            self.q = self.commands[-1]

    def stop(self):
        self.stopped = True

    def validate_target(self, q):
        pass

    def motion_feedback(self):
        return self.q, self.speed


class TestMotion(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.safe = Safety((100,400), (-200,200), (0,300), 100, Path(tmp.name)/"STOP")
        self.plant = Plant()
        self.ctrl = MotionController(self.plant, self.safe, LIMITS, lambda q: None)

    def test_profiles(self):
        for distance in (0., .01, .6):
            goal = (distance, -.5*distance, .3*distance, 0., distance)
            path = np.array([ZERO, ZERO, *profile(ZERO, goal, LIMITS, 100), goal])
            v = np.diff(path, axis=0)/DT
            self.assertLessEqual(np.max(abs(v)), 1+1e-8)
            self.assertLessEqual(np.max(abs(np.diff(v,axis=0)/DT)), 4+1e-8)
            np.testing.assert_allclose(path[:,0],path[:,4])
            np.testing.assert_allclose(path[-2],goal)
            xyz = [forward(q[:4]) for q in path]
            self.assertLessEqual(np.max(np.linalg.norm(np.diff(xyz,axis=0), axis=1)), 100*DT)

    def test_move_and_idle_stop(self):
        with self.ctrl:
            self.ctrl.set_joints([.01,0,0,0], .01)
            self.assertEqual(self.plant.q, (.01,0,0,0,.01))
            self.safe.stop_file.touch()
            self.assertTrue(self.ctrl.cancel.wait(.5))
        self.assertTrue(self.plant.stopped)
        self.assertIsInstance(self.ctrl.fault, Stopped)

    def test_preflight(self):
        def blocked(q):
            if .003 < q[0] < .008:
                raise SafetyError("obstacle")
        self.ctrl.check_collision = blocked
        with self.ctrl, self.assertRaisesRegex(SafetyError, "obstacle"):
            self.ctrl.set_joints([.01,0,0,0], 0)
        self.assertTrue(all(q == ZERO for q in self.plant.commands))

    def test_cad(self):
        guard = CadCollisionCheck()
        guard(ZERO)
        with self.assertRaisesRegex(ValueError,"collision"):
            guard((0,0,-1.57,0,1))

    def test_timeout(self):
        self.plant.follow = False
        with self.ctrl, self.assertRaisesRegex(SafetyError, "settle"):
            self.ctrl.set_joints([.01,0,0,0], 0)
        self.assertTrue(self.plant.stopped)

    def test_overspeed_and_tracking(self):
        self.plant.speed = (2,0,0,0,0)
        with self.assertRaises(SafetyError):
            self.ctrl._tick(ZERO)
        self.plant.speed = ZERO
        self.plant.follow = False
        with self.assertRaises(SafetyError):
            self.ctrl._tick((.1,0,0,0,0))

    def test_cycle_timeout(self):
        self.plant.set_joints = lambda *a: time.sleep(.025)
        with self.ctrl:
            self.assertTrue(self.ctrl.cancel.wait(.5))
        self.assertTrue(self.plant.stopped)
        self.assertIn("10 ms", str(self.ctrl.fault))
