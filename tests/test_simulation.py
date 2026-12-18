import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from hackflow.app import CFG
from hackflow.safety import Safety
from hackflow.simulation import simulate


class SimulationTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cfg = dict(CFG, stop_file=str(Path(tmp.name) / "STOP"))
        self.safety = Safety.from_config(self.cfg)
        self.events = []

    def replay(self, steps, xy=(290, 65)):
        return simulate(xy, steps, self.cfg, self.safety,
                        lambda label, image: self.events.append(label))

    def test_point(self):
        self.replay([dict(skill="point")])
        self.assertEqual(self.events[-1], "指向")
        self.assertNotIn("夹紧", self.events)

    def test_highlighted_cylinder_handover(self):
        for xy in [(286.2037037037, 34.), (260., -120.)]:
            with self.subTest(xy=xy):
                measured = self.replay([dict(skill="pick"), dict(skill="handover")], xy)
                self.assertAlmostEqual(measured[0], xy[0], delta=.5)
                self.assertAlmostEqual(measured[1], xy[1], delta=.5)
                self.assertEqual(self.events[-1], "释放")

    def test_trash(self):
        self.replay([dict(skill="pick"), dict(skill="place", zone="trash")])
        self.assertEqual(self.events[-1], "释放")

    def test_two_bottles_in_both_directions(self):
        left, right = (289, -41), (286, 33)
        for xy, other in [(left, right), (right, left)]:
            log = []
            simulate(xy, [dict(skill="pick"), dict(skill="handover")], self.cfg,
                     self.safety, lambda label, image: self.events.append(label),
                     telemetry=log.append, neighbors=[dict(id=16, xy=other)])
            self.assertIn("非目标 #16 位移 0.00 mm", log)
            self.assertTrue(any("原递送点被占用" in line for line in log))
            self.assertEqual(self.events[-1], "释放")

    def test_reject_overlapping_bottles(self):
        with self.assertRaisesRegex(ValueError, "间距不足"):
            simulate((290, 20), [dict(skill="point")], self.cfg, self.safety,
                     lambda *a: None, neighbors=[dict(id=2, xy=(290, 35))])

    def test_pad_hits_neighbor(self):
        with self.assertRaisesRegex(ValueError, "非目标物体 #7"):
            simulate((290, 0), [dict(skill="pick"), dict(skill="handover")],
                     self.cfg, self.safety, lambda *a: None,
                     neighbors=[dict(id=7, xy=(290, 50))])

    def test_unreachable_inside_workspace(self):
        with self.assertRaisesRegex(ValueError, "out of reach"):
            self.replay([dict(skill="point")], (425, 100))

    def test_grasp_miss_aborts_before_transport(self):
        self.cfg["z_mm"] = dict(CFG["z_mm"], pick=85)
        with self.assertRaisesRegex(ValueError, "抓取失败"):
            self.replay([dict(skill="pick"), dict(skill="handover")])
        self.assertNotIn("递送", self.events)
