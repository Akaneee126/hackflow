import math
import unittest

import numpy as np

from hackflow import dialogue, scenarios as sc
from hackflow.arm import FakeArm, SafeArm
from hackflow.perception import Obj
from hackflow.safety import Safety, Stopped
from hackflow.skills import Skills
from tests.test_offline import CFG, make_cal


def item(name, box, tid):
    x1, y1, x2, y2 = box
    return {"name": name, "box": list(box), "center": [(x1 + x2) // 2, (y1 + y2) // 2],
            "track_id": tid, "score": .9}


def obj(it, rect=None):
    x1, y1, x2, y2 = it["box"]
    contour = np.array([[[x1, y1]], [[x2, y1]], [[x2, y2]], [[x1, y2]]], np.int32)
    rect = rect or ((it["center"][0], it["center"][1]), (x2 - x1, y2 - y1), 0.0)
    return Obj(it["track_id"], tuple(map(float, it["center"])), rect,
               float((x2 - x1) * (y2 - y1)), (0, 0, 0), contour)


class TestHelpers(unittest.TestCase):
    def test_held_bottle_needs_person_overlap(self):
        person = item("人", (100, 50, 300, 450), 1)
        near = item("瓶子", (280, 200, 330, 300), 2)
        far = item("瓶子", (500, 200, 540, 300), 3)
        pairs = sc.held_bottles([person, near, far])
        self.assertEqual([b["track_id"] for b, _ in pairs], [2])

    def test_toast_height_always_below_other_cup(self):
        z = (20, 300)
        for other in (200, 120, 60, 45):
            self.assertLessEqual(sc.toast_height(150, other, z, 25), other - 25)

    def test_toast_follows_down_at_once_and_up_gradually(self):
        z = (20, 300)
        low = sc.toast_height(150, 80, z, 25, previous=100)
        self.assertEqual(low, 55)
        up = sc.toast_height(150, 200, z, 25, previous=55, max_step=15)
        self.assertEqual(up, 70)

    def test_toast_refuses_when_cannot_stay_lower(self):
        with self.assertRaises(sc.ScenarioError):
            sc.toast_height(100, 30, (20, 300), 25)

    def test_wrap_and_rotation(self):
        self.assertAlmostEqual(sc.wrap(3 * math.pi / 2), -math.pi / 2)
        self.assertAlmostEqual(sc.head_rotation(math.radians(170), math.radians(-170), 1.57), math.radians(20))
        with self.assertRaises(sc.ScenarioError):
            sc.head_rotation(0, math.pi, 1.57)


class TestDialogue(unittest.TestCase):
    def test_scenario_kind(self):
        self.assertEqual(dialogue.scenario_kind("来个酒桌文化"), "toast")
        self.assertEqual(dialogue.scenario_kind("鱼头对准"), "face_target")
        self.assertIsNone(dialogue.scenario_kind("不要碰杯"))
        self.assertIsNone(dialogue.scenario_kind("今天天气"))


class TestSkills(unittest.TestCase):
    def setUp(self):
        self.cal, _ = make_cal()
        self.fake = FakeArm()
        self.safety = Safety.from_config(CFG)
        self.skills = Skills(SafeArm(self.fake, self.safety), self.cal, CFG, sleep=lambda s: None)

    def test_toast_cup_stays_below_other_cup_every_tick(self):
        cup = obj(item("酒杯", (100, 300, 160, 380), 1))
        profile = [140, 100, 60, 100, 160, 200, 150, 90, 70, 120, 180, 100]
        it = iter(profile)
        used = self.skills.toast(cup, (300, 0), lambda: next(it, None))
        self.assertEqual(len(used), len(profile))
        for h, o in zip(used, profile):
            self.assertLessEqual(h, o - 25)
        self.assertEqual(self.fake.log[-1], ("home",))

    def test_toast_aborts_if_other_cup_lost(self):
        cup = obj(item("酒杯", (100, 300, 160, 380), 1))
        with self.assertRaises(sc.ScenarioError):
            self.skills.toast(cup, (300, 0), lambda: None)

    def test_face_target_rotates_and_restores(self):
        fish = obj(item("瓶子", (300, 200, 340, 300), 1), ((320.0, 250.0), (100.0, 40.0), 0.0))
        delta = self.skills.face_target(fish, (400, 20))
        rot = [e for e in self.fake.log if e[0] == "rotate"]
        self.assertEqual(rot[0], ("rotate", round(delta, 3)))
        self.assertEqual(rot[-1], ("rotate", 0.0))

    def test_stop_file_blocks_rotation(self):
        safe = SafeArm(self.fake, self.safety)
        self.safety.stop_file = __import__("pathlib").Path(__file__)  # exists
        with self.assertRaises(Stopped):
            safe.rotate_tool(0.1)


class TestPlanScenario(unittest.TestCase):
    def test_toast_plan_is_preview_only(self):
        cal, _ = make_cal()
        person = item("人", (100, 50, 300, 450), 1)
        bottle = item("瓶子", (280, 200, 330, 300), 2)
        cup = item("酒杯", (400, 300, 450, 380), 3)
        items = [person, bottle, cup]
        objs = {i["track_id"]: obj(i) for i in items}
        r = sc.plan_scenario("toast", items, objs, cal, CFG, Safety.from_config(CFG))
        self.assertEqual(r["execution_mode"], "preview")
        for h, o in zip(r["arm_cup_mm"], r["other_cup_mm"]):
            self.assertLess(h, o)

    def test_toast_without_held_bottle(self):
        cal, _ = make_cal()
        cup = item("酒杯", (400, 300, 450, 380), 3)
        with self.assertRaises(sc.ScenarioError):
            sc.plan_scenario("toast", [cup], {3: obj(cup)}, cal, CFG, Safety.from_config(CFG))


if __name__ == "__main__":
    unittest.main()
