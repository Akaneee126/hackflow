import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from hackflow import calibration, perception, plan
from hackflow.arm import FakeArm, SafeArm
from hackflow.safety import Safety, SafetyError, Stopped
from hackflow.skills import Skills

CFG = json.loads((Path(__file__).parent.parent / "config" / "default.json").read_text())


def scene():
    ref = np.full((480, 640, 3), (120, 130, 125), np.uint8)
    cur = ref.copy()
    cv2.rectangle(cur, (400, 100), (470, 200), (30, 30, 200), -1)  # right
    cv2.circle(cur, (150, 300), 40, (200, 60, 40), -1)  # left
    cv2.circle(cur, (300, 50), 2, (0, 0, 0), -1)  # speck, must be ignored
    return ref, cur


def make_cal():
    # pixel (u, v) -> arm (x, y) = (0.5*v + 100, 0.5*u - 160): a pure scale+shift+swap
    px = [(0, 0), (640, 0), (640, 480), (0, 480), (320, 240), (100, 400)]
    arm = [(100 + 0.5 * v, -160 + 0.5 * u) for u, v in px]
    return calibration.fit(px, arm, (320, 240), 1000.0)


class TestPerception(unittest.TestCase):
    def test_finds_two_objects_and_ignores_speck(self):
        ref, cur = scene()
        objs = perception.detect(ref, cur)
        self.assertEqual(len(objs), 2)
        self.assertEqual([o.id for o in objs], [1, 2])
        self.assertAlmostEqual(objs[0].center[0], 150, delta=3)  # left first
        self.assertAlmostEqual(objs[1].center[0], 435, delta=3)

    def test_empty_table_gives_nothing(self):
        ref, _ = scene()
        self.assertEqual(perception.detect(ref, ref.copy()), [])

    def test_annotate_changes_image(self):
        ref, cur = scene()
        out = perception.annotate(cur, perception.detect(ref, cur))
        self.assertFalse(np.array_equal(out, cur))


class TestCalibration(unittest.TestCase):
    def test_fit_recovers_mapping(self):
        cal, rms = make_cal()
        self.assertLess(rms, 0.01)
        x, y = cal.to_arm((320, 240))
        self.assertAlmostEqual(x, 220, places=2)
        self.assertAlmostEqual(y, 0, places=2)

    def test_height_pulls_toward_center(self):
        cal, _ = make_cal()
        flat = cal.to_arm((600, 240), 0)
        tall = cal.to_arm((600, 240), 100)  # k = 0.9
        # pixel offset from center shrinks 280 -> 252, so arm y shrinks by 14 mm
        self.assertAlmostEqual(flat[1] - tall[1], 14.0, places=2)

    def test_rejects_bad_height_and_too_few_points(self):
        cal, _ = make_cal()
        with self.assertRaises(ValueError):
            cal.to_arm((10, 10), 1000)
        with self.assertRaises(ValueError):
            calibration.fit([(0, 0)] * 3, [(0, 0)] * 3, (0, 0), 1000)

    def test_save_load_roundtrip(self):
        cal, _ = make_cal()
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "c.json"
            cal.save(p)
            again = calibration.Calibration.load(p)
        self.assertEqual(cal.to_arm((123, 321), 20), again.to_arm((123, 321), 20))


IDS, ZONES = {1, 2}, {"trash", "tray"}


class TestPlan(unittest.TestCase):
    def ok(self, d):
        return plan.validate(d, IDS, ZONES)

    def test_valid_plan(self):
        p = self.ok({"say": "x", "steps": [{"skill": "pick", "target": 2}, {"skill": "handover"}]})
        self.assertEqual(len(p.steps), 2)

    def test_rejects_unknown_target_zone_skill(self):
        for steps in (
            [{"skill": "pick", "target": 9}, {"skill": "handover"}],
            [{"skill": "place", "zone": "moon"}],
            [{"skill": "fly"}],
        ):
            with self.assertRaises(plan.PlanError):
                self.ok({"say": "", "steps": steps})

    def test_pick_must_be_followed_by_place_or_handover(self):
        with self.assertRaises(plan.PlanError):
            self.ok({"say": "", "steps": [{"skill": "pick", "target": 1}]})
        with self.assertRaises(plan.PlanError):
            self.ok({"say": "", "steps": [{"skill": "pick", "target": 1}, {"skill": "wait", "seconds": 1}]})

    def test_too_many_steps(self):
        with self.assertRaises(plan.PlanError):
            self.ok({"say": "", "steps": [{"skill": "wait", "seconds": 1}] * 5})

    def test_parse_extracts_json_from_chatter(self):
        self.assertEqual(plan.parse('好的 ```json\n{"say":"a","steps":[]}\n``` 完'), {"say": "a", "steps": []})
        with self.assertRaises(plan.PlanError):
            plan.parse("no json here")

    def test_retry_then_success(self):
        replies = iter(['{"say":"","steps":[{"skill":"pick","target":9},{"skill":"handover"}]}',
                        '{"say":"ok","steps":[{"skill":"pick","target":1},{"skill":"handover"}]}'])
        prompts = []

        def vlm(system, user, jpeg):
            prompts.append(user)
            return next(replies)

        p = plan.make_plan(vlm, b"", "give me", IDS, ZONES)
        self.assertEqual(p.say, "ok")
        self.assertIn("上一次的输出有问题", prompts[1])

    def test_gives_up_after_two_bad_replies(self):
        with self.assertRaises(plan.PlanError):
            plan.make_plan(lambda *a: "garbage", b"", "x", IDS, ZONES)


class TestSkillsAndSafety(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        cfg = dict(CFG, stop_file=str(Path(self.tmp.name) / "STOP"))
        cfg["workspace_mm"] = {"x": [100, 450], "y": [-250, 250], "z": [20, 300]}
        self.cfg = cfg
        self.safety = Safety.from_config(cfg)
        self.fake = FakeArm()
        cal, _ = make_cal()
        self.skills = Skills(SafeArm(self.fake, self.safety), cal, cfg, sleep=lambda s: None)
        ref, cur = scene()
        self.objs = {o.id: o for o in perception.detect(ref, cur)}

    def tearDown(self):
        self.tmp.cleanup()

    def test_pick_and_place_sequence(self):
        self.skills.run([{"skill": "pick", "target": 1}, {"skill": "place", "zone": "trash"}], self.objs)
        kinds = [c[0] for c in self.fake.log]
        self.assertEqual(kinds, ["move", "move", "grip", "move", "move", "move", "grip", "move", "home"])
        self.assertEqual(self.fake.log[2], ("grip", True))

    def test_out_of_workspace_is_refused_before_reaching_arm(self):
        far = perception.Obj(1, (600, 5), ((0, 0), (1, 1), 0), 100, (0, 0, 0), np.zeros((1, 1, 2), np.int32))
        # pixel (600, 5) -> arm x = 102.5, ok; shrink the box so it falls outside
        self.safety.x = (300, 450)
        with self.assertRaises(SafetyError):
            self.skills.pick(far)
        self.assertEqual(self.fake.log, [])

    def test_stop_file_halts_motion(self):
        Path(self.cfg["stop_file"]).write_text("")
        with self.assertRaises(Stopped):
            self.skills.run([{"skill": "place", "zone": "trash"}], self.objs)
        self.assertEqual(self.fake.log, [])

    def test_speed_is_clamped(self):
        self.safety.max_speed = 40
        self.skills.pick(self.objs[1])
        self.assertTrue(all(c[4] <= 40 for c in self.fake.log if c[0] == "move"))


if __name__ == "__main__":
    unittest.main()
