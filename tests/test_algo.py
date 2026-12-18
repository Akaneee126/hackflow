import json
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from hackflow import app as appmod
from hackflow import plan
from hackflow.arm import FakeArm, SafeArm
from hackflow.safety import Safety
from hackflow.skills import Skills
from tests.test_app import ScriptedCamera
from tests.test_offline import CFG, make_cal, scene
from hackflow import perception


class TestFallbackPlan(unittest.TestCase):
    def test_handover_and_trash_conversion(self):
        t = plan.validate_fallback({"say": "给你", "name": "红方块", "bbox": [600, 200, 750, 420],
                                    "height_mm": 50, "action": "handover"})
        p = plan.fallback_to_plan(t)
        self.assertEqual(p.steps, [{"skill": "pick", "target": 1, "height_mm": 50.0},
                                   {"skill": "handover"}])
        # converted plan must pass the normal validator for id {1}
        plan.validate({"say": p.say, "steps": p.steps}, {1}, {"trash", "tray"})

        t2 = plan.validate_fallback({"say": "扔了", "name": "瓶子", "bbox": [0, 0, 100, 100],
                                     "action": "trash"})
        self.assertEqual(plan.fallback_to_plan(t2).steps[-1], {"skill": "place", "zone": "trash"})

    def test_none_action(self):
        t = plan.validate_fallback({"say": "没东西", "name": "", "bbox": [], "action": "none"})
        self.assertIsNone(t.bbox_norm)
        self.assertEqual(plan.fallback_to_plan(t).steps, [])

    def test_bad_bbox_and_action_rejected(self):
        for obj in (
            {"say": "", "name": "x", "bbox": [500, 0, 100, 100], "action": "handover"},  # inverted x
            {"say": "", "name": "x", "bbox": [0, 0, 1001, 100], "action": "handover"},  # >1000
            {"say": "", "name": "x", "bbox": [0, 0, 100], "action": "handover"},        # len 3
            {"say": "", "name": "", "bbox": [0, 0, 100, 100], "action": "handover"},    # no name
            {"say": "", "name": "x", "bbox": [0, 0, 100, 100], "action": "fly"},        # bad action
        ):
            with self.assertRaises(plan.PlanError):
                plan.validate_fallback(obj)

    def test_retry_then_success_and_give_up(self):
        replies = iter(['{"say":"","name":"x","bbox":[9,9,1,1],"action":"handover"}',
                        '{"say":"ok","name":"x","bbox":[0,0,100,100],"action":"point"}'])
        t = plan.make_plan_fallback(lambda *a: next(replies), b"", "指一下")
        self.assertEqual(t.action, "point")
        with self.assertRaises(plan.PlanError):
            plan.make_plan_fallback(lambda *a: "garbage", b"", "x")

    def test_synthetic_obj_center(self):
        t = plan.validate_fallback({"say": "", "name": "x", "bbox": [500, 0, 1000, 500],
                                    "action": "point"})
        obj = appmod.synthetic_obj(t, (480, 640, 3))
        self.assertEqual(obj.id, 1)
        self.assertAlmostEqual(obj.center[0], 480)  # (320+640)/2
        self.assertAlmostEqual(obj.center[1], 120)  # (0+240)/2


class TestPickRetry(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        cfg = dict(CFG, stop_file=str(Path(self.tmp.name) / "STOP"))
        cfg["workspace_mm"] = {"x": [100, 450], "y": [-250, 250], "z": [20, 300]}
        self.cfg = cfg
        self.fake = FakeArm()
        cal, _ = make_cal()
        self.skills = Skills(SafeArm(self.fake, Safety.from_config(cfg)), cal, cfg,
                             sleep=lambda s: None)
        ref, cur = scene()
        self.objs = {o.id: o for o in perception.detect(ref, cur)}

    def tearDown(self):
        self.tmp.cleanup()

    def test_retries_pick_once_when_verify_fails(self):
        calls = {"n": 0}

        def verify(obj):
            calls["n"] += 1
            return calls["n"] > 1  # first pick 'fails', retry succeeds

        self.skills.run([{"skill": "pick", "target": 1}, {"skill": "handover"}],
                        self.objs, verify_pick=verify)
        grips = [c for c in self.fake.log if c[0] == "grip"]
        self.assertEqual(grips, [("grip", True), ("grip", True), ("grip", False)])

    def test_no_retry_when_verify_passes_or_absent(self):
        self.skills.run([{"skill": "pick", "target": 1}, {"skill": "handover"}],
                        self.objs, verify_pick=lambda o: True)
        grips = [c for c in self.fake.log if c[0] == "grip"]
        self.assertEqual(grips, [("grip", True), ("grip", False)])


class TestCalEndpoints(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        appmod.CFG["stop_file"] = str(Path(self.tmp.name) / "STOP")
        appmod.CFG["calibration_file"] = str(Path(self.tmp.name) / "calibration.json")
        self.cam = ScriptedCamera()
        orig_open = appmod.open_camera
        appmod.open_camera = lambda spec: self.cam
        self.addCleanup(setattr, appmod, "open_camera", orig_open)
        appmod.S = None
        self.client = TestClient(appmod.app)
        self.s = appmod.state()
        self.assertEqual(self.client.post("/api/camera/start").status_code, 200)
        self.s.skills.sleep = lambda s: None

    def tearDown(self):
        appmod.shutdown_camera()
        appmod.S = None
        self.tmp.cleanup()

    def test_fit_needs_four_points(self):
        r = self.client.post("/api/cal/fit")
        self.assertEqual(r.status_code, 400)

    def test_collect_and_fit(self):
        pts = [(0, 0), (640, 0), (640, 480), (0, 480), (320, 240), (100, 400)]
        for u, v in pts:
            r = self.client.post("/api/cal/points",
                                 json={"px": u, "py": v, "x": 100 + 0.5 * v, "y": -160 + 0.5 * u})
            self.assertEqual(r.status_code, 200)
        r = self.client.get("/api/cal/points").json()
        self.assertEqual(r["count"], 6)
        r = self.client.post("/api/cal/fit").json()
        self.assertTrue(r["ok"])
        self.assertLess(r["rms_mm"], 0.01)
        self.assertIsNone(r["warning"])
        self.assertTrue(self.s.calibrated)
        self.assertTrue(Path(self.tmp.name, "calibration.json").exists())
        # live calibration swapped in: pixel centre maps to arm (220, 0)
        x, y = self.s.cal.to_arm((320, 240))
        self.assertAlmostEqual(x, 220, places=2)
        self.assertAlmostEqual(y, 0, places=2)
        # clear works
        r = self.client.delete("/api/cal/points").json()
        self.assertEqual(r["count"], 0)

    @patch.object(appmod.dialogue, "classify", return_value="action")
    def test_live_yolo_plan_without_reference_does_not_execute_fake_arm(self, classifier):
        self.cam.loaded = True
        reply = json.dumps({"say": "左边那个，拿走。", "steps": [
            {"skill":"pick","target":1,"height_mm":40},
            {"skill":"place","zone":"trash"}]})
        self.s.vlm = lambda *a: reply
        objs = perception.detect(*scene())
        item = {"track_id":1,"name":"蓝圆球","score":.9,"center":[150,300],"box":[110,260,190,340]}
        with patch.object(appmod,"local_detections",return_value={
                "objects":[item],"object_map":{1:objs[0]},"annotated":self.cam.cur}):
            r = self.client.post("/api/command", json={"text": "把左边那个扔掉"}).json()
        self.assertEqual(r["mode"], "yolo")
        self.assertEqual(r["target"]["name"],"蓝圆球")
        self.assertEqual(r["steps"], [{"skill": "pick", "target": 1, "height_mm": 40.0},
                                      {"skill": "place", "zone": "trash"}])
        self.assertEqual(self.s.status,"plan_ready")
        self.assertEqual(self.s.arm.log,[])
        self.assertFalse(self.s.lock.locked())


if __name__ == "__main__":
    unittest.main()
