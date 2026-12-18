import json
import os
import tempfile
import time
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from hackflow import app as appmod
from hackflow.camera import Camera
from tests.test_offline import scene


class ScriptedCamera(Camera):
    """Returns the empty-table frame until `loaded` is set, then the scene with objects."""

    def __init__(self):
        self.ref, self.cur = scene()
        self.loaded = False

    def read(self):
        return (self.cur if self.loaded else self.ref).copy()


class TestApp(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        appmod.CFG["stop_file"] = str(Path(self.tmp.name) / "STOP")
        self.cam = ScriptedCamera()
        os.environ["HACKFLOW_CAMERA"] = "image:" + str(Path(self.tmp.name) / "unused.png")
        # Build State without touching a real camera.
        orig_open = appmod.open_camera
        appmod.open_camera = lambda spec: self.cam
        self.addCleanup(setattr, appmod, "open_camera", orig_open)
        appmod.S = None
        self.client = TestClient(appmod.app)
        self.s = appmod.state()
        self.s.skills.sleep = lambda s: None

    def tearDown(self):
        appmod.S = None
        self.tmp.cleanup()

    def wait_idle(self):
        for _ in range(100):
            if self.s.status in ("done", "idle") or self.s.status.startswith(("halted", "error")):
                return
            time.sleep(0.05)
        self.fail(f"stuck in {self.s.status}")

    def test_command_before_reference_uses_fallback(self):
        # No reference frame: VLM bbox fallback instead of rejection (see test_algo.py).
        self.s.vlm = lambda *a: json.dumps(
            {"say": "桌上没东西。", "name": "", "bbox": [], "action": "none"})
        r = self.client.post("/api/command", json={"text": "hi"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["mode"], "fallback")
        self.assertEqual(r.json()["steps"], [])
        self.assertEqual(self.s.arm.log, [])
        self.assertFalse(self.s.lock.locked())

    def test_full_flow_runs_skills_on_fake_arm(self):
        self.client.post("/api/ref")
        self.cam.loaded = True
        reply = json.dumps({"say": "给你。", "steps": [{"skill": "pick", "target": 2}, {"skill": "handover"}]})
        self.s.vlm = lambda system, user, jpeg: reply
        r = self.client.post("/api/command", json={"text": "给我那个红的"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["say"], "给你。")
        self.wait_idle()
        self.assertEqual(self.s.status, "done")
        self.assertIn(("grip", True), self.s.arm.log)
        self.assertEqual(self.s.arm.log[-1], ("home",))
        self.assertFalse(self.s.lock.locked())

    def test_bad_plan_does_not_move_arm_and_frees_lock(self):
        self.client.post("/api/ref")
        self.cam.loaded = True
        self.s.vlm = lambda *a: "not json"
        r = self.client.post("/api/command", json={"text": "x"})
        self.assertEqual(r.status_code, 200)
        self.assertIn("error", r.json())
        self.assertEqual(self.s.arm.log, [])
        self.assertFalse(self.s.lock.locked())

    def test_empty_table_short_circuits(self):
        self.client.post("/api/ref")
        self.s.vlm = lambda *a: self.fail("VLM must not be called on an empty table")
        r = self.client.post("/api/command", json={"text": "x"})
        self.assertEqual(r.json()["steps"], [])
        self.assertFalse(self.s.lock.locked())

    def test_stop_flag_halts_running_plan(self):
        self.client.post("/api/ref")
        self.cam.loaded = True
        self.client.post("/api/stop")
        self.s.vlm = lambda *a: json.dumps({"say": "", "steps": [{"skill": "place", "zone": "trash"}]})
        self.client.post("/api/command", json={"text": "x"})
        self.wait_idle()
        self.assertTrue(self.s.status.startswith("halted"))
        self.assertEqual(self.s.arm.log, [])
        self.assertFalse(self.s.lock.locked())

    def test_frame_and_state_endpoints(self):
        r = self.client.get("/api/frame")
        self.assertEqual((r.status_code, r.headers["content-type"]), (200, "image/jpeg"))
        st = self.client.get("/api/state").json()
        self.assertEqual((st["has_ref"], st["calibrated"]), (False, False))


if __name__ == "__main__":
    unittest.main()
