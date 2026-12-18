import json
import os
import tempfile
import time
import unittest
import numpy as np
from unittest.mock import patch
from pathlib import Path

from fastapi.testclient import TestClient

from hackflow import app as appmod
from hackflow import perception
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
        original_calibration_file = appmod.CFG["calibration_file"]
        appmod.CFG["calibration_file"] = str(Path(self.tmp.name) / "missing-calibration.json")
        self.addCleanup(appmod.CFG.__setitem__, "calibration_file", original_calibration_file)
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

    def test_board_preview_save(self):
        board = np.indices((6, 9)).sum(axis=0) % 2
        frame = np.pad(np.kron(board, np.ones((40, 40))), 40, constant_values=1)
        self.cam.ref = np.repeat((frame * 255).astype('uint8')[:, :, None], 3, axis=2)
        route = '/api/cal/chessboard'
        size = dict(cols=8, rows=5)
        result = self.client.post(route+'/preview', json=size).json()
        self.assertEqual(result['count'], 40)
        self.assertEqual(self.s.cal_points, [])
        data = dict(**size, preview_id=result['preview_id'], square_mm=15, origin_x=10, origin_y=20)
        path = Path(self.tmp.name) / 'fit.json'
        with patch.dict(appmod.CFG, calibration_file=str(path)):
            self.assertEqual(self.client.post(route, json=dict(data, rows=6)).status_code, 409)
            self.assertFalse(path.exists())
            self.assertLess(self.client.post(route, json=data).json()['rms_mm'], .1)
            self.assertTrue(path.exists())
            self.assertEqual(self.client.post(route, json=data).status_code, 409)

    def test_local_detection(self):
        from hackflow.local_detect import decode, TrackManager
        raw = np.zeros((8400, 85), dtype=np.float32)
        raw[810, 4] = raw[810, 44] = .8
        self.assertEqual(decode(raw, (480, 640), .7), [])
        item, = decode(raw, (480, 640), .35)
        self.assertEqual(item['name'], '瓶子')
        self.assertEqual(item['center'], [80, 80])
        tracker = TrackManager(max_missed=2)
        a = dict(name='瓶子', box=[10,10,50,80], center=[30,45], score=.8)
        self.assertEqual(tracker.update([a])[0]['track_id'], 1)
        b = dict(name='瓶子', box=[18,10,58,80], center=[38,45], score=.8)
        self.assertEqual(tracker.update([b])[0]['track_id'], 1)
        tracker.update([])
        c = dict(name='瓶子', box=[20,10,60,80], center=[40,45], score=.8)
        self.assertEqual(tracker.update([c])[0]['track_id'], 1)
        tracker.update([]); tracker.update([]); tracker.update([])
        d = dict(name='瓶子', box=[22,10,62,80], center=[42,45], score=.8)
        self.assertEqual(tracker.update([d])[0]['track_id'], 2)
        self.assertEqual(self.client.get('/api/recognize?confidence=0').status_code, 400)
        self.s.capture_paused = True
        self.assertEqual(self.client.get('/api/recognize').status_code, 409)

    def test_camera_release_and_reopen(self):
        from unittest.mock import patch
        self.s.cam = None
        self.s.camera_closed = True
        self.s.capture_paused = True
        self.assertEqual(self.client.get('/api/frame').status_code, 409)
        with patch.object(appmod, 'open_camera', return_value=self.cam) as opened:
            r=self.client.post('/api/camera/start')
        self.assertEqual(r.status_code,200)
        self.assertFalse(self.s.camera_closed)
        self.assertFalse(self.s.capture_paused)
        opened.assert_called_once()
        self.assertEqual(self.client.post('/api/camera/release').json(),{"released":True})
        self.assertIsNone(self.s.cam)
        self.assertTrue(self.s.capture_paused)
        self.assertEqual(self.client.post('/api/camera/start').status_code,200)

    def test_command_vlm_error_is_visible_and_safe(self):
        self.s.vlm = lambda *args: (_ for _ in ()).throw(RuntimeError("provider unavailable"))
        r = self.client.post('/api/command', json={'text': '水杯是什么牌子'})
        self.assertEqual(r.status_code, 200)
        self.assertIn('视觉问答服务暂不可用', r.json()['say'])
        self.assertEqual(r.json()['steps'], [])
        self.assertIn('provider unavailable', r.json()['error'])
        self.assertEqual(self.s.status, 'idle')

    def test_visual_question_is_answered_without_any_action(self):
        self.s.vlm = lambda system, user, image: (
            "农夫山泉，瓶身四个大字都快跳出来了。" if "用户只是在询问图片" in system else
            self.fail("visual questions must bypass action planning"))
        r = self.client.post('/api/command', json={'text': '水杯是什么牌子？'})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()['steps'], [])
        self.assertEqual(r.json()['mode'], 'visual_question')
        self.assertEqual(self.s.status, 'idle')

    def test_question_mark_does_not_cancel_an_explicit_action(self):
        self.assertTrue(appmod.is_visual_question('这瓶水是什么牌子？'))
        self.assertFalse(appmod.is_visual_question('用机械臂抓取一瓶健康的水？'))
        self.assertFalse(appmod.is_visual_question('把水递给我好吗？'))

    def test_detection_tuning(self):
        self.client.post('/api/ref')
        self.cam.loaded = True
        self.client.get('/api/frame')
        self.assertEqual(len(self.s.stats['objects']), 2)
        route = '/api/detection'
        self.assertEqual(self.client.post(route, json=dict(min_pct=45)).status_code, 400)
        with self.s.lock:
            self.assertEqual(self.client.post(route, json={}).status_code, 409)
            self.assertEqual(self.client.post('/api/ref').status_code, 409)
        self.client.post(route, json=dict(min_pct=3))
        self.assertEqual(self.client.get('/api/frame?mask=true').status_code, 200)
        self.assertEqual(self.s.stats['small'], 2)
        self.assertEqual(self.s.detection.detect(self.s.ref, self.cam.cur), [])
        self.client.post(route, json={})
        self.assertEqual(len(self.s.detection.detect(self.s.ref, self.cam.cur)), 2)

    def test_distance(self):
        h, w = self.s.frame_shape[:2]
        params = dict(ax=10, ay=10, bx=40, by=50, width=w, height=h)
        route = '/api/cal/distance'
        self.s.calibrated = False
        self.assertEqual(self.client.get(route, params=params).status_code, 409)
        self.s.cal = appmod.Calibration(np.diag([.5, .5, 1]), (w/2, h/2), 1000)
        self.s.calibrated = True
        self.assertEqual(self.client.get(route, params=params).json()['distance_mm'], 25)
        self.assertEqual(self.client.get(route, params=dict(params, ax=-1)).status_code, 400)
        self.assertEqual(self.client.get(route, params=dict(params, width=w+1)).status_code, 409)
        self.assertEqual(self.s.cal_points, [])

    def test_dark_board(self):
        self.cam.ref.fill(3)
        result = self.client.post('/api/cal/chessboard/preview', json=dict(cols=8, rows=5))
        self.assertIn('过暗', result.json()['detail'])
        self.assertFalse(self.s.lock.locked())

    def wait_idle(self):
        for _ in range(100):
            if self.s.status in ("done", "idle") or self.s.status.startswith(("halted", "error")):
                return
            time.sleep(0.05)
        self.fail(f"stuck in {self.s.status}")

    def test_command_without_reference_uses_live_detection_ids(self):
        with patch.object(appmod, "local_detections", return_value={"objects": [], "object_map": {}, "annotated": self.cam.cur}):
            self.s.vlm = lambda *a: self.fail("no detections must short circuit")
            r = self.client.post("/api/command", json={"text": "hi"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["mode"], "yolo")
        self.assertEqual(r.json()["steps"], [])
        self.assertEqual(self.s.arm.log, [])
        self.assertFalse(self.s.lock.locked())

    def fake_yolo_results(self):
        objs=perception.detect(*scene())
        for i,o in enumerate(objs,1): o.id=i
        items=[
            {"track_id":o.id,"name":f"物体{o.id}","score":.9,
             "center":[round(o.center[0]),round(o.center[1])],
             "box":[0,0,20,20],"selected":False}
            for o in objs]
        return {"objects":items,"object_map":{o.id:o for o in objs},"annotated":self.cam.cur}

    def test_command_uses_same_yolo_ids_and_only_previews_fake_arm(self):
        self.s.vlm = lambda system,user,img: json.dumps(
            {"say":"给你。","steps":[{"skill":"pick","target":2},{"skill":"handover"}]})
        with patch.object(appmod,"local_detections",side_effect=lambda s,img:self.fake_yolo_results()):
            r=self.client.post("/api/command",json={"text":"给我物体2"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["mode"], "yolo")
        self.assertEqual(r.json()["target_id"], 2)
        self.assertEqual(r.json()["target"]["id"], 2)
        self.assertEqual(r.json()["target"]["coordinate_status"], "尚未完成真实工作台标定")
        self.assertEqual(r.json()["execution"], "仅生成计划，未执行机械臂动作")
        self.assertEqual(self.s.arm.log, [])
        self.assertFalse(self.s.lock.locked())

    def test_bad_plan_does_not_move_arm_and_frees_lock(self):
        self.s.vlm = lambda *a: "not json"
        with patch.object(appmod,"local_detections",side_effect=lambda s,img:self.fake_yolo_results()):
            r = self.client.post("/api/command", json={"text": "x"})
        self.assertEqual(r.status_code, 200)
        self.assertIn("error", r.json())
        self.assertEqual(self.s.arm.log, [])
        self.assertFalse(self.s.lock.locked())

    def test_empty_table_short_circuits(self):
        self.s.vlm = lambda *a: self.fail("empty detector output must short circuit")
        with patch.object(appmod,"local_detections",return_value={"objects":[],"object_map":{},"annotated":self.cam.cur}):
            r = self.client.post("/api/command", json={"text": "x"})
        self.assertEqual(r.json()["steps"], [])
        self.assertFalse(self.s.lock.locked())

    def test_stop_flag_halts_running_plan(self):
        self.client.post("/api/stop")
        self.s.vlm = lambda *a: json.dumps({"say": "", "steps": [{"skill": "place", "zone": "trash"}]})
        with patch.object(appmod,"local_detections",side_effect=lambda s,img:self.fake_yolo_results()):
            r=self.client.post("/api/command", json={"text": "x"})
        self.assertEqual(r.status_code,200)
        self.assertEqual(r.json()["execution"],"仅生成计划，未执行机械臂动作")
        self.assertEqual(self.s.arm.log, [])
        self.assertFalse(self.s.lock.locked())

    def test_frame_and_state_endpoints(self):
        r = self.client.get("/api/frame")
        self.assertEqual((r.status_code, r.headers["content-type"]), (200, "image/jpeg"))
        st = self.client.get("/api/state").json()
        self.assertEqual((st["has_ref"], st["calibrated"]), (False, False))


if __name__ == "__main__":
    unittest.main()
