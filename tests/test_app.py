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
        self.assertEqual(self.client.post("/api/camera/start").status_code, 200)
        self.s.skills.sleep = lambda s: None
        # Existing endpoint fixtures provide the second-stage answer only.
        route = patch.object(appmod.dialogue, "classify", return_value="action")
        self.route = route.start()
        self.addCleanup(route.stop)

    def tearDown(self):
        appmod.shutdown_camera()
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

    def test_late_release_keeps_new_tab(self):
        self.client.post('/api/camera/start?client=new')
        self.assertFalse(self.client.post('/api/camera/release').json()['released'])
        self.assertEqual(self.client.get('/api/frame').status_code, 200)
        self.assertTrue(self.client.post('/api/camera/stop?client=new').json()['released'])
        self.client.get('/api/state')
        self.client.get('/api/simulation/events')
        self.assertIsNone(self.s.cam)

    def test_abandoned_capture_expires_after_command(self):
        self.s.clients[""] -= 20
        self.s.watchdog.cancel()
        with self.s.lock:
            appmod.expire_clients(self.s)
        self.assertIsNotNone(self.s.cam)
        self.s.watchdog.cancel()
        appmod.expire_clients(self.s)
        self.assertIsNone(self.s.cam)

    def test_stale_frame_recovers(self):
        replacement = ScriptedCamera()
        with patch.object(self.cam, "read", side_effect=RuntimeError("stale")), patch.object(
                appmod, "open_camera", return_value=replacement):
            self.assertEqual(self.client.get('/api/frame').status_code, 503)
            self.assertTrue(self.client.post('/api/camera/start').json()["reopened"])
        self.assertIs(self.s.cam, replacement)

    def test_command_vlm_error_is_visible_and_safe(self):
        self.route.return_value = "visual_question"
        self.s.vlm = lambda *args: (_ for _ in ()).throw(RuntimeError("provider unavailable"))
        r = self.client.post('/api/command', json={'text': '水杯是什么牌子'})
        self.assertEqual(r.status_code, 200)
        self.assertIn('视觉问答服务暂不可用', r.json()['say'])
        self.assertEqual(r.json()['steps'], [])
        self.assertIn('provider unavailable', r.json()['error'])
        self.assertEqual(self.s.status, 'idle')

    def test_visual_question_is_answered_without_any_action(self):
        self.route.return_value = "visual_question"
        self.s.vlm = lambda system, user, image: (
            "农夫山泉，瓶身四个大字都快跳出来了。" if "用户只是在询问图片" in system else
            self.fail("visual questions must bypass action planning"))
        r = self.client.post('/api/command', json={'text': '水杯是什么牌子？'})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()['steps'], [])
        self.assertEqual(r.json()['mode'], 'visual_question')
        self.assertEqual(self.s.status, 'idle')

    def test_semantic_ambiguity_does_not_start_simulation(self):
        self.route.return_value = "clarify"
        self.s.vlm = lambda *args: self.fail("clarification must not invoke planner")
        result = self.client.post("/api/command", json=dict(text="弄一下", simulate=True)).json()
        self.assertEqual(result["steps"], [])
        self.assertEqual(result["mode"], "clarify")

    def test_conversation_uses_new_detections_and_page_memory(self):
        self.route.side_effect = ['visual_question', 'clarify', 'action', 'clarify']
        calls = []
        def answer(system, user, image):
            calls.append(user)
            if len(calls) == 1:
                return json.dumps(dict(say="推荐水", focus="农夫山泉"))
            return json.dumps(dict(say="拿水", focus="农夫山泉", steps=[
                dict(skill="pick", target=2), dict(skill="handover")]))
        self.s.vlm = answer
        def ask(text, session="one"):
            return self.client.post("/api/command", json=dict(text=text, session=session)).json()
        self.assertEqual(ask("哪个更健康？")["steps"], [])
        self.assertEqual(ask("把它递给我", "two")["mode"], "clarify")
        with patch.object(appmod,"local_detections",return_value=self.fake_yolo_results()):
            self.assertEqual(ask("把它递给我")["target_id"], 2)
        self.assertIn("农夫山泉", calls[-1])
        self.client.post("/api/conversation/clear",json=dict(text="",session="one"))
        self.assertEqual(ask("把它递给我")["mode"], "clarify")

    def test_recommendation_then_named_drink(self):
        self.route.side_effect = ['visual_question', 'visual_question', 'visual_question', 'action']
        calls = []
        def reply(system, prompt, image):
            calls.append((prompt, image))
            return json.dumps(dict(say="东鹏特饮", items=["农夫山泉","东鹏特饮"],
                                   focus="" if len(calls)==1 else "东鹏特饮",
                                   steps=[dict(skill="pick",target=2),dict(skill="handover")]))
        self.s.vlm = reply
        def ask(text):
            return self.client.post("/api/command",json=dict(text=text,session="demo")).json()
        for text in ("桌子上有什么", "我现在困了你要拿什么给我", "东鹏特饮"):
            r = ask(text)
            self.assertEqual(r["mode"], "visual_question")
            self.assertEqual(r["steps"], [])
        self.assertIn("农夫山泉", calls[1][0])
        with patch.object(appmod, "local_detections", return_value=self.fake_yolo_results()):
            self.assertEqual(ask("拿东鹏特饮")["target_id"], 2)
        self.assertTrue(all(image for _, image in calls))

    def test_handover_after_chat(self):
        self.route.side_effect = ['chat', 'chat', 'chat', 'action']
        def answer(system, prompt, image):
            if image is None:
                return '{"say":"你好"}'
            return json.dumps(dict(say="拿东鹏", focus="东鹏特饮", steps=[
                dict(skill="pick", target=2), dict(skill="handover")]))
        self.s.vlm = answer
        def ask(text):
            return self.client.post("/api/command", json=dict(text=text, session="clamp")).json()
        for text in ("你好", "聊聊天", "今天过得怎么样"):
            self.assertEqual(ask(text)["mode"], "chat")
        with patch.object(appmod,"local_detections",return_value=self.fake_yolo_results()):
            r = ask("把东鹏特饮夹给我啊")
            self.assertEqual(r["target_id"], 2)
            self.assertEqual([step["skill"] for step in r["steps"]], ["pick","handover"])
    def test_chat_without_camera_cannot_move(self):
        self.route.return_value = "chat"
        self.client.post("/api/camera/stop")
        self.s.vlm = lambda system,user,image: json.dumps(dict(say="你好", steps=[dict(skill="handover")]))
        reply = self.client.post("/api/command", json=dict(text="你好", simulate=True)).json()
        self.assertEqual(reply["mode"], "chat")
        self.assertEqual(reply["steps"], [])

    def test_cancel_while_model_waits(self):
        import threading
        started, finish = threading.Event(), threading.Event()
        def slow(*args):
            started.set()
            finish.wait(4)
            return '{"say":"late","steps":[{"skill":"point","target":2}]}'
        self.s.vlm = slow
        with patch.object(appmod, "local_detections",return_value=self.fake_yolo_results()):
            worker = threading.Thread(target=lambda: self.client.post("/api/command",
                json=dict(text="指向水瓶",simulate=True)))
            worker.start()
            try:
                self.assertTrue(started.wait(2))
                self.client.post("/api/command",json=dict(text="先别动"))
                worker.join(1)
                self.assertEqual(self.s.status, "cancelled")
                self.assertFalse(self.s.lock.locked())
                self.assertIsNone(self.s.sim_frame)
            finally:
                finish.set()

    def test_model_timeout(self):
        self.route.return_value = "visual_question"
        self.s.vlm = lambda *a: (_ for _ in ()).throw(TimeoutError())
        res = self.client.post("/api/command", json=dict(text="桌上有什么？")).json()
        self.assertIn("超时",res["say"])
        self.assertFalse(self.s.lock.locked())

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
            self.s.vlm = lambda *a: json.dumps({"steps": []})
            r = self.client.post("/api/command", json={"text": "拿一瓶水"})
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

    def simulate_command(self, detections):
        self.s.vlm = lambda *args: json.dumps({"say": "给你", "steps": [
            {"skill": "pick", "target": 2}, {"skill": "handover"}]})
        with patch.object(appmod, "local_detections", side_effect=detections):
            response = self.client.post("/api/command", json={"text":"递给我", "simulate":True})
            self.assertEqual(response.json()["target_id"], 2)
            self.assertTrue(self.s.lock.acquire(timeout=12))
            self.s.lock.release()
        self.assertEqual(self.s.arm.log, [])
        return self.client.get("/api/state").json()

    def test_simulation_handover(self):
        result = self.simulate_command([self.fake_yolo_results(), self.fake_yolo_results()])
        self.assertEqual(result["status"], "done", result)
        url = "/api/simulation/events"
        events = self.client.get(url).json()
        self.assertTrue(any("step=" in e["line"] and "接触指=2/2" in e["line"] for e in events))
        self.assertIn("执行成功", events[-1]["line"])
        self.assertEqual(self.client.get(url, params={"after": events[-1]["id"]}).json(), [])
        target = result["last"]["target"]
        self.assertTrue(target["in_workspace"])
        self.assertEqual(target["z_mm"], 25)
        np.testing.assert_allclose(target["arm_xy_mm"], result["last"]["sim_xy_mm"], atol=6)
        self.assertEqual(self.client.get("/api/simulation/frame").headers["content-type"], "image/jpeg")

    def test_web_never_opens_motor_transport(self):
        with patch.dict(os.environ, HACKFLOW_ARM="mcu"), patch("hackflow.arm.open_serial_transport") as port:
            state = appmod.State()
            port.assert_not_called()
            self.assertIsInstance(state.arm, appmod.FakeArm)
        status = self.client.get("/api/state").json()
        self.assertFalse(status["hardware_enabled"])
        self.assertEqual(status["execution_modes"], ["preview", "mujoco"])

    def test_execution_boundary(self):
        with patch.object(self.s, "get_vlm") as model:
            for extra in ({"simulate": "false"}, {"real_arm": True}, {"execution_mode": "mcu"},
                          {"sim_goal_mm": [270, 0]}, {"arm_xy_mm": [270, 0]}, {"steps": []}):
                with self.subTest(extra=extra):
                    response = self.client.post("/api/command", json=dict(text="抓瓶子", **extra))
                    self.assertEqual(response.status_code, 422)
            response = self.client.post("/api/command", json=dict(text="抓瓶子", virtual_table=True))
            self.assertEqual(response.status_code, 400)
            model.assert_not_called()
        self.assertEqual(self.s.arm.log, [])

    def test_virtual_table_preserves_out_of_bounds_calibration(self):
        self.s.frame_shape = (1080, 1440, 3)
        self.s.vlm = lambda *a: json.dumps({"steps": [{"skill": "pick", "target": 6},
                                                      {"skill": "handover"}]})
        found = {"objects": [dict(track_id=6, name="瓶子", score=.893, center=[1064,375],
                                  box=[876,1,1253,749])], "annotated": self.cam.cur,
                 "object_map": {6: self.fake_yolo_results()["object_map"][2]}}
        body = dict(text="抓一瓶东鹏特饮", simulate=True)
        with patch.object(appmod, "local_detections", return_value=found), patch.object(
                self.s.skills, "_xy", return_value=(54.7,174.4)):
            strict = self.client.post("/api/command", json=body).json()
            self.assertIn("X=54.7", strict["execution"])
            demo = self.client.post("/api/command", json=dict(body, virtual_table=True)).json()
            self.assertTrue(self.s.lock.acquire(timeout=12))
            self.s.lock.release()
        self.assertFalse(demo["target"]["in_workspace"])
        self.assertEqual(demo["execution_mode"], "mujoco")
        self.assertEqual(demo["target"]["sim_source"], "virtual_table")
        self.assertEqual(self.s.arm.log, [])
        self.assertEqual(demo["target"]["arm_xy_mm"], [54.7,174.4])
        np.testing.assert_allclose(demo["target"]["sim_goal_mm"], [285.28,57.33], atol=.01)
        self.assertEqual(self.s.status, "done", self.s.last)

    def test_target_disappears(self):
        result = self.simulate_command([self.fake_yolo_results(), {"objects":[]}])
        self.assertEqual(result["status"], "failed")
        self.assertIn("消失", result["last"]["error"])
        self.assertEqual(self.client.get("/api/simulation/frame").status_code, 404)

    def test_target_moves_during_plan_refuses_execution(self):
        item = self.fake_yolo_results()
        shifted = self.fake_yolo_results()
        shifted["objects"][1]["center"] = [500, 400]
        result = self.simulate_command([item, shifted])
        self.assertEqual(result["status"], "failed")
        self.assertIn("移动", result["last"]["error"])
        self.assertIn("目标已消失", result["last"]["execution"])
        self.assertFalse(self.s.lock.locked())

    def test_simulation_stop(self):
        self.client.post("/api/stop")
        result = self.simulate_command([self.fake_yolo_results()])
        self.assertEqual(result["status"], "halted")

    def test_bad_plan_does_not_move_arm_and_frees_lock(self):
        self.s.vlm = lambda *a: "not json"
        with patch.object(appmod,"local_detections",side_effect=lambda s,img:self.fake_yolo_results()):
            r = self.client.post("/api/command", json={"text": "帮我拿水"})
        self.assertEqual(r.status_code, 200)
        self.assertIn("error", r.json())
        self.assertEqual(self.s.arm.log, [])
        self.assertFalse(self.s.lock.locked())

    def assisted_command(self, simulate=False):
        self.s.vlm = lambda *a: json.dumps({"steps": [], "candidate": {
            "name": "红方块", "bbox": [625, 208, 735, 417], "action": "point"}})
        return self.client.post("/api/command", json=dict(
            text="指一下红方块", simulate=simulate, virtual_table=simulate)).json()

    def test_spoken_delivery_order(self):
        from itertools import permutations
        for order in permutations(["手机", "耳机", "东鹏特饮", "白色鼠标", "农夫山泉"]):
            a,b,c,d,e = order
            text = f"先拿我的{a}在拿我的{b}在把{c}的给我，再把{d}的给我，最后再把{e}的给我。"
            self.assertEqual(appmod.dialogue.delivery_sequence(text), list(order))

    def test_ordered_deliveries(self):
        names = ["东鹏", "手机", "耳机", "农夫山泉", "鼠标"]
        text = "我先要拿东鹏，再拿手机，再拿耳机，再拿农夫山泉，再拿鼠标"
        self.assertEqual(appmod.dialogue.delivery_sequence(text), names)
        self.assertFalse(appmod.dialogue.delivery_sequence("不要先拿手机再拿耳机"))
        found = self.fake_yolo_results()
        obj = found["object_map"][1]
        found["object_map"] = {i:obj for i in range(1,6)}
        found["objects"] = [dict(track_id=i,name=n,center=[80*i+60,160],score=.9,box=[0,0,10,10])
                            for i,n in enumerate(names,1)]
        seen = []
        def plan_one(system, user, image):
            if image is None:
                return json.dumps({"items":names})
            seen.append(user.split("本轮：")[-1])
            return json.dumps({"steps":[{"skill":"pick","target":len(seen)},{"skill":"handover"}]})
        self.s.vlm = plan_one
        from hackflow.simulation import simulate
        def replay(xy, steps, cfg, safety, report, **kw):
            return simulate(xy, steps, cfg, safety, lambda *_: None, **kw)
        with patch.object(appmod,"local_detections",return_value=found), patch(
                "hackflow.simulation.simulate", side_effect=replay) as sim:
            self.client.post("/api/command",json=dict(text=text,simulate=True,virtual_table=True))
            self.assertTrue(self.s.lock.acquire(timeout=10))
            self.s.lock.release()
            self.assertEqual(self.s.status,"done",self.s.last)
            self.assertEqual(sim.call_count,5)
            self.assertEqual([x["name"] for x in self.s.queue["completed"]], names)
            self.assertTrue(all(name in prompt for name,prompt in zip(names,seen)))

    def test_queue_stops_after_first_on_cancel_or_missing_target(self):
        for cancel in (True, False):
            replies = iter([{"steps":[{"skill":"pick","target":1},{"skill":"handover"}]},
                            {"steps":[], "say":"找不到手机"}])
            self.s.vlm = lambda *a: json.dumps({"items":["东鹏","手机","耳机"]} if a[2] is None else next(replies))
            def replay(xy, *args, **kwargs):
                if cancel:
                    self.client.post("/api/cancel")
                return list(xy)
            with patch.object(appmod,"local_detections",return_value=self.fake_yolo_results()), patch(
                    "hackflow.simulation.simulate", side_effect=replay) as sim:
                self.client.post("/api/command",json=dict(text="先拿东鹏再拿手机再拿耳机",
                                                          simulate=True,virtual_table=True))
                self.assertTrue(self.s.lock.acquire(timeout=10))
                self.s.lock.release()
                self.assertEqual(sim.call_count,1)
                self.assertEqual(self.s.status,"cancelled" if cancel else "failed")
                self.assertEqual(len(self.s.queue["completed"]),0 if cancel else 1)

    def test_assisted_point(self):
        self.cam.loaded = True
        with patch("hackflow.local_detect.recognize", side_effect=lambda *_: {"objects": []}):
            result = self.assisted_command(True)
            self.assertEqual(result["mode"], "gpt", result)
            self.assertTrue(self.s.lock.acquire(timeout=12))
            self.s.lock.release()
            self.assertEqual(self.s.status, "done", self.s.last)
            self.assertEqual(result["target"]["center_px"], [435, 150])
            self.assertEqual(self.s.arm.log, [])

    def test_assisted_movement_and_conflict(self):
        self.cam.loaded = True
        def detect(*_):
            return {"objects": [dict(name="鼠标", score=.9, box=[110,260,190,340], center=[150,300])]}
        with patch("hackflow.local_detect.recognize", side_effect=detect):
            result = self.assisted_command()
            self.assertEqual(result["target_id"], 2, result)
            self.cam.loaded = False
            fresh = appmod.local_detections(self.s, self.cam.read())
            self.assertNotIn(2, fresh["object_map"])
            self.assertEqual(self.assisted_command()["steps"], [])
        self.cam.loaded = True
        with patch("hackflow.local_detect.recognize", return_value={"objects": [
                dict(name="手机",score=.9,box=[400,100,470,200],center=[435,150])]}):
            self.assertEqual(self.assisted_command()["steps"], [])

    def test_empty_table_without_candidate_stays_idle(self):
        self.s.vlm = lambda *a: json.dumps({"steps": []})
        with patch.object(appmod,"local_detections",return_value={"objects":[],"object_map":{},"annotated":self.cam.cur}):
            r = self.client.post("/api/command", json={"text": "帮我拿水"})
        self.assertEqual(r.json()["steps"], [])
        self.assertFalse(self.s.lock.locked())

    def test_stop_flag_halts_running_plan(self):
        self.client.post("/api/stop")
        self.s.vlm = lambda *a: json.dumps({"say": "", "steps": [{"skill": "place", "zone": "trash"}]})
        with patch.object(appmod,"local_detections",side_effect=lambda s,img:self.fake_yolo_results()):
            r=self.client.post("/api/command", json={"text": "帮我拿水"})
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
