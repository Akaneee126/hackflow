"""Web service: live view with Set-of-Mark labels, text command -> plan -> skills.

Run: python -m hackflow.app   (env HACKFLOW_CAMERA overrides the camera spec in the config)
"""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel

from . import calibration as cal_mod
from . import perception, plan
from .arm import FakeArm, SafeArm
from .calibration import Calibration
from .camera import open_camera
from .safety import Safety, SafetyError, Stopped
from .skills import Skills

ROOT = Path(__file__).resolve().parent.parent
CFG = json.loads((ROOT / "config" / "default.json").read_text())
CFG["stop_file"] = str(ROOT / CFG["stop_file"])


def load_calibration(shape) -> tuple[Calibration, bool]:
    path = ROOT / CFG["calibration_file"]
    if path.exists():
        return Calibration.load(path), True
    # Placeholder: stretch the image over the workspace. Good enough to see the flow, not to grab.
    h, w = shape[:2]
    ws = CFG["workspace_mm"]
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([[ws["x"][0], ws["y"][0]], [ws["x"][0], ws["y"][1]],
                      [ws["x"][1], ws["y"][1]], [ws["x"][1], ws["y"][0]]])
    return Calibration(cv2.getPerspectiveTransform(src, dst), (w / 2, h / 2),
                       CFG["camera_height_mm"]), False


class State:
    def __init__(self):
        self.cam = open_camera(os.environ.get("HACKFLOW_CAMERA", CFG["camera"]))
        self.ref: np.ndarray | None = None
        self.lock = threading.Lock()  # one command at a time
        self.status = "idle"
        self.last: dict = {}
        self.safety = Safety.from_config(CFG)
        frame = self.cam.read()
        self.frame_shape = frame.shape
        self.cal, self.calibrated = load_calibration(frame.shape)
        self.cal_points: list[dict] = []  # collected calibration point pairs
        # HACKFLOW_ARM=mcu switches from FakeArm to the H7 motion controller over serial.
        self.real_arm = os.environ.get("HACKFLOW_ARM") == "mcu"
        if self.real_arm:
            from .arm import CartesianArm, SerialMcuArm, open_serial_transport
            from .kinematics import ArmGeometry
            a = CFG["arm"]
            geom = ArmGeometry(a["link1_mm"], a["link2_mm"], a["tool_mm"], a["base_height_mm"])
            driver: object = CartesianArm(
                SerialMcuArm(open_serial_transport(a["mcu_port"], a.get("mcu_baud", 115200))), geom)
            self.arm_log: list = []
            self.arm = driver
        else:
            driver = FakeArm()
            self.arm_log = driver.log  # type: ignore[attr-defined]
            self.arm = driver
        self.skills = Skills(SafeArm(driver, self.safety), self.cal, CFG)
        self.vlm = None

    def get_vlm(self):
        if self.vlm is None:
            from .vlm import make_vlm
            self.vlm = make_vlm()
        return self.vlm


app = FastAPI()
S: State | None = None


def state() -> State:
    global S
    if S is None:
        S = State()
    return S


def jpeg(img: np.ndarray, q: int = 85) -> bytes:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    if not ok:
        raise RuntimeError("jpeg encode failed")
    return buf.tobytes()


class Command(BaseModel):
    text: str


def synthetic_obj(t: plan.FallbackTarget, shape) -> perception.Obj:
    """Turn a 0..1000 VLM bbox into a synthetic Obj (id 1) for skills.run."""
    h, w = shape[:2]
    x0, y0, x1, y1 = t.bbox_norm  # type: ignore[misc]
    px0, px1 = x0 / 1000 * w, x1 / 1000 * w
    py0, py1 = y0 / 1000 * h, y1 / 1000 * h
    cx, cy = (px0 + px1) / 2, (py0 + py1) / 2
    contour = np.array([[[px0, py0]], [[px1, py0]], [[px1, py1]], [[px0, py1]]], np.int32)
    return perception.Obj(1, (cx, cy), ((cx, cy), (px1 - px0, py1 - py0), 0.0),
                          float((px1 - px0) * (py1 - py0)), (0, 0, 0), contour)


def make_verifier(s: "State"):
    """Real-arm only: after pick, confirm the object left its old spot.

    Returns None for FakeArm runs (objects never move there, so verification
    would always 'fail' and trigger a pointless retry).
    """
    if not s.real_arm or s.ref is None:
        return None

    def verify(obj: perception.Obj) -> bool:
        cur = s.cam.read()
        objs = perception.detect(s.ref, cur, CFG["diff_threshold"])
        return all((o.center[0] - obj.center[0]) ** 2 + (o.center[1] - obj.center[1]) ** 2 > 40 ** 2
                   for o in objs)
    return verify


@app.get("/")
def index():
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/api/frame")
def frame():
    s = state()
    cur = s.cam.read()
    out = perception.annotate(cur, perception.detect(s.ref, cur, CFG["diff_threshold"])) \
        if s.ref is not None else cur
    return Response(jpeg(out), media_type="image/jpeg")


@app.post("/api/ref")
def capture_ref():
    s = state()
    s.ref = s.cam.read()
    return {"ok": True}


class CalPoint(BaseModel):
    px: float
    py: float
    x: float
    y: float


@app.get("/api/cal/points")
def cal_points():
    return {"points": state().cal_points, "count": len(state().cal_points)}


@app.post("/api/cal/points")
def cal_add_point(p: CalPoint):
    s = state()
    pt = {"px": p.px, "py": p.py, "x": p.x, "y": p.y}
    s.cal_points.append(pt)
    return {"points": s.cal_points, "count": len(s.cal_points)}


@app.delete("/api/cal/points")
def cal_clear_points():
    s = state()
    s.cal_points.clear()
    return {"points": [], "count": 0}


@app.post("/api/cal/fit")
def cal_fit():
    """Fit homography from collected points, save it, and swap it into the live State."""
    s = state()
    px = [(p["px"], p["py"]) for p in s.cal_points]
    arm = [(p["x"], p["y"]) for p in s.cal_points]
    h, w = s.frame_shape[:2]
    try:
        cal, rms = cal_mod.fit(px, arm, (w / 2, h / 2), CFG["camera_height_mm"])
    except ValueError as e:
        raise HTTPException(400, str(e))
    path = ROOT / CFG["calibration_file"]
    path.parent.mkdir(parents=True, exist_ok=True)
    cal.save(path)
    s.cal = cal
    s.skills.cal = cal
    s.calibrated = True
    return {"ok": True, "rms_mm": round(rms, 2), "count": len(px),
            "warning": "RMS > 5mm: redo calibration (check points, camera moved?)" if rms > 5 else None}


@app.get("/api/state")
def get_state():
    s = state()
    return {"status": s.status, "has_ref": s.ref is not None, "calibrated": s.calibrated,
            "stopped": Path(CFG["stop_file"]).exists(), "last": s.last, "arm_log": s.arm_log[-12:]}


@app.post("/api/stop")
def stop():
    Path(CFG["stop_file"]).write_text("")
    return {"stopped": True}


@app.post("/api/clear_stop")
def clear_stop():
    Path(CFG["stop_file"]).unlink(missing_ok=True)
    return {"stopped": False}


@app.post("/api/command")
def command(cmd: Command):
    s = state()
    if s.real_arm and not s.calibrated:
        # Never move a real arm on the placeholder homography (see HANDOFF.md §7).
        raise HTTPException(400, "real arm enabled but no calibration file: refusing to move")
    if not s.lock.acquire(blocking=False):
        raise HTTPException(409, "a command is already running")
    handed_off = False  # once the worker thread owns the lock, it releases it
    try:
        s.status = "planning"
        cur = s.cam.read()
        if s.ref is None:
            # Fallback: no empty-table reference -> single VLM bbox decides target+action.
            try:
                t = plan.make_plan_fallback(s.get_vlm(), jpeg(cur), cmd.text)
            except plan.PlanError as e:
                s.status = "idle"
                s.last = {"say": "我没看清，先不动。", "steps": [], "error": str(e), "mode": "fallback"}
                return s.last
            p = plan.fallback_to_plan(t)
            s.last = {"say": p.say, "steps": p.steps, "mode": "fallback",
                      "target_name": t.name, "bbox": list(t.bbox_norm) if t.bbox_norm else None}
            if not p.steps:
                s.status = "idle"
                return s.last
            objs_map = {1: synthetic_obj(t, cur.shape)}
            s.status = "running"
            threading.Thread(target=run_steps, args=(s, p.steps, objs_map),
                             daemon=True).start()
            handed_off = True
            return s.last
        objs = perception.detect(s.ref, cur, CFG["diff_threshold"])
        if not objs:
            s.status = "idle"
            s.last = {"say": "桌上没东西，我无事可做。", "steps": []}
            return s.last
        try:
            p = plan.make_plan(s.get_vlm(), jpeg(perception.annotate(cur, objs)), cmd.text,
                               {o.id for o in objs}, set(CFG["drop_zones_mm"]))
        except plan.PlanError as e:
            s.status = "idle"
            s.last = {"say": "我没想明白，先不动。", "steps": [], "error": str(e)}
            return s.last
        s.last = {"say": p.say, "steps": p.steps, "mode": "som"}
        s.status = "running"
        threading.Thread(target=run_steps, args=(s, p.steps, {o.id: o for o in objs}),
                         daemon=True).start()
        handed_off = True
        return s.last
    except Exception:
        s.status = "idle"
        raise
    finally:
        if not handed_off:
            s.lock.release()


def run_steps(s: State, steps, objs) -> None:
    try:
        s.skills.run(steps, objs, verify_pick=make_verifier(s))
        s.status = "done"
    except (SafetyError, Stopped) as e:
        s.status = f"halted: {e}"
    except Exception as e:  # keep the service alive during a demo
        s.status = f"error: {e}"
    finally:
        s.lock.release()


if __name__ == "__main__":
    import socket

    import uvicorn
    port = int(os.environ.get("HACKFLOW_PORT", 8000))
    # Bound to all interfaces so another machine can open the page, but browsers cannot
    # connect to 0.0.0.0 itself, which is the address uvicorn prints.
    print(f"\n>>> open http://127.0.0.1:{port}  (from another machine: "
          f"http://{socket.gethostbyname(socket.gethostname())}:{port})\n", flush=True)
    uvicorn.run(app, host="0.0.0.0", port=port, log_level="warning")
