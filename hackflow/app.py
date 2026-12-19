"""Web service: live view with Set-of-Mark labels, text command -> plan -> skills.

Run: python -m hackflow.app   (env HACKFLOW_CAMERA overrides the camera spec in the config)
"""
from __future__ import annotations

import base64
from functools import lru_cache
import json
import os
import threading
from collections import deque
from datetime import datetime
from uuid import uuid4
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, Request
import subprocess
import sys
import time
from fastapi.responses import FileResponse, JSONResponse, Response
from dataclasses import dataclass
from pydantic import BaseModel, ConfigDict, StrictBool
from dotenv import load_dotenv

from . import calibration as cal_mod
from . import perception, plan, dialogue
from .arm import FakeArm, SafeArm
from .calibration import Calibration
from .camera import open_camera
from .safety import Safety, SafetyError, Stopped
from .skills import Skills

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")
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


class DetectionSettings(BaseModel):
    threshold: float = CFG["diff_threshold"]
    min_pct: float = 0.1
    max_pct: float = 40

    def detect(self, ref, cur):
        return perception.detect(ref, cur, self.threshold, self.min_pct / 100, self.max_pct / 100)


class State:
    def __init__(self):
        self.cam = None
        self.camera_lock = threading.RLock()
        self.clients = {}
        self.watchdog = None
        self.camera_error = ""
        self.camera_spec = os.environ.get("HACKFLOW_CAMERA", CFG["camera"])
        self.camera_closed = True
        self.ref: np.ndarray | None = None
        self.detection = DetectionSettings()
        self.stats = None
        from .local_detect import TrackManager
        self.local_tracks = TrackManager()
        self.queue = None
        self.proposal = None
        self.local_confidence = 55
        self.vision_lock = threading.Lock()
        self.cancel = threading.Event()
        self.sessions = {}
        self.sim_frame = None
        self.events = deque(maxlen=300)
        self.pose = None
        self.event_lock = threading.Lock()
        self.lock = threading.Lock()  # one command at a time
        self.status = "idle"
        self.capture_paused = True
        self.last: dict = {}
        self.safety = Safety.from_config(CFG)
        self.frame_shape = (0, 0, 3)
        self.cal, self.calibrated = load_calibration((1, 1, 3))
        self.cal_points: list[dict] = []  # collected calibration point pairs
        self.chess_preview = None
        self.chess_stage = ""
        # The web process never owns a motor transport; real drivers run in separate bench scripts.
        self.arm = FakeArm()
        self.arm_log = self.arm.log
        self.skills = Skills(SafeArm(self.arm, self.safety), self.cal, CFG)
        self.vlm = None

    def trace(self, message):
        with self.event_lock:
            self.events.append({"id": uuid4().hex, "line": f"{datetime.now():%H:%M:%S}  {message}"})

    def get_vlm(self):
        if self.vlm is None:
            from .vlm import make_vlm
            self.vlm = make_vlm()
        return self.vlm


app = FastAPI()
S: State | None = None
_init_lock = threading.Lock()


def state() -> State:
    global S
    # Concurrent initial requests must not open and finalize the same MVS device.
    with _init_lock:
        if S is None:
            S = State()
        return S


def jpeg(img: np.ndarray, q: int = 85) -> bytes:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    if not ok:
        raise RuntimeError("jpeg encode failed")
    return buf.tobytes()


def detection_object(item, img):
    x1,y1,x2,y2 = item["box"]
    tid = item["track_id"]
    contour=np.array([[[x1,y1]],[[x2,y1]],[[x2,y2]],[[x1,y2]]],dtype=np.int32)
    rect=cv2.minAreaRect(contour)
    pixel_center=tuple(map(float,item["center"]))
    fill=np.zeros(img.shape[:2],np.uint8)
    cv2.drawContours(fill,[contour],-1,255,-1)
    color=tuple(cv2.mean(img,mask=fill)[:3])
    return perception.Obj(tid,pixel_center,rect,float((x2-x1)*(y2-y1)),color,contour)


def local_detections(s: State, img: np.ndarray, confidence: int | None = None):
    """One shared YOLOX path for live preview and instruction planning."""
    from . import local_detect
    threshold = confidence or s.local_confidence
    result = local_detect.recognize(img, threshold / 100)
    tracked = s.local_tracks.update(result["objects"])
    proposal = s.proposal
    if proposal is not None and s.last.get("target_id") == proposal.track_id:
        match = proposal.match(img, tracked)
        if match:
            tracked.append(match)
    objs = {}
    annotated = img.copy()
    for item in tracked:
        x1,y1,x2,y2=item["box"]
        tid=item["track_id"]
        objs[tid] = detection_object(item, img)
        selected=s.last.get("target_id") == tid
        ink=(0,255,0) if selected else (50,230,255)
        cv2.rectangle(annotated,(x1,y1),(x2,y2),ink,4 if selected else 2)
        cv2.drawMarker(annotated,item["center"],ink,cv2.MARKER_CROSS,22,3)
        prefix = "GPT " if item.get("source") == "gpt" else ""
        label=f"{prefix}#{tid}  {item['score']:.0%}"
        pos=(x1+4,max(30,y1-6))
        for col,thickness in [((0,0,0),6),(ink,2)]:
            cv2.putText(annotated,label,pos,cv2.FONT_HERSHEY_SIMPLEX,.8,col,thickness)
        item["selected"]=selected
    result["objects"]=tracked
    result["annotated"]=annotated
    result["object_map"]=objs
    return result


class Command(BaseModel):
    model_config = ConfigDict(extra="forbid")
    simulate: StrictBool = False
    virtual_table: StrictBool = False
    text: str
    session: str = ""


@dataclass(frozen=True)
class SimulationTarget:
    track_id: int
    name: str
    center_px: tuple[int, int]
    xy_mm: tuple[float, float]
    virtual_table: bool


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


@app.get("/")
def index():
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/api/frame")
def frame(mask: bool = False):
    s = state()
    if s.cam is None:
        raise HTTPException(409, "相机已释放，请点击开始采集")
    if s.capture_paused:
        raise HTTPException(409, "camera capture paused")
    cur = read_camera(s)
    ref, cfg = s.ref, s.detection
    out = cur
    if ref is not None:
        fg = perception.diff_mask(ref, cur, cfg.threshold)
        objs, small, large = perception.analyze_mask(fg, cur, cfg.min_pct / 100, cfg.max_pct / 100)
        if ref is s.ref and cfg is s.detection:
            s.stats = {"objects": [o.brief() for o in objs], "small": small, "large": large,
                       "foreground": round(100 * cv2.countNonZero(fg) / fg.size, 2)}
        out = fg if mask else perception.annotate(cur, objs)
    return Response(jpeg(out), media_type="image/jpeg")


@app.get("/api/recognize")
def recognize_frame(confidence: int = 55):
    from . import local_detect
    s = state()
    if s.cam is None:
        raise HTTPException(409, "相机已释放，正在等待重新连接")
    if s.capture_paused:
        raise HTTPException(409, "采集已暂停")
    if not 10 <= confidence <= 95:
        raise HTTPException(400, "置信度须在 10% 至 95% 之间")
    if not local_detect.MODEL.is_file():
        raise HTTPException(503, "缺少 models/yolox_s.onnx，请安装识别模型")
    try:
        with s.vision_lock:
            s.local_confidence = confidence
            result = local_detections(s, read_camera(s), confidence)
    except cv2.error as exc:
        raise HTTPException(503, "模型运行失败，请检查模型文件和 OpenCV 版本") from exc
    result.pop("object_map",None)
    result["frame"] = base64.b64encode(jpeg(result.pop("annotated"))).decode()
    return result


@app.post("/api/ref")
def capture_ref():
    s = state()
    if s.cam is None:
        raise HTTPException(409, "相机已释放，请先开始采集")
    if not s.lock.acquire(blocking=False):
        raise HTTPException(409, "任务执行中，暂时不能重拍参考")
    try:
        if s.capture_paused:
            raise HTTPException(409, "请先开始采集")
        s.ref = read_camera(s).copy()
        s.stats = None
    finally:
        s.lock.release()
    return {"ok": True}


@app.post("/api/detection")
def set_detection(cfg: DetectionSettings):
    if not (0 < cfg.threshold <= 255 and 0 < cfg.min_pct < cfg.max_pct <= 100):
        raise HTTPException(400, "阈值须大于 0 且不超过 255，面积须满足 0 < 最小值 < 最大值 ≤ 100%")
    s = state()
    if not s.lock.acquire(blocking=False):
        raise HTTPException(409, "任务执行中，暂时不能更改检测参数")
    try:
        s.detection = cfg
        s.stats = None
        return cfg
    finally:
        s.lock.release()

def read_camera(s):
    with s.camera_lock:
        if not s.cam or s.capture_paused:
            raise HTTPException(409, "相机已释放")
        try:
            return s.cam.read()
        except RuntimeError as exc:
            s.camera_error = str(exc)
            raise HTTPException(503, s.camera_error) from exc


def close_camera(s):
    # Caller serializes against settings, reads and device initialization.
    s.capture_paused = True
    if s.cam is not None:
        try:
            s.cam.close()
        except Exception as exc:
            s.camera_error = str(exc)
            raise
        s.cam = None
    s.camera_closed = True


def schedule_expiry(s):
    if s.watchdog is None:
        s.watchdog = threading.Timer(2, expire_clients, (s,))
        s.watchdog.daemon = True
        s.watchdog.start()


def expire_clients(s):
    with s.camera_lock:
        s.watchdog = None
        now = time.monotonic()
        s.clients = {k: t for k, t in s.clients.items() if now - t < 15}
        if s.cam is None:
            return
        if s.clients or not s.lock.acquire(blocking=False):
            schedule_expiry(s)
            return
        try:
            close_camera(s)
        finally:
            s.lock.release()


@app.post("/api/camera/start")
def camera_start(client: str = ""):
    s = state()
    with s.camera_lock:
        if not s.lock.acquire(blocking=False):
            raise HTTPException(409, "任务执行中，请稍后重试")
        try:
            if s.cam is not None:
                try:
                    s.cam.read()
                except RuntimeError:
                    close_camera(s)
            reopened = s.cam is None
            if reopened:
                s.cam = open_camera(s.camera_spec)
                if hasattr(s.cam, "set_settings") and CFG.get("camera_exposure_us"):
                    try:
                        s.cam.set_settings(CFG.get("camera_exposure_us"), CFG.get("camera_gain_db"))
                    except RuntimeError:
                        pass  # defaults are a starting point; the settings endpoint can override
                frame = s.cam.read()
                if frame.shape != s.frame_shape:
                    cal, calibrated = load_calibration(frame.shape)
                    s.cal = s.skills.cal = cal
                    s.calibrated = calibrated
                    s.frame_shape = frame.shape
                    s.ref = None
                    s.cal_points.clear()
                s.chess_preview = None
                s.local_tracks.tracks.clear()
            s.camera_closed = s.capture_paused = False
            s.camera_error = ""
            s.clients[client] = time.monotonic()
            schedule_expiry(s)
            return {"paused": False, "reopened": reopened}
        except Exception as exc:
            s.camera_error = str(exc)
            close_camera(s)
            raise HTTPException(503, f"相机重新连接失败：{exc}") from exc
        finally:
            s.lock.release()


@app.post("/api/camera/stop")
@app.post("/api/camera/release")
def camera_release(client: str = ""):
    s = state()
    with s.camera_lock:
        s.clients.pop(client, None)
        if s.clients:
            return {"released": False, "remaining": len(s.clients)}
        if not s.lock.acquire(blocking=False):
            schedule_expiry(s)
            return {"released": False, "pending": True}
        try:
            close_camera(s)
            return {"released": True}
        finally:
            s.lock.release()


def shutdown_camera():
    if S is not None:
        with S.camera_lock:
            if S.watchdog:
                S.watchdog.cancel()
            close_camera(S)


app.router.add_event_handler("shutdown", shutdown_camera)


@app.get("/api/camera/settings")
def camera_settings(client: str = ""):
    s = state()
    with s.camera_lock:
        if client in s.clients:
            s.clients[client] = time.monotonic()
        out = s.cam.get_settings() if hasattr(s.cam, "get_settings") else {}
        if hasattr(s.cam, "diagnostics"):
            out["Diagnostics"] = s.cam.diagnostics()
            out["RuntimeFPS"] = out["Diagnostics"]["runtime_fps"]
        out["connected"] = client in s.clients and s.cam is not None
        return out


@app.post("/api/camera/settings")
def camera_settings_set(body: dict):
    s = state()
    with s.camera_lock:
        if not hasattr(s.cam, "set_settings"):
            raise HTTPException(400, "请先打开 MVS 相机")
        try:
            out = s.cam.set_settings(body.get("exposure_us"), body.get("gain_db"), body.get("fps"))
            out["RuntimeFPS"] = round(s.cam.runtime_fps(), 1)
            return out
        except RuntimeError as e:
            raise HTTPException(400, str(e)) from e


class CalPoint(BaseModel):
    px: float
    py: float
    x: float
    y: float

class BoardSize(BaseModel):
    cols: int
    rows: int


class ChessboardCal(BoardSize):
    square_mm: float
    origin_x: float
    origin_y: float
    preview_id: str | None = None


@app.get("/api/cal/distance")
def cal_distance(ax: float, ay: float, bx: float, by: float, width: int, height: int):
    s = state()
    if not s.calibrated:
        raise HTTPException(409, "请先完成平面标定")
    cal = s.cal
    if (height, width) != s.frame_shape[:2] or tuple(cal.center_px) != (width / 2, height / 2):
        raise HTTPException(409, "画面尺寸与标定不一致，请重新标定")
    if not (0 <= ax < width and 0 <= bx < width and 0 <= ay < height and 0 <= by < height):
        raise HTTPException(400, "请在画面内选点")
    with np.errstate(divide="ignore", invalid="ignore"):
        a, b = cal.to_arm((ax, ay)), cal.to_arm((bx, by))
        distance = float(np.hypot(b[0] - a[0], b[1] - a[1]))
    if not np.isfinite(distance) or distance == 0:
        raise HTTPException(400, "请重新选择两个不同的有效点")
    return {"distance_mm": distance, "a": a, "b": b}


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

@app.get("/api/cal/progress")
def chess_progress():
    return {"stage": state().chess_stage}


def detect_board(s, p):
    s.chess_preview = None
    if not (3 <= p.cols <= 30 and 3 <= p.rows <= 30):
        raise HTTPException(400, "内角点行列数必须为 3 到 30 的整数")
    if s.capture_paused:
        raise HTTPException(409, "采集已暂停，请先开始采集")
    s.chess_stage = "读取相机画面"
    img = read_camera(s)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    lo, hi = np.percentile(gray[::4, ::4], [1, 99])
    info = f"亮度 {gray.mean():.0f}/255 · 灰度范围 P1–P99 {lo:.0f}–{hi:.0f}"
    if hi - lo < 12:
        tip = ("画面过暗，请检查镜头遮挡、补光或增加曝光" if hi < 40 else
               "画面过亮，请降低曝光" if lo > 215 else "对比度过低，请调整对焦和照明")
        raise HTTPException(400, f"{info}。{tip}")
    pattern = (p.cols, p.rows)
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    s.chess_stage = f"{info} · 原图检测 {p.cols}×{p.rows}"
    ok, corners = cv2.findChessboardCorners(gray, pattern, flags=flags | cv2.CALIB_CB_FAST_CHECK)
    if ok:
        cv2.cornerSubPix(gray, corners, (4, 4), (-1, -1),
                         (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, .01))
    else:
        s.chess_stage = f"{info} · 高精度搜索 {p.cols}×{p.rows}"
        ok, corners = cv2.findChessboardCornersSB(
            gray, pattern, flags=cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY)
    if not ok:
        s.chess_stage = f"{info} · 增强局部对比度"
        enhanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
        ok, corners = cv2.findChessboardCornersSB(enhanced, pattern, flags=cv2.CALIB_CB_NORMALIZE_IMAGE)
    if not ok:
        s.chess_stage = f"{info} · 核对方格数与内角点数"
        for d in (-1, 1):
            c, r = p.cols + d, p.rows + d
            if 3 <= min(c, r) and max(c, r) <= 30 and cv2.findChessboardCornersSB(gray, (c, r))[0]:
                raise HTTPException(400, f"{info}。检测到 {c}×{r} 内角点，请核对后修改行列数")
        raise HTTPException(400, f"{info}。未找到 {p.cols}×{p.rows} 内角点。请检查行列数、对焦、反光和四周白边，确保棋盘完整入镜")
    # OpenCV may return the same board in reverse order.
    grid = corners.reshape(p.rows, p.cols, 2)
    if grid[:, 0, 0].mean() > grid[:, -1, 0].mean():
        grid = grid[:, ::-1]
    if grid[0, :, 1].mean() > grid[-1, :, 1].mean():
        grid = grid[::-1]
    return img, grid.copy(), info


@app.post("/api/cal/chessboard/preview")
def preview_board(p: BoardSize):
    return run_board(p)


@app.post("/api/cal/chessboard")
def cal_chessboard(p: ChessboardCal):
    return run_board(p)


def run_board(p: BoardSize):
    preview = not isinstance(p, ChessboardCal)
    s = state()
    if not s.lock.acquire(blocking=False):
        raise HTTPException(409, "设备忙，请等待当前任务完成")
    try:
        pattern = (p.cols, p.rows)
        if not preview and p.preview_id:
            cached = s.chess_preview
            if not cached or cached[:2] != (p.preview_id, pattern):
                raise HTTPException(409, "预览已失效，请重新检测")
            _, _, img, grid, info = cached
        else:
            img, grid, info = detect_board(s, p)
        pts = grid.reshape(-1, 2)
        if preview:
            token = uuid4().hex
            out = img.copy()
            cv2.drawChessboardCorners(out, pattern, pts.reshape(-1, 1, 2), True)
            for label, point in zip(("O", "+X", "+Y"), (pts[0], grid[0,-1], grid[-1,0])):
                pos = tuple(point.astype(int))
                for color, width in [((0,0,0), 6), ((0,255,255), 2)]:
                    cv2.putText(out, label, pos, cv2.FONT_HERSHEY_SIMPLEX, 1, color, width)
            s.chess_preview = (token, pattern, img, grid, info)
            return {"preview_id": token, "info": info, "count": len(pts),
                    "image": base64.b64encode(jpeg(out)).decode()}
        if not np.isfinite([p.square_mm, p.origin_x, p.origin_y]).all() or p.square_mm <= 0:
            raise HTTPException(400, "请检查原点坐标和方格边长")
        s.chess_stage = "拟合并检查误差"
        points = [{"px": float(q[0]), "py": float(q[1]),
                   "x": p.origin_x + j * p.square_mm, "y": p.origin_y + i * p.square_mm}
                  for i, row in enumerate(grid) for j, q in enumerate(row)]
        h, w = img.shape[:2]
        cal, rms = cal_mod.fit(pts, [(q["x"], q["y"]) for q in points],
                               (w / 2, h / 2), CFG["camera_height_mm"])
        if not np.isfinite(rms) or rms > 5:
            raise HTTPException(400, f"RMS {rms:.2f} mm，拟合不可靠，未保存")
        cal.save(ROOT / CFG["calibration_file"])
        s.cal = s.skills.cal = cal
        s.calibrated = True
        s.cal_points = points
        s.chess_preview = None
        return {"ok": True, "count": len(pts), "pattern": pattern, "rms_mm": round(rms, 2), "warning": None}
    except (ValueError, RuntimeError, cv2.error, OSError) as e:
        raise HTTPException(400, f"标定失败 · {e}") from e
    finally:
        s.chess_stage = ""
        s.lock.release()


@app.get("/api/state")
def get_state():
    s = state()
    return {"queue": s.queue, "execution_modes": ["preview", "mujoco"], "hardware_enabled": False,
            "status": s.status, "camera": s.camera_spec, "has_ref": s.ref is not None, "calibrated": s.calibrated,
            "camera_error": s.camera_error, "camera_clients": len(s.clients),
            "capture_paused": s.capture_paused, "detection": s.detection, "stats": s.stats,
            "stopped": Path(CFG["stop_file"]).exists(), "last": s.last, "arm_log": s.arm_log[-12:]}


@app.post("/api/stop")
def stop():
    Path(CFG["stop_file"]).write_text("")
    if S is not None:
        S.cancel.set()
    return {"stopped": True}


@app.post("/api/clear_stop")
def clear_stop():
    Path(CFG["stop_file"]).unlink(missing_ok=True)
    return {"stopped": False}


@app.post("/api/cancel")
def cancel_task():
    s = state()
    active = s.status in ("planning", "simulating")
    if active:
        s.cancel.set()
    return {"mode": "cancel", "say": "已请求取消当前任务。" if active else "当前没有运行中的任务。", "steps": []}


@app.post("/api/conversation/clear")
def clear_conversation(cmd: Command):
    s = state()
    if not s.lock.acquire(False):
        raise HTTPException(409, "请先取消或等待任务结束")
    try:
        s.sessions.pop(cmd.session, None)
        return {"ok": True}
    finally:
        s.lock.release()


def run_scenario_preview(s, kind):
    """酒桌文化 / 鱼头对准: dry-run on a recording arm. The web process never drives motors."""
    from . import scenarios
    if not s.lock.acquire(blocking=False):
        raise HTTPException(409, "任务正在进行，可说“取消任务”")
    try:
        with s.vision_lock:
            found = local_detections(s, read_camera(s).copy())
        try:
            return scenarios.plan_scenario(kind, found["objects"], found["object_map"],
                                           s.cal, CFG, s.safety)
        except (scenarios.ScenarioError, SafetyError, Stopped, ValueError) as e:
            return {"mode": "scenario", "scenario": kind, "say": f"这个场景先不动：{e}",
                    "steps": [], "execution_mode": "preview", "error": str(e)}
    finally:
        s.lock.release()


@app.post("/api/command")
def command(cmd: Command):
    s = state()
    text = cmd.text.strip()
    if not text or len(text) > 500 or len(cmd.session) > 128:
        raise HTTPException(400, "请输入 1 到 500 个字符")
    mode = dialogue.local_control(text)
    if mode == "stop":
        stop()
        return {"mode": mode, "say": "已急停。", "steps": []}
    if mode == "cancel":
        return cancel_task()
    kind = dialogue.scenario_kind(text)
    if kind:
        return run_scenario_preview(s, kind)
    if cmd.virtual_table and not cmd.simulate:
        raise HTTPException(400, "虚拟桌面仅可用于 MuJoCo 仿真")
    if not s.lock.acquire(blocking=False):
        raise HTTPException(409, "任务正在进行，可说“取消任务”")
    handed_off = False  # once the worker thread owns the lock, it releases it
    try:
        if cmd.simulate:
            s.trace("收到仿真请求 · 等待识别与规划")
        s.queue = None
        s.cancel.clear()
        s.last = {}
        s.proposal = None
        s.sim_frame = None
        s.status = "planning"
        s.sessions = {k:v for k,v in s.sessions.items() if time.monotonic()-v.updated < 600}
        if len(s.sessions) >= 32 and cmd.session not in s.sessions:
            s.sessions.pop(min(s.sessions, key=lambda k:s.sessions[k].updated))
        memory = s.sessions.setdefault(cmd.session, dialogue.Conversation())
        mode = "routing"
        vlm = s.get_vlm()
        deadline = time.monotonic() + 35
        mode = dialogue.call(lambda: dialogue.classify(vlm, text, memory), s.cancel, timeout=12)
        if mode in ("clarify", "cancel"):
            say = "请说清楚想让我对哪件物品做什么。" if mode == "clarify" else "本轮不执行动作。"
            s.last = {"say": say, "mode": mode, "steps": []}
            s.status = "idle"
            return s.last
        prompt = memory.prompt(text, mode)
        if mode != "chat" and (s.cam is None or s.capture_paused):
            raise HTTPException(409, "相机不可用，请开始采集")
        if mode != "action":
            visual = mode == "visual_question"
            image = jpeg(read_camera(s)) if visual else None
            system = ("你是桌面机械臂助手，语气自然友好，不挖苦用户。简短回答，绝不触发动作，不宣称已执行。"
                      "只返回 JSON，say 是中文回答，focus 是唯一选中或推荐的物体名称（含品牌，不写编号），"
                      "列举多个物体、看不清或无明确对象时 focus 为空字符串。")
            system += ("用户只是在询问图片，请根据当前画面回答。items 是当前画面中可确认的物品名称数组，"
                       "饮料用瓶身品牌和品名，分别列出。用户描述需求或询问拿什么时，"
                       "从当前可见的物品中选最匹配的一件，在 say 中直接点名并简述理由，focus 填对应名称。"
                       "不要只回答笼统品类。仅说物品名称时确认是否需要递送。"
                       if visual else "本轮为聊天。不要声称系统处于固定聊天模式或不能执行动作。")
            answer = dialogue.call(lambda: vlm(system, prompt, image), s.cancel,
                                   timeout=deadline-time.monotonic())
            try:
                reply = plan.parse(answer)
            except plan.PlanError:
                reply = {"say": answer.strip()}
            say = reply.get("say")
            if not isinstance(say, str) or not say.strip():
                raise ValueError("回答为空")
            focus = reply.get("focus", "")
            if visual:
                items = reply.get("items")
                if isinstance(items, list):
                    memory.items = [v.strip()[:60] for v in items[:16] if isinstance(v, str) and v.strip()]
            memory.remember(text, say, focus if visual and isinstance(focus,str) else None)
            s.last = {"say": say, "steps": [], "mode": mode, "focus": memory.focus}
            s.status = "idle"
            return s.last
        kind = dialogue.batch_kind(text)
        if kind:
            image = jpeg(read_camera(s)) if kind == "visible" else None
            try:
                items = dialogue.call(lambda: dialogue.batch_items(vlm, text, image), s.cancel,
                                      timeout=deadline-time.monotonic())
            except ValueError:
                items = []
            if not items:
                s.status = "idle"
                s.last = {"mode": "clarify", "say": "我没能确认完整的递送清单，请再说一遍物品名称。", "steps": []}
                return s.last
            s.queue = {"items": items, "completed": [], "index": 0}
            s.last = {"say": dialogue.announce(items, cmd.simulate), "steps": [], "mode": "queue",
                      "execution": "等待逐件定位" if cmd.simulate else "仅预览递送顺序，未执行动作"}
            if not cmd.simulate:
                s.status = "plan_ready"
                return s.last
            response = dict(s.last, queue=s.queue)
            threading.Thread(target=run_queue, args=(s, cmd, memory, vlm, items), daemon=True).start()
            handed_off = True
            return response
        goal = prepare_action(s, cmd, memory, vlm, text, prompt, deadline)
        if goal is None:
            return s.last
        response = s.last.copy()
        threading.Thread(target=run_simulation, args=(s, goal, s.last["steps"]), daemon=True).start()
        handed_off = True
        return response
    except dialogue.Cancelled:
        s.status = "cancelled"
        s.last = {"mode": "cancel", "steps": [], "say": "本轮已取消。", "execution": "任务已取消"}
        return s.last
    except HTTPException:
        s.status = "idle"
        raise
    except Exception as exc:
        s.status = "idle"
        service = "视觉问答" if mode == "visual_question" else "对话与规划"
        message = "模型响应超时，请重试。" if "timeout" in type(exc).__name__.lower() else service+"服务暂不可用，请检查网络。"
        s.last = {"say": message, "mode": mode, "steps": [], "error": f"{type(exc).__name__}: {exc}"}
        return s.last
    finally:
        if not handed_off:
            if cmd.simulate:
                s.trace(s.last.get("execution") or "未启动仿真 · 请查看网页规划结果")
            s.lock.release()


def prepare_action(s, cmd, memory, vlm, text, prompt, deadline, queued=False):
    # Planning consumes the same live YOLOX detections and persistent IDs shown
    # in the preview. The empty-table diff remains available as a diagnostic view.
    try:
        with s.vision_lock:
            original = read_camera(s).copy()
            found = local_detections(s, original)
        objs = found["object_map"]
        annotated = found["annotated"]
    except Exception as e:
        s.status = "idle"
        s.last = {"say": "实时物体识别暂不可用，先不执行动作。", "steps": [],
                  "error": f"{type(e).__name__}: {e}", "mode": "yolo"}
        return None
    try:
        p = dialogue.call(lambda: plan.make_plan(vlm, jpeg(annotated), prompt,
                          set(objs), set(CFG["drop_zones_mm"])), s.cancel,
                          timeout=deadline-time.monotonic())
    except plan.PlanError as e:
        s.status = "idle"
        s.last = {"say": "我没想明白，先不动。", "steps": [], "error": str(e)}
        return None
    if p.candidate:
        from .assisted import Proposal
        try:
            with s.vision_lock:
                tid = max(s.local_tracks.next_id, max(objs, default=0)+1)
                proposal = Proposal.create(p.candidate, original, tid)
                if not proposal.match(original, found["objects"]):
                    raise ValueError("候选框与已有编号冲突")
                current = read_camera(s)
                fresh = local_detections(s, current)
                item = proposal.match(current, fresh["objects"])
                if not item:
                    raise ValueError("目标移动、消失或与已有编号冲突")
                tid = max(tid, s.local_tracks.next_id)
                proposal.track_id = item["track_id"] = tid
                s.local_tracks.next_id = tid + 1
                s.proposal = proposal
            steps = plan.fallback_to_plan(p.candidate, tid).steps
            say = f"已定位{item['name']}，临时编号 #{tid}。"
            p = plan.validate(dict(say=say, steps=steps, focus=p.focus or item["name"]),
                              {tid}, set(CFG["drop_zones_mm"]))
            found = {"objects": [item]}
            objs = {tid: detection_object(item, current)}
            s.trace(f"GPT 辅助定位 · #{tid} {item['name']} · 图像匹配 {item['score']:.0%}")
        except ValueError as exc:
            s.status = "idle"
            s.last = {"mode": "gpt", "steps": [], "say": f"辅助定位未通过复核，{exc}，请重新摆放目标。"}
            return None
    target_id = next((step.get("target") for step in p.steps
                      if step.get("skill") in ("pick", "point")), None)
    target = None
    if target_id is not None:
        item = next(o for o in found["objects"] if o["track_id"] == target_id)
        step = next(v for v in p.steps if v["skill"] in ("pick", "point"))
        target = describe_target(s, item, objs[target_id], step)
    if s.cancel.is_set():
        raise dialogue.Cancelled()
    if queued and [v["skill"] for v in p.steps] != ["pick", "handover"]:
        s.last = {"say": p.say or "未找到可递送的目标", "steps": []}
        return None
    memory.remember(text, p.say, p.focus if target else "")
    s.last = {"focus": memory.focus, "say": p.say, "steps": p.steps, "mode": "gpt" if s.proposal else "yolo",
              "execution_mode": "mujoco" if cmd.simulate else "preview",
              "target_id": target_id, "target": target,
              "execution": "仅生成计划，未执行机械臂动作"}
    if not queued:
        s.status = "plan_ready" if p.steps else "idle"
    if cmd.simulate and p.steps:
        reason = "缺少抓取或指向目标"
        if target:
            xy = target["arm_xy_mm"]
            if cmd.virtual_table:
                # Project only into the simulated bench, never change arm coordinates.
                xy = virtual_xy(target["center_px"], s.frame_shape)
            goal = SimulationTarget(target_id, target["name"], tuple(target["center_px"]),
                                    tuple(xy), cmd.virtual_table)
            target["virtual_table"] = goal.virtual_table
            target["sim_goal_mm"] = list(goal.xy_mm)
            target["sim_source"] = ("virtual_table" if cmd.virtual_table else
                                    "calibration" if s.calibrated else "placeholder")
            reason = ""
            for axis, value in zip("xyz", (*xy, target["z_mm"])):
                lo, hi = CFG["workspace_mm"][axis]
                if not lo <= value <= hi:
                    reason = f"{axis.upper()}={value:.1f} mm，允许范围 {lo}～{hi} mm"
                    break
        if reason:
            s.status = "failed"
            s.last["execution"] = f"仿真未启动 · {reason}"
            s.last["say"] = "这次没动。"+reason
        else:
            s.status = "simulating"
            s.last["execution"] = "规划成功 · 正在复核目标"
            return goal
    return None


def run_queue(s, cmd, memory, vlm, items):
    completed = []
    try:
        for index, name in enumerate(items):
            s.queue = dict(items=items, index=index, completed=completed.copy())
            s.status = "planning"
            s.last = {"say": f"正在定位{name}", "steps": []}
            s.proposal = None
            s.sim_frame = None
            if s.cancel.is_set():
                raise dialogue.Cancelled()
            s.safety.check_stop()
            text = f"请把{name}递给我。"
            s.trace(f"顺序递送 {index+1}/{len(items)} · {name}")
            goal = prepare_action(s, cmd, memory, vlm, text, text,
                                  time.monotonic()+35, queued=True)
            if goal is None:
                raise ValueError(s.last.get("execution") or s.last.get("say") or "未能定位")
            if any(np.linalg.norm(np.subtract(goal.center_px, item["center"])) <= 15 for item in completed):
                raise ValueError("与已递送目标位置重复，请核对物品")
            run_simulation(s, goal, s.last["steps"], queued=True)
            if s.status in ("failed", "halted", "cancelled"):
                return
            completed.append(dict(name=name, id=goal.track_id, center=goal.center_px))
            s.queue = dict(s.queue, completed=completed.copy())
        s.last = dict(s.last, execution=f"全部 {len(items)} 件已完成仿真递送")
        s.status = "done"
    except (dialogue.Cancelled, Stopped):
        s.status = "halted" if s.safety.stop_file.exists() else "cancelled"
        s.last = dict(s.last, execution="已急停" if s.status == "halted" else "已取消后续递送")
    except Exception as exc:
        s.status = "failed"
        s.last = dict(s.last, execution=f"递送中止 · {name} · {exc}", error=str(exc))
    finally:
        s.trace(s.last.get("execution", "队列结束"))
        s.lock.release()


def virtual_xy(center, shape):
    h, w = shape[:2]
    u, v = center
    return (320 - 100 * v / h, 240 * (u / w - .5))


def describe_target(s, item, obj, step):
    point = step["skill"] == "point"
    xy = s.skills._xy(obj, 0 if point else step.get("height_mm"))
    plane = s.cal.to_arm(obj.center)
    z = CFG["z_mm"]["hover" if point else "pick"]
    if not np.isfinite([*plane, *xy]).all():
        raise HTTPException(400, "标定坐标无效")
    try:
        s.safety.check_point(*xy, z)
        inside = True
    except SafetyError:
        inside = False
    return {"id": item["track_id"], "name": item["name"], "score": item["score"],
            "source": item.get("source", "yolo"),
            "center_px": item["center"], "box_px": item["box"], "plane_xy_mm": plane,
            "arm_xy_mm": xy, "z_mm": z, "in_workspace": inside,
            "coordinate_status": "已加载标定文件" if s.calibrated else "尚未完成真实工作台标定"}


_viewer_lock = threading.Lock()
_viewer = None
_heartbeat = 0.0
_session = uuid4().hex


def desktop_request(request):
    if (not request.client or request.client.host not in ("127.0.0.1", "::1")
            or request.url.hostname not in ("localhost", "127.0.0.1", "::1")
            or request.headers.get("origin", str(request.base_url).rstrip("/")) != str(request.base_url).rstrip("/")
            or request.headers.get("x-hackflow") != "desktop"):
        raise HTTPException(403, "仅本机页面可打开预览")


@app.post("/api/simulation/viewer")
def open_viewer(request: Request):
    global _viewer, _heartbeat
    desktop_request(request)
    if os.name != "nt" and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        raise HTTPException(409, "桌面预览需要图形会话(未检测到 DISPLAY 或 WAYLAND_DISPLAY)")
    with _viewer_lock:
        if _viewer is None or _viewer.poll() is not None:
            _heartbeat = 0
            env = dict(os.environ, HACKFLOW_PORT=str(request.scope["server"][1]),
                       HACKFLOW_PYTHON=sys.executable, HACKFLOW_SESSION=_session)
            try:
                if os.name == "nt":
                    shell = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
                    _viewer = subprocess.Popen(
                        [str(shell), "-NoProfile", "-Command",
                         "& $env:HACKFLOW_PYTHON -u -m scripts.monitor_mujoco; exit $LASTEXITCODE"],
                        cwd=ROOT, env=env, creationflags=subprocess.CREATE_NEW_CONSOLE)
                else:
                    _viewer = subprocess.Popen([sys.executable, "-u", "-m", "scripts.monitor_mujoco"],
                                               cwd=ROOT, env=env)
            except OSError as exc:
                raise HTTPException(503, f"预览进程启动失败 · {exc}") from exc
        return {"pid": _viewer.pid}


@app.get("/api/simulation/viewer")
def viewer_status():
    code = _viewer.poll() if _viewer else 0
    return {"running": code is None, "ready": code is None and time.monotonic()-_heartbeat < 3,
            "exit_code": code}


@app.get("/api/simulation/pose")
def viewer_pose(request: Request):
    global _heartbeat
    if request.headers.get("x-viewer-session") != _session:
        raise HTTPException(409, "服务已重启")
    _heartbeat = time.monotonic()
    return state().pose


@app.get("/api/simulation/events")
def simulation_events(after: str = ""):
    s = state()
    with s.event_lock:
        events = list(s.events)
    for i, event in enumerate(reversed(events)):
        if event["id"] == after:
            return events[len(events)-i:]
    return events


@lru_cache(maxsize=1)
def cad_preview():
    import mujoco as mj
    from .simulation import cad_scene

    arm = cad_scene()
    with mj.Renderer(arm.model, height=360, width=480) as renderer:
        renderer.update_scene(arm.data, camera="side")
        return jpeg(cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR))


@app.get("/api/simulation/preview")
def simulation_preview():
    return Response(cad_preview(), media_type="image/jpeg")


@app.get("/api/simulation/frame")
def simulation_frame():
    frame = state().sim_frame
    if frame is None:
        raise HTTPException(404, "暂无仿真画面")
    return Response(frame, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


def run_simulation(s, target: SimulationTarget, steps, queued=False):
    import time
    from .simulation import simulate

    def report(label, rgb):
        if s.cancel.is_set():
            raise dialogue.Cancelled()
        s.sim_frame = jpeg(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        s.last = dict(s.last, execution="MuJoCo · " + label, frame_id=uuid4().hex)
        time.sleep(.1)

    try:
        if s.cancel.is_set():
            raise dialogue.Cancelled()
        s.safety.check_stop()
        with s.vision_lock:
            fresh = local_detections(s, read_camera(s))["objects"]
        match = next((o for o in fresh if o["track_id"] == target.track_id), None)
        if (not match or match["name"] != target.name or
                np.linalg.norm(np.subtract(match["center"], target.center_px)) > 15):
            raise ValueError("目标已消失或移动，请重新规划")
        s.trace(f"目标 #{target.track_id} · 复核通过 · 启动 MuJoCo")
        xy = target.xy_mm
        mode = "虚拟桌面" if target.virtual_table else ("标定映射" if s.calibrated else "占位映射")
        neighbors = []
        if target.virtual_table:
            for item in fresh:
                if item["track_id"] == target.track_id or item["name"] not in ("瓶子", "杯子", "酒杯"):
                    continue
                # The camera still sees objects already removed from this virtual bench.
                if queued and any(done["id"] == item["track_id"] and
                                  np.linalg.norm(np.subtract(done["center"], item["center"])) <= 15
                                  for done in s.queue["completed"]):
                    continue
                pos = virtual_xy(item["center"], s.frame_shape)
                neighbors.append({"id": item["track_id"], "name": item["name"], "xy": pos})
                s.trace(f"蓝色 #{item['track_id']} · XY ({pos[0]:.1f}, {pos[1]:.1f}) mm")
        s.last = dict(s.last, neighbors=neighbors)
        s.trace(f"{mode} · 仿真目标 XY ({xy[0]:.1f}, {xy[1]:.1f}) mm")
        measured = simulate(xy, steps, CFG, s.safety, report, telemetry=s.trace,
                            pose=lambda q: setattr(s, "pose", q), neighbors=neighbors)
        s.safety.check_stop()
        if s.cancel.is_set():
            raise dialogue.Cancelled()
        s.last = dict(s.last, execution="MuJoCo 执行成功", sim_xy_mm=measured)
        if not queued:
            s.status = "done"
    except dialogue.Cancelled:
        s.status = "halted" if s.safety.stop_file.exists() else "cancelled"
        s.last = dict(s.last, execution="已急停" if s.status=="halted" else "仿真任务已取消")
    except Exception as exc:
        s.last = dict(s.last, execution=f"仿真执行失败 · {exc}", error=str(exc))
        s.status = "halted" if isinstance(exc, Stopped) else "failed"
    finally:
        s.trace(s.last["execution"])
        if not queued:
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
