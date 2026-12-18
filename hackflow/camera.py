"""Camera sources behind one interface: read() -> BGR uint8 image."""
from __future__ import annotations

import sys
import threading
import time

import cv2
import numpy as np


class Camera:
    def __init__(self):
        self.paused = False

    def read(self) -> np.ndarray:
        raise NotImplementedError

    def close(self) -> None:
        pass

    def pause(self) -> None:
        self.paused = True

    def resume(self) -> None:
        self.paused = False


class WebcamCamera(Camera):
    """A background thread keeps draining the device and read() returns the newest frame.

    Reading on demand returned black frames: DirectShow emits empty frames (each a ~1 s
    timeout) while warming up or when polled sparsely, and cv2.VideoCapture is not
    thread-safe, while the web app reads from several request threads.
    """

    def __init__(self, index: int = 0, width: int = 1280, height: int = 720,
                 mjpg: bool = False):
        self.paused = False
        backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
        self.cap = cv2.VideoCapture(index, backend)
        if not self.cap.isOpened():
            raise RuntimeError(f"cannot open webcam {index}")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if mjpg:
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self._lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        deadline = time.time() + 5
        while self._frame is None and time.time() < deadline:
            time.sleep(0.02)
        if self._frame is None:
            self.close()
            raise RuntimeError(f"webcam {index} produced no non-black frame in 5 s")

    def _loop(self) -> None:
        while not self._stop.is_set():
            if self.paused:
                time.sleep(0.05)
                continue
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.05)
                continue
            # Skip black frames only during warm-up; afterwards a dark scene is real.
            if self._frame is None and frame.max() == 0:
                continue
            with self._lock:
                self._frame = frame

    def read(self) -> np.ndarray:
        with self._lock:
            return self._frame.copy()

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2)
        self.cap.release()


class ImageCamera(Camera):
    """Always returns the same image. For offline tests and demos."""

    def __init__(self, path: str):
        self.paused = False
        img = cv2.imread(path)
        if img is None:
            raise RuntimeError(f"cannot read image {path}")
        self.img = img

    def read(self) -> np.ndarray:
        return self.img.copy()


def open_camera(spec: str) -> Camera:
    """spec: webcam:<index>, cs016:<index>, hik:<index>, or image:<path>."""
    kind, _, arg = spec.partition(":")
    if kind == "webcam":
        return WebcamCamera(int(arg or 0))
    if kind in ("cs016", "hik", "uvc"):
        return WebcamCamera(int(arg or 1), width=1440, height=1080, mjpg=True)
    if kind == "mvs":
        from .mvs_camera import MvsCamera
        return MvsCamera(int(arg or 0))
    if kind == "image":
        return ImageCamera(arg)
    raise ValueError(f"unknown camera spec: {spec}")
