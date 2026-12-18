"""Pixel -> arm-base XY on the table plane (homography), with object-height correction."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class Calibration:
    H: np.ndarray  # 3x3, maps table-plane pixels to arm XY in mm
    center_px: tuple[float, float]  # pixel right under the camera
    cam_height_mm: float  # camera height above the table

    def to_arm(self, px: tuple[float, float], height_mm: float = 0.0) -> tuple[float, float]:
        if not 0 <= height_mm < self.cam_height_mm:
            raise ValueError(f"object height {height_mm} outside [0, {self.cam_height_mm})")
        # The camera sees the top face; pull it back toward the nadir to the table footprint.
        k = 1.0 - height_mm / self.cam_height_mm
        u = self.center_px[0] + (px[0] - self.center_px[0]) * k
        v = self.center_px[1] + (px[1] - self.center_px[1]) * k
        p = self.H @ np.array([u, v, 1.0])
        return float(p[0] / p[2]), float(p[1] / p[2])

    def save(self, path: str | Path) -> None:
        data = {"H": self.H.tolist(), "center_px": list(self.center_px),
                "cam_height_mm": self.cam_height_mm}
        Path(path).write_text(json.dumps(data, indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "Calibration":
        d = json.loads(Path(path).read_text())
        return cls(np.array(d["H"], dtype=np.float64), tuple(d["center_px"]), d["cam_height_mm"])


def fit(px_pts, arm_pts, center_px, cam_height_mm) -> tuple[Calibration, float]:
    """Fit from table-height point pairs. Returns (calibration, rms error in mm)."""
    px = np.asarray(px_pts, np.float64)
    arm = np.asarray(arm_pts, np.float64)
    if len(px) < 4 or len(px) != len(arm):
        raise ValueError("need >= 4 matching point pairs")
    method = cv2.RANSAC if len(px) >= 6 else 0
    H, _ = cv2.findHomography(px, arm, method, 5.0)
    if H is None:
        raise ValueError("homography fit failed")
    cal = Calibration(H, tuple(center_px), cam_height_mm)
    err = [np.hypot(*(np.array(cal.to_arm(tuple(p))) - a)) for p, a in zip(px, arm)]
    return cal, float(np.sqrt(np.mean(np.square(err))))
