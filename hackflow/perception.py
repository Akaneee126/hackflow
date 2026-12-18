"""VA: background subtraction against an empty-table frame, plus Set-of-Mark labels."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Obj:
    id: int
    center: tuple[float, float]
    rect: tuple  # cv2.minAreaRect: ((cx, cy), (w, h), angle)
    area: float
    color: tuple[int, int, int]  # mean BGR inside the contour
    contour: np.ndarray

    def brief(self) -> dict:
        return {
            "id": self.id,
            "center_px": [round(self.center[0]), round(self.center[1])],
            "area_px": round(self.area),
            "color_bgr": [round(c) for c in self.color],
        }


def _lab(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)


def diff_mask(ref: np.ndarray, cur: np.ndarray, thresh: float = 18.0) -> np.ndarray:
    d = _lab(cur) - _lab(ref)
    d[..., 0] *= 0.5  # damp lightness so shadows count less
    mask = (np.sqrt((d ** 2).sum(axis=2)) > thresh).astype(np.uint8) * 255
    k = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)


def detect(ref: np.ndarray, cur: np.ndarray, thresh: float = 18.0,
           min_frac: float = 0.001, max_frac: float = 0.4) -> list[Obj]:
    mask = diff_mask(ref, cur, thresh)
    return analyze_mask(mask, cur, min_frac, max_frac)[0]


def analyze_mask(mask, cur, min_frac, max_frac):
    small = large = 0
    total = mask.shape[0] * mask.shape[1]
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    objs: list[Obj] = []
    for c in contours:
        area = cv2.contourArea(c)
        if not area or area < min_frac * total:
            small += 1
            continue
        if area > max_frac * total:
            large += 1
            continue
        m = cv2.moments(c)
        center = (m["m10"] / m["m00"], m["m01"] / m["m00"])
        fill = np.zeros(mask.shape, np.uint8)
        cv2.drawContours(fill, [c], -1, 255, -1)
        color = tuple(cv2.mean(cur, mask=fill)[:3])
        objs.append(Obj(0, center, cv2.minAreaRect(c), area, color, c))
    objs.sort(key=lambda o: o.center[0])  # stable left-to-right ids
    for i, o in enumerate(objs, 1):
        o.id = i
    return objs, small, large


def annotate(img: np.ndarray, objs: list[Obj]) -> np.ndarray:
    out = img.copy()
    for o in objs:
        cv2.drawContours(out, [o.contour], -1, (0, 255, 0), 2)
        x, y, _, _ = cv2.boundingRect(o.contour)
        label = str(o.id)
        (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
        y0 = max(y - th - base, 0)
        cv2.rectangle(out, (x, y0), (x + tw + 6, y0 + th + base + 4), (255, 255, 255), -1)
        cv2.putText(out, label, (x + 3, y0 + th + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)
    return out
