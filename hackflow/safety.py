"""Workspace limits, speed cap, and a stop-file e-stop."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


class SafetyError(Exception):
    pass


class Stopped(Exception):
    pass


@dataclass
class Safety:
    x: tuple[float, float]
    y: tuple[float, float]
    z: tuple[float, float]
    max_speed: float
    stop_file: Path

    @classmethod
    def from_config(cls, cfg: dict) -> "Safety":
        ws = cfg["workspace_mm"]
        return cls(tuple(ws["x"]), tuple(ws["y"]), tuple(ws["z"]),
                   cfg["max_speed_mm_s"], Path(cfg["stop_file"]))

    def check_stop(self) -> None:
        if self.stop_file.exists():
            raise Stopped(f"stop file {self.stop_file} present")

    def check_point(self, x: float, y: float, z: float) -> None:
        for name, v, (lo, hi) in (("x", x, self.x), ("y", y, self.y), ("z", z, self.z)):
            if not lo <= v <= hi:
                raise SafetyError(f"{name}={v:.1f} outside [{lo}, {hi}]")

    def clamp_speed(self, speed: float) -> float:
        return min(speed, self.max_speed)
