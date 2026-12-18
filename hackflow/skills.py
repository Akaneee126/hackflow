"""RA: hand-written skills. The VLM only picks which skill to call and with what arguments."""
from __future__ import annotations

import time

from .arm import Arm
from .calibration import Calibration
from .perception import Obj

SPEED = 100.0  # mm/s, further capped by Safety
MAX_OBJECT_HEIGHT = 150.0


class Skills:
    def __init__(self, arm: Arm, cal: Calibration, cfg: dict, sleep=time.sleep):
        self.arm = arm
        self.cal = cal
        self.cfg = cfg
        self.z = cfg["z_mm"]
        self.sleep = sleep

    def _xy(self, obj: Obj, height_mm: float | None) -> tuple[float, float]:
        h = self.cfg["object_heights_mm"]["default"] if height_mm is None else height_mm
        return self.cal.to_arm(obj.center, min(max(h, 0.0), MAX_OBJECT_HEIGHT))

    def pick(self, obj: Obj, height_mm: float | None = None) -> None:
        x, y = self._xy(obj, height_mm)
        self.arm.move_to(x, y, self.z["hover"], SPEED)
        self.arm.move_to(x, y, self.z["pick"], SPEED / 2)
        self.arm.grip(True)
        self.arm.move_to(x, y, self.z["hover"], SPEED / 2)

    def place(self, zone: str) -> None:
        x, y = self.cfg["drop_zones_mm"][zone]
        self.arm.move_to(x, y, self.z["hover"], SPEED)
        self.arm.move_to(x, y, self.z["place"], SPEED / 2)
        self.arm.grip(False)
        self.arm.move_to(x, y, self.z["hover"], SPEED / 2)

    def handover(self, hold_s: float = 3.0) -> None:
        x, y, z = self.cfg["handover_mm"]
        self.arm.move_to(x, y, z, SPEED)
        self.sleep(hold_s)
        self.arm.grip(False)

    def point(self, obj: Obj) -> None:
        x, y = self._xy(obj, 0.0)
        self.arm.move_to(x, y, self.z["hover"], SPEED)

    def run(self, steps: list[dict], objs: dict[int, Obj], verify_pick=None) -> None:
        """verify_pick(obj) -> bool, checked right after pick (real arm only).

        On failure the pick is retried ONCE. The retry is a re-grip at the same
        coordinates: with a gripper this mostly helps when the first close missed
        the object edge; it cannot fix a systematically wrong XY, which is a
        calibration problem, not a retry problem.
        """
        for s in steps:
            k = s["skill"]
            if k == "pick":
                obj = objs[s["target"]]
                self.pick(obj, s.get("height_mm"))
                if verify_pick is not None and not verify_pick(obj):
                    self.pick(obj, s.get("height_mm"))
            elif k == "place":
                self.place(s["zone"])
            elif k == "handover":
                self.handover()
            elif k == "point":
                self.point(objs[s["target"]])
            elif k == "wait":
                self.sleep(min(float(s["seconds"]), 10.0))
        self.arm.home()
