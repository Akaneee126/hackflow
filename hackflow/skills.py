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

    def toast(self, cup: Obj, bottle_xy, other_z, cup_height_mm: float | None = None,
              requested_z: float | None = None) -> list[float]:
        """酒桌文化: grab the cup, clink with the held bottle, always lower than the other cup.

        other_z() returns the other cup's height in mm (or None when not seen). The arm
        cup follows it up and down but stays `margin_mm` below. Returns the heights used.
        """
        from . import scenarios as sc
        cfg = sc.settings(self.cfg, "toast")
        zr = tuple(self.cfg["workspace_mm"]["z"])
        self.pick(cup, cup_height_mm)
        bx, by = bottle_xy
        d = max((bx * bx + by * by) ** .5, 1e-6)
        k = max(d - cfg["approach_mm"], 0.0) / d  # stop short of the bottle, toward the base
        x, y = bx * k, by * k
        want = self.z["hover"] if requested_z is None else requested_z
        prev, used, missing = None, [], 0
        for _ in range(int(cfg["ticks"])):
            oz = other_z()
            if oz is None:
                missing += 1
                if missing > cfg["max_missing"]:
                    raise sc.ScenarioError("看不到对方的杯子，停止碰杯")
                continue
            missing = 0
            z = sc.toast_height(want, oz, zr, cfg["margin_mm"], prev, cfg["max_step_mm"])
            self.arm.move_to(x, y, z, SPEED / 2)
            prev = z
            used.append(z)
            self.sleep(0.1)
        if not used:
            raise sc.ScenarioError("没有得到对方杯子的高度")
        self.arm.home()
        return used

    def face_target(self, obj: Obj, person_px, head_sign: int = 1,
                    height_mm: float | None = None) -> float:
        """鱼头对准: pick the object, turn its head end toward the person, put it back.

        The head is the long axis of the object's minAreaRect (head_sign=-1 for the
        other end). Returns the tool rotation in rad.
        """
        import math
        from . import scenarios as sc
        cfg = sc.settings(self.cfg, "face_target")
        h = min(max(self.cfg["object_heights_mm"]["default"] if height_mm is None else height_mm, 0.0),
                MAX_OBJECT_HEIGHT)
        c = self.cal.to_arm(obj.center, h)
        d = sc.head_direction(obj.rect, head_sign)
        tip = (obj.center[0] + 40 * math.cos(d), obj.center[1] + 40 * math.sin(d))
        head_dir = sc.bearing(c, self.cal.to_arm(tip, h))
        target_dir = sc.bearing(c, self.cal.to_arm(tuple(person_px), 0.0))
        delta = sc.head_rotation(head_dir, target_dir, cfg["max_tool_rad"])
        self.pick(obj, height_mm)
        self.arm.rotate_tool(delta)
        x, y = c
        self.arm.move_to(x, y, self.z["place"], SPEED / 2)
        self.arm.grip(False)
        self.arm.move_to(x, y, self.z["hover"], SPEED / 2)
        self.arm.rotate_tool(0.0)
        self.arm.home()
        return delta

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
