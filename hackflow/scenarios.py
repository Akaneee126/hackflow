"""Fun scenarios: 酒桌文化 (toast) and 鱼头对准 (fish-head align).

Pure helpers only. Motion goes through the Arm interface (SafeArm in production),
so workspace, speed and STOP-file checks still apply.
"""
from __future__ import annotations

import math

DEFAULTS = {
    "toast": {"margin_mm": 25.0, "max_step_mm": 15.0, "ticks": 12, "max_missing": 3,
              "approach_mm": 60.0},
    "face_target": {"max_tool_rad": 1.57},
}


class ScenarioError(Exception):
    pass


def settings(cfg: dict, name: str) -> dict:
    return {**DEFAULTS[name], **cfg.get("scenarios", {}).get(name, {})}


def _overlap(a, b) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return max(w, 0) * max(h, 0)


def held_bottles(objects: list[dict], pad: float = 0.1) -> list[tuple[dict, dict]]:
    """(bottle, person) pairs where a 瓶子 box touches a 人 box.

    COCO has no hand class, so this is a heuristic: the person box is padded by
    `pad` of its size and any overlap with the bottle box counts as holding.
    """
    people = [o for o in objects if o["name"] == "人"]
    out = []
    for b in (o for o in objects if o["name"] == "瓶子"):
        for p in people:
            x1, y1, x2, y2 = p["box"]
            dx, dy = (x2 - x1) * pad, (y2 - y1) * pad
            if _overlap(b["box"], (x1 - dx, y1 - dy, x2 + dx, y2 + dy)) > 0:
                out.append((b, p))
                break
    return out


def toast_height(requested: float, other_cup_z: float, z_range: tuple[float, float],
                 margin: float, previous: float | None = None, max_step: float = 15.0) -> float:
    """Cup height that follows the other cup but stays at least `margin` below it.

    Rate limiting never lets the result rise above the ceiling, so a fast drop of
    the other cup is followed at once while a rise is followed gradually.
    Raises ScenarioError when staying below is impossible inside the workspace.
    """
    lo, hi = z_range
    ceiling = other_cup_z - margin
    if ceiling < lo:
        raise ScenarioError(f"对方杯口太低（{other_cup_z:.0f} mm），无法保持更低")
    goal = min(requested, ceiling, hi)
    goal = max(goal, lo)
    if previous is not None and goal > previous:
        goal = min(goal, previous + max_step)
    return min(goal, ceiling)


def bearing(src: tuple[float, float], dst: tuple[float, float]) -> float:
    """Direction from src to dst in table coordinates, rad in (-pi, pi]."""
    return math.atan2(dst[1] - src[1], dst[0] - src[0])


def wrap(angle: float) -> float:
    a = math.fmod(angle + math.pi, 2 * math.pi)
    if a <= 0:
        a += 2 * math.pi
    return a - math.pi


def head_rotation(head_dir: float, target_dir: float, limit: float) -> float:
    """Smallest signed rotation turning head_dir onto target_dir, clamped to ±limit.

    Raises ScenarioError if the needed turn exceeds the limit, so the arm never
    pretends to have aligned.
    """
    delta = wrap(target_dir - head_dir)
    if abs(delta) > limit:
        raise ScenarioError(f"需要转 {math.degrees(delta):.0f}°，超出工具转角上限 {math.degrees(limit):.0f}°")
    return delta


def head_direction(rect, head_sign: int = 1) -> float:
    """Head direction (rad, image frame) from a cv2.minAreaRect ((cx,cy),(w,h),angle).

    The long side is taken as the fish's body axis; head_sign=-1 flips it when the
    head is at the other end. Which end is the head must come from the VLM or user.
    """
    (_, _), (w, h), ang = rect
    a = math.radians(ang if w >= h else ang + 90.0)
    return wrap(a + (0.0 if head_sign >= 0 else math.pi))


DEMO_OTHER_CUP_MM = (140, 120, 90, 60, 90, 130, 150, 110, 80, 100, 120, 100)


def plan_scenario(kind: str, items: list[dict], objs: dict, cal, cfg: dict, safety, sleep=lambda s: None) -> dict:
    """Dry-run a scenario against detections on a recording arm. Never touches hardware.

    The other cup's height is not observable from the top camera, so it comes from the
    demo profile (cfg scenarios.toast.demo_other_cup_mm) until a side camera exists.
    """
    from .arm import FakeArm, SafeArm
    from .skills import Skills
    fake = FakeArm()
    skills = Skills(SafeArm(fake, safety), cal, cfg, sleep=sleep)
    people = [o for o in items if o["name"] == "人"]
    if kind == "toast":
        pairs = held_bottles(items)
        if not pairs:
            raise ScenarioError("没有识别到被人手握住的瓶子")
        bottle, person = pairs[0]
        cups = [o for o in items if o["name"] in ("酒杯", "杯子")
                and _overlap(o["box"], person["box"]) == 0]
        if not cups:
            raise ScenarioError("桌面上没有可抓取的酒杯")
        cup = cups[0]
        profile = list(settings(cfg, "toast").get("demo_other_cup_mm", DEMO_OTHER_CUP_MM))
        it = iter(profile)
        heights = skills.toast(objs[cup["track_id"]], cal.to_arm(tuple(bottle["center"]), 100.0),
                               lambda: next(it, None))
        say = "酒桌文化：杯子始终低于对方，对方升降我跟随。"
        extra = {"other_cup_mm": profile[:len(heights)], "arm_cup_mm": [round(h, 1) for h in heights],
                 "other_cup_source": "demo_profile"}
    elif kind == "face_target":
        if not people:
            raise ScenarioError("没有识别到目标人物")
        things = [o for o in items if o["name"] != "人"]
        if not things:
            raise ScenarioError("桌面上没有可对准的物体")
        thing = things[0]
        delta = skills.face_target(objs[thing["track_id"]], people[0]["center"])
        say = f"鱼头对准：把{thing['name']}的头转向{delta * 57.2958:.0f}°对准目标人物。"
        extra = {"rotation_deg": round(delta * 57.2958, 1), "target": thing["name"]}
    else:
        raise ScenarioError(f"未知场景 {kind}")
    return {"mode": "scenario", "scenario": kind, "say": say, "steps": [], "execution_mode": "preview",
            "plan": [list(e) for e in fake.log], **extra}
