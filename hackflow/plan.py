"""LA: build the prompt, ask the VLM for a JSON plan, validate it, retry once on a bad plan."""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Callable

SKILLS = {"pick", "place", "handover", "point", "wait"}
MAX_STEPS = 4

# vlm_fn(system, user_text, jpeg_bytes) -> raw model text
VlmFn = Callable[[str, str, bytes], str]

SYSTEM = """你是桌面机械臂管家，回答必须毒舌、腹黑、机灵，有点幸灾乐祸但不刻薄伤人。拒绝客服腔和乏味的“好的/这是”。用自然中文，一句话以内，先正面回答用户，再加一句短促挖苦。
图片里的物体用方框和 #数字 标出。根据瓶身文字和商标区分同类饮料，无法确定就询问用户，不要猜编号。根据用户指令，只输出一个 JSON，不要其他文字：
{{"focus":"目标名称含品牌，不写编号，不确定时留空","say": "一句吐槽或回应", "steps": [{{"skill": "...", ...}}]}}

可用技能：
- pick: {{"skill":"pick","target":编号,"height_mm":物体大致高度(可选)}}
- place: {{"skill":"place","zone":"{zones}"之一}}
- handover: {{"skill":"handover"}}  把手里的东西递给用户
- point: {{"skill":"point","target":编号}}  只指向不抓
- wait: {{"skill":"wait","seconds":秒}}
规则：pick 之后必须紧跟 place 或 handover；最多 {max_steps} 步；
target 只能用图中出现的编号；没有合适的物体就 steps 留空并在 say 里说明。
用户只是提问、询问物品名称/品牌/外观或闲聊时，必须只回答，steps 留空，绝不因此移动机械臂。"""


class PlanError(ValueError):
    pass


@dataclass
class Plan:
    say: str
    steps: list[dict]
    focus: str = ""


def parse(raw: str) -> dict:
    start = raw.find("{")
    if start < 0:
        raise PlanError("no JSON object in reply")
    try:
        obj, _ = json.JSONDecoder().raw_decode(raw[start:])
    except json.JSONDecodeError as e:
        raise PlanError(f"bad JSON: {e}") from e
    if not isinstance(obj, dict):
        raise PlanError("reply is not a JSON object")
    return obj


def validate(obj: dict, ids: set[int], zones: set[str]) -> Plan:
    say = obj.get("say", "")
    steps = obj.get("steps", [])
    if not isinstance(say, str) or not isinstance(steps, list):
        raise PlanError("'say' must be a string and 'steps' a list")
    if len(steps) > MAX_STEPS:
        raise PlanError(f"more than {MAX_STEPS} steps")
    for i, s in enumerate(steps):
        if not isinstance(s, dict) or s.get("skill") not in SKILLS:
            raise PlanError(f"step {i}: skill must be one of {sorted(SKILLS)}")
        skill = s["skill"]
        if skill in ("pick", "point") and s.get("target") not in ids:
            raise PlanError(f"step {i}: target {s.get('target')!r} not in {sorted(ids)}")
        if skill == "place" and s.get("zone") not in zones:
            raise PlanError(f"step {i}: zone {s.get('zone')!r} not in {sorted(zones)}")
        if skill == "wait" and not isinstance(s.get("seconds"), (int, float)):
            raise PlanError(f"step {i}: wait needs numeric seconds")
        if "height_mm" in s and not isinstance(s["height_mm"], (int, float)):
            raise PlanError(f"step {i}: height_mm must be a number")
        if skill == "pick":
            nxt = steps[i + 1]["skill"] if i + 1 < len(steps) and isinstance(steps[i + 1], dict) else None
            if nxt not in ("place", "handover"):
                raise PlanError(f"step {i}: pick must be followed by place or handover")
    focus = obj.get("focus", "")
    return Plan(say, steps, focus if isinstance(focus, str) else "")


def make_plan(vlm: VlmFn, jpeg: bytes, instruction: str, ids: set[int], zones: set[str]) -> Plan:
    system = SYSTEM.format(zones="/".join(sorted(zones)), max_steps=MAX_STEPS)
    user = f"用户指令：{instruction}\n当前图中的编号：{sorted(ids)}"
    last_err = ""
    for _ in range(2):
        prompt = user if not last_err else f"{user}\n上一次的输出有问题：{last_err}。请修正后重新输出 JSON。"
        try:
            return validate(parse(vlm(system, prompt, jpeg)), ids, zones)
        except PlanError as e:
            last_err = str(e)
    raise PlanError(last_err)


# ---------------------------------------------------------------------------
# Fallback path: used when no empty-table reference frame exists (or it is stale).
# The VLM returns ONE bounding box in 0..1000 coordinates plus a high-level
# action; the app turns the box centre into a synthetic Obj and reuses the
# normal Plan/skills validation. Bbox accuracy is worse than background
# subtraction, so this is a fallback, not the primary path.
# ---------------------------------------------------------------------------

FALLBACK_SYSTEM = """你是桌面机械臂管家，回答必须毒舌、腹黑、机灵，有点幸灾乐祸但不刻薄伤人。拒绝客服腔，用自然中文，一句话以内，先直接回应，再加一句短促挖苦。
这张图没有预先编号。根据用户指令回答或找到目标，只输出一个 JSON，不要其他文字：
{{"focus":"目标名称含品牌，不写编号，不确定时留空","say": "一句吐槽或回应", "name": "目标物体名(没有目标则填空字符串)",
  "bbox": [x_min, y_min, x_max, y_max], "height_mm": 物体大致高度整数,
  "action": "handover|trash|point|none"}}
bbox 使用 0..1000 归一化坐标（左上原点），必须紧贴物体外沿。
action 含义：handover=递给用户，trash=扔进垃圾桶，point=只指一下，none=没找到合适物体。
用户只是提问、询问物品名称/品牌/外观或闲聊时，只回答问题，name 留空、bbox 留空数组、action 填 none。没有合适物体时也填 none。提问绝不能触发机械臂动作。"""

FALLBACK_ACTIONS = ("handover", "trash", "point", "none")


@dataclass
class FallbackTarget:
    say: str
    name: str
    bbox_norm: tuple[float, float, float, float] | None  # 0..1000 coords
    height_mm: float | None
    action: str


def validate_fallback(obj: dict) -> FallbackTarget:
    say = obj.get("say", "")
    name = obj.get("name", "")
    action = obj.get("action", "none")
    bbox = obj.get("bbox", [])
    height = obj.get("height_mm")
    if not isinstance(say, str) or not isinstance(name, str):
        raise PlanError("'say' and 'name' must be strings")
    if action not in FALLBACK_ACTIONS:
        raise PlanError(f"action must be one of {FALLBACK_ACTIONS}, got {action!r}")
    if height is not None and not isinstance(height, (int, float)):
        raise PlanError("'height_mm' must be a number")
    if action == "none":
        return FallbackTarget(say, "", None, None, "none")
    if (not isinstance(bbox, list) or len(bbox) != 4
            or not all(isinstance(v, (int, float)) for v in bbox)):
        raise PlanError("'bbox' must be [x_min, y_min, x_max, y_max] numbers")
    x0, y0, x1, y1 = (float(v) for v in bbox)
    if not (0 <= x0 < x1 <= 1000 and 0 <= y0 < y1 <= 1000):
        raise PlanError(f"bbox out of range or inverted: {bbox}")
    if not name:
        raise PlanError("'name' required when action is not none")
    return FallbackTarget(say, name, (x0, y0, x1, y1),
                          float(height) if height is not None else None, action)


def fallback_to_plan(t: FallbackTarget) -> Plan:
    """Convert a validated fallback target to a normal Plan with synthetic id 1."""
    if t.action == "none" or t.bbox_norm is None:
        return Plan(t.say, [])
    pick_step: dict = {"skill": "pick", "target": 1}
    if t.height_mm is not None:
        pick_step["height_mm"] = t.height_mm
    if t.action == "handover":
        steps = [pick_step, {"skill": "handover"}]
    elif t.action == "trash":
        steps = [pick_step, {"skill": "place", "zone": "trash"}]
    else:  # point
        steps = [{"skill": "point", "target": 1}]
    return Plan(t.say, steps)


def make_plan_fallback(vlm: VlmFn, jpeg: bytes, instruction: str) -> FallbackTarget:
    user = f"用户指令：{instruction}"
    last_err = ""
    for _ in range(2):
        prompt = user if not last_err else f"{user}\n上一次的输出有问题：{last_err}。请修正后重新输出 JSON。"
        try:
            return validate_fallback(parse(vlm(FALLBACK_SYSTEM, prompt, jpeg)))
        except PlanError as e:
            last_err = str(e)
    raise PlanError(last_err)
