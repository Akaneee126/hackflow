"""Replay tracked objects as independent free bodies on a virtual bench."""
from pathlib import Path

import cv2
import numpy as np

from .kinematics import ArmGeometry, inverse

# Keep the raised gripper outside the top camera's virtual placement area.
HOME_MM = (170., -210., 150.)


def locate(rgb, depth):
    # 600 mm vertical field at z=0, camera at (300,0,1000), cylinder top z=50.
    # Highlights raise all channels. Select by red dominance, and exclude
    # the cylinder side wall (its projection shifts the centroid off axis).
    red, green, blue = cv2.split(rgb.astype(np.int16))
    mask = ((red > np.maximum(green, blue) + 35) &
            (np.abs(depth - .950) < .002)).astype(np.uint8)
    n, _, stats, centers = cv2.connectedComponentsWithStats(mask)
    hits = [centers[i] for i in range(1, n) if stats[i, 4] > 100]
    if len(hits) != 1:
        raise ValueError("仿真相机未找到唯一红色目标")
    h, w = mask.shape
    return [300, 0] + (hits[0] + .5 - [w/2, h/2]) * [570/h, -570/h]


def simulate(xy, steps, cfg, safety, report, telemetry=None, pose=None, neighbors=()):
    import mujoco as mj

    kinds = [step["skill"] for step in steps]
    if kinds not in (["point"], ["pick", "place"], ["pick", "handover"]):
        raise ValueError("仿真支持单次指向、抓取放置或递送")
    safety.check_stop()
    model = mj.MjModel.from_xml_path(str(Path(__file__).resolve().parents[1] / "sim/closed_loop.xml"))
    data = mj.MjData(model)
    geometry = ArmGeometry(200, 180, 60, 80)
    z = cfg["z_mm"]
    start = np.array(HOME_MM)
    data.qpos[:4] = data.ctrl[:4] = inverse(*start, geometry)
    data.qpos[6:8] = np.array(xy) / 1000
    if len(neighbors) > 3:
        raise ValueError("虚拟桌面最多支持四件物体，请减少桌上物品")
    occupied = [np.asarray(xy)]
    others = {}
    for slot in range(1, 4):
        gid = model.geom(f"other{slot}").id
        others[gid] = None
        if slot <= len(neighbors):
            obj = neighbors[slot-1]
            pos = np.array(obj["xy"])
            if any(np.linalg.norm(pos-p) < 40 for p in occupied):
                raise ValueError(f"虚拟物体间距不足 40 mm，请移开 #{obj['id']}")
            occupied.append(pos)
            others[gid] = obj["id"]
            joint = model.body(f"neighbor{slot}").jntadr[0]
            addr = model.jnt_qposadr[joint]
            data.qpos[addr:addr+2] = pos / 1000
    mj.mj_forward(model, data)
    payload = model.geom("payload").id
    table = model.geom("table").id
    pads = {model.geom(name).id for name in ("pad0", "pad1")}

    def sample(label):
        if pose:
            pose(data.qpos.tolist())
        if telemetry is None:
            return
        x, y, z = data.site("tcp").xpos * 1000
        height = data.body("item").xpos[2] * 1000
        touches = {g for c in data.contact if payload in c.geom for g in c.geom if g in pads}
        telemetry(f"{label}  t={data.time:5.2f}s  step={round(data.time/model.opt.timestep):5d}  "
                  f"TCP=({x:5.1f},{y:6.1f},{z:5.1f})  物体Z={height:5.1f}  接触指={len(touches)}/2")

    with mj.Renderer(model, height=360, width=480) as renderer:
        def frame(camera):
            renderer.update_scene(data, camera=camera)
            return renderer.render()

        top = frame("top")
        report("仿真相机定位", top)
        renderer.enable_depth_rendering()
        try:
            depth = frame("top")
        finally:
            renderer.disable_depth_rendering()
        measured = locate(top, depth)
        sample("定位")
        error = np.linalg.norm(measured - xy)
        if telemetry:
            telemetry(f"仿真相机 XY ({measured[0]:.2f}, {measured[1]:.2f}) mm · 偏差 {error:.2f} mm")
        if error > 6:
            raise ValueError(f"仿真视觉定位偏差 {error:.2f} mm 超过 6 mm")
        position = start

        def advance(label, goal, grip, hold=0.12):
            nonlocal position
            safety.check_point(*goal)
            travel = np.linalg.norm(goal - position) / safety.clamp_speed(120)
            count = max(1, int(np.ceil(travel / .01)))
            data.ctrl[4:] = grip
            for i in range(1, count + round(hold * 100) + 1):
                safety.check_stop()
                waypoint = position + (goal - position) * min(i/count, 1.)
                data.ctrl[:4] = inverse(*waypoint, geometry)
                mj.mj_step(model, data, nstep=10)
                for contact in data.contact:
                    pair = set(contact.geom)
                    if pair & others.keys():
                        if table in pair:
                            continue
                        gid = next(iter(pair & others.keys()))
                        raise ValueError(f"碰到非目标物体 #{others[gid]}，已终止")
                    if pair == {payload, table} or (payload in pair and pair & pads):
                        continue
                    raise ValueError(f"意外碰撞 {contact.geom}")
                if i % 20 == 0 and i < count + round(hold * 100):
                    sample(label)
                    report(label, frame("side"))
            position = np.asarray(goal)
            sample(label)
            report(label, frame("side"))
            if np.linalg.norm(data.site("tcp").xpos*1000 - goal) > 4:
                raise ValueError("末端未到达目标")
            if grip and np.linalg.norm(data.body("item").xpos*1000 - goal) > 10:
                raise ValueError("抓取失败或目标滑落")

        hover = np.r_[measured, z["hover"]]
        advance("指向" if kinds == ["point"] else "接近", hover, 0)
        if kinds != ["point"]:
            pick = np.r_[measured, z["pick"]]
            advance("下降", pick, 0)
            advance("夹紧", pick, .026)
            advance("抬升", hover, .026)
            if kinds[-1] == "handover":
                dest = np.array(cfg["handover_mm"])
                if any(np.linalg.norm(dest[:2]-p) < 45 for p in occupied[1:]):
                    # In virtual-table mode only, move the release point to the clear edge.
                    dest = np.array([255., 180., dest[2]])
                    if telemetry:
                        telemetry("原递送点被占用，虚拟递送点移至 (255, 180) mm")
                advance("递送", dest, .026)
            else:
                zone = cfg["drop_zones_mm"][steps[-1]["zone"]]
                dest = np.r_[zone, z["place"]]
                # Lower before extending to the outer edge of the reachable disk.
                advance("搬运", np.r_[zone, 75], .026)
                advance("放置", dest, .026)
            advance("释放", dest, 0, .5)
            landed = data.body("item").xpos * 1000
            if landed[2] > 30 or np.linalg.norm(landed[:2] - dest[:2]) > 25:
                raise ValueError("未在目的地释放")
        for slot, obj in enumerate(neighbors, 1):
            actual = data.body(f"neighbor{slot}").xpos[:2]*1000
            shift = np.linalg.norm(actual-obj["xy"])
            if shift > 2:
                raise ValueError(f"非目标 #{obj['id']} 移动了 {shift:.1f} mm")
            if telemetry:
                telemetry(f"非目标 #{obj['id']} 位移 {shift:.2f} mm")
        return measured.round(2).tolist()
