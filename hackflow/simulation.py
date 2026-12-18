"""Single selected track replayed as a free rigid body on a calibrated virtual bench."""
from pathlib import Path

import cv2
import numpy as np

from .kinematics import ArmGeometry, inverse


def locate(rgb):
    # 600 mm vertical field at z=0, camera at (300,0,1000), cylinder top z=50.
    mask = cv2.inRange(rgb, (110, 0, 0), (255, 95, 85))
    n, _, stats, centers = cv2.connectedComponentsWithStats(mask)
    hits = [centers[i] for i in range(1, n) if stats[i, 4] > 100]
    if len(hits) != 1:
        raise ValueError("仿真相机未找到唯一红色目标")
    h, w = mask.shape
    return [300, 0] + (hits[0] + .5 - [w/2, h/2]) * [570/h, -570/h]


def simulate(xy, steps, cfg, safety, report):
    import mujoco as mj

    kinds = [step["skill"] for step in steps]
    if kinds not in (["point"], ["pick", "place"], ["pick", "handover"]):
        raise ValueError("仿真支持单次指向、抓取放置或递送")
    safety.check_stop()
    model = mj.MjModel.from_xml_path(str(Path(__file__).resolve().parents[1] / "sim/closed_loop.xml"))
    data = mj.MjData(model)
    geometry = ArmGeometry(200, 180, 60, 80)
    z = cfg["z_mm"]
    start = np.array([240., -160., 150.])
    data.qpos[:4] = data.ctrl[:4] = inverse(*start, geometry)
    data.qpos[6:8] = np.array(xy) / 1000
    mj.mj_forward(model, data)
    payload = model.geom("payload").id
    table = model.geom("table").id
    pads = {model.geom(name).id for name in ("pad0", "pad1")}

    with mj.Renderer(model, height=360, width=480) as renderer:
        def frame(camera):
            renderer.update_scene(data, camera=camera)
            return renderer.render()

        top = frame("top")
        report("仿真相机定位", top)
        measured = locate(top)
        if np.linalg.norm(measured - xy) > 6:
            raise ValueError("仿真视觉定位偏差过大")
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
                    if pair == {payload, table} or (payload in pair and pair & pads):
                        continue
                    raise ValueError(f"意外碰撞 {contact.geom}")
                if i % 20 == 0:
                    report(label, frame("side"))
            position = np.asarray(goal)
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
        return measured.round(2).tolist()
