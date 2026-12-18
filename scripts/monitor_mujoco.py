"""Read-only native viewer. Physics runs exclusively in the web service."""
import ctypes
import json
import os
import time
from pathlib import Path
from urllib.request import build_opener, ProxyHandler, Request

import mujoco as mj
import mujoco.viewer
from hackflow.kinematics import ArmGeometry, inverse
from hackflow.simulation import HOME_MM


def main():
    ctypes.windll.kernel32.SetConsoleTitleW("Hackflow | MuJoCo 实时监视")
    port = int(os.environ["HACKFLOW_PORT"])
    client = build_opener(ProxyHandler({}))

    def read(path):
        req = Request(f"http://127.0.0.1:{port}/api/simulation/{path}",
                      headers={"X-Viewer-Session": os.environ["HACKFLOW_SESSION"]})
        with client.open(req, timeout=2) as response:
            return json.load(response)

    model = mj.MjModel.from_xml_path(str(Path(__file__).resolve().parents[1]/"sim/closed_loop.xml"))
    data = mj.MjData(model)
    data.qpos[:4] = inverse(*HOME_MM, ArmGeometry(200, 180, 60, 80))
    mj.mj_forward(model, data)
    history = read("events")
    cursor = history[-1]["id"] if history else ""
    with mj.viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False) as view:
        with view.lock():
            view.cam.lookat[:] = [.21, 0, .11]
            view.cam.distance = .85
            view.cam.azimuth = 120
            view.cam.elevation = -28
        print(f"已连接 {port} · 等待网页指令 · 单位 mm · 关闭窗口不影响执行")
        while view.is_running():
            q = read("pose")
            if q:
                with view.lock():
                    data.qpos[:] = q
                    mj.mj_forward(model, data)
            view.sync()
            for event in read("events?after=" + cursor):
                print(event["line"], flush=True)
                cursor = event["id"]
            time.sleep(.05)


if __name__ == "__main__":
    main()
