"""Run the A6 CAD assembly or move to a simulated TCP target in millimetres."""
import argparse
from pathlib import Path
import time

import mujoco as mj
import numpy as np

if __package__:
    from .cad_arm import CadArm
else:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from sim.cad_arm import CadArm


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--view", action="store_true")
    parser.add_argument("--frames", action="store_true")
    parser.add_argument("--target", nargs=3, type=float, metavar=("X", "Y", "Z"))
    args = parser.parse_args()
    arm = CadArm()
    m, d = arm.model, arm.data
    print("Loaded CAD meshes:", m.nmesh, "joints:", m.njnt, "bodies:", m.nbody, "geoms:", m.ngeom)
    print("Starting qpos:", np.round(d.qpos, 3).tolist())

    def run(viewer=None):
        def sync():
            if not viewer.is_running():
                raise SystemExit
            viewer.sync()
            time.sleep(max(0, start + d.time - time.monotonic()))

        start = time.monotonic()
        if args.target:
            try:
                tcp = arm.move(args.target, sync if viewer else None)
            except ValueError as exc:
                parser.error(str(exc))
            print("TCP (mm):", tcp.round(3), "error (mm):", round(np.linalg.norm(tcp-args.target), 3))
        if args.frames:
            from PIL import Image
            with mj.Renderer(m, height=480, width=640) as renderer:
                renderer.update_scene(d)
                out = Path(__file__).with_name("cad_model.png")
                Image.fromarray(renderer.render()).save(out)
                print("Rendered CAD assembly:", out)
        if viewer and not args.target:
            poses = [(0, .384, -.209, 0, 0), (.35, .25, -.35, .35, .45),
                     (-.35, .25, -.35, -.35, -.45), (0, .384, -.209, 0, 0)]
            for pose in poses:
                d.ctrl[:] = pose
                for i in range(round(1 / m.opt.timestep)):
                    mj.mj_step(m, d)
                    if i % 8 == 0:
                        sync()
        while viewer and viewer.is_running():
            if not args.target:
                mj.mj_step(m, d)
            viewer.sync()
            time.sleep(m.opt.timestep)

    if args.view:
        from mujoco.viewer import launch_passive
        with launch_passive(m, d) as viewer:
            viewer.cam.lookat[:] = [.1, 0, .18]
            viewer.cam.distance = .85
            viewer.cam.azimuth = 135
            viewer.cam.elevation = -22
            run(viewer)
    else:
        run()


if __name__ == "__main__":
    main()
