"""Run the supplied CAD-derived MuJoCo model. Use --view for interactive control."""
from pathlib import Path
import argparse, time
import mujoco
import mujoco.viewer
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parent
MODEL_PATH=ROOT/'imported'/'MuJoCo_URDF'/'scene.xml'
MODEL=mujoco.MjModel.from_xml_path(str(MODEL_PATH))
DATA=mujoco.MjData(MODEL)
JOINTS=('j1_yaw','j2_shoulder','j3_elbow','j4_roll','grip_pinion')
JID=[mujoco.mj_name2id(MODEL,mujoco.mjtObj.mjOBJ_JOINT,n) for n in JOINTS]
AID=[mujoco.mj_name2id(MODEL,mujoco.mjtObj.mjOBJ_ACTUATOR,'act_'+n) for n in ('j1','j2','j3','j4','grip')]

def goto(q, duration=1.0):
    for a,v in zip(AID,q): DATA.ctrl[a]=v
    end=DATA.time+duration
    while DATA.time<end: mujoco.mj_step(MODEL,DATA)

def main():
    p=argparse.ArgumentParser();p.add_argument('--view',action='store_true');p.add_argument('--frames',action='store_true');args=p.parse_args()
    mujoco.mj_resetDataKeyframe(MODEL,DATA,mujoco.mj_name2id(MODEL,mujoco.mjtObj.mjOBJ_KEY,'cad_nominal'))
    mujoco.mj_forward(MODEL,DATA)
    if args.frames:
        renderer=mujoco.Renderer(MODEL,height=480,width=640)
        renderer.update_scene(DATA);out=ROOT/'cad_model.png';Image.fromarray(renderer.render()).save(out);renderer.close()
        print('Rendered CAD assembly:',out)
    print('Loaded CAD meshes:',MODEL.nmesh,'joints:',MODEL.njnt,'bodies:',MODEL.nbody,'geoms:',MODEL.ngeom)
    print('Starting qpos:',np.round(DATA.qpos,3).tolist())
    if args.view:
        with mujoco.viewer.launch_passive(MODEL,DATA) as viewer:
            viewer.cam.lookat[:]=[.03,0,.20];viewer.cam.distance=.75
            viewer.cam.azimuth=135;viewer.cam.elevation=-22
            # Gentle motion demonstration, including the mechanically coupled gripper.
            poses=[(0,.384,-.209,0,0),(.35,.25,-.35,.35,.45),(-.35,.25,-.35,-.35,-.45),(0,.384,-.209,0,0)]
            for q in poses:
                goto(q,1.0);viewer.sync()
            print('Motion sequence complete. Close the viewer to finish.')
            while viewer.is_running():
                mujoco.mj_step(MODEL,DATA);viewer.sync();time.sleep(MODEL.opt.timestep)

if __name__=='__main__':main()
