"""Visual CAD-mesh grasp demonstration with a scripted object weld."""
from pathlib import Path
import time, argparse
import numpy as np
import mujoco, mujoco.viewer
from PIL import Image

ROOT=Path(__file__).resolve().parent
M=mujoco.MjModel.from_xml_path(str(ROOT/'grasp_scene.xml')); D=mujoco.MjData(M)
def aid(n): return mujoco.mj_name2id(M,mujoco.mjtObj.mjOBJ_ACTUATOR,n)
A=[aid('act_j1'),aid('act_j2'),aid('act_j3'),aid('act_j4'),aid('act_grip')]
OBJ=mujoco.mj_name2id(M,mujoco.mjtObj.mjOBJ_BODY,'demo_object'); EQ=mujoco.mj_name2id(M,mujoco.mjtObj.mjOBJ_EQUALITY,'grasp_weld')
def run(q, seconds):
    for i,x in enumerate(q): D.ctrl[A[i]]=x
    for _ in range(round(seconds/M.opt.timestep)): mujoco.mj_step(M,D)
def main():
    p=argparse.ArgumentParser();p.add_argument('--view',action='store_true');p.add_argument('--frames',action='store_true');a=p.parse_args()
    mujoco.mj_resetDataKeyframe(M,D,mujoco.mj_name2id(M,mujoco.mjtObj.mjOBJ_KEY,'cad_nominal')); D.eq_active[EQ]=0
    # The CAD nominal TCP is at (0.202,-0.0285,0.2997), where the orange test block starts.
    run((0,.384,-.209,0,.60),1.2); print('1/5 approach, gripper open')
    run((0,.384,-.209,0,-.55),1.0); print('2/5 close gripper')
    D.eq_active[EQ]=1; mujoco.mj_forward(M,D); print('3/5 object attached')
    run((.35,.20,-.32,.25,-.55),1.5); print('4/5 lift and carry')
    run((.35,.20,-.32,.25,.60),1.0); D.eq_active[EQ]=0; run((.35,.20,-.32,.25,.60),.5); print('5/5 release complete')
    mujoco.mj_forward(M,D); print('object final:',np.round(D.xpos[OBJ],3).tolist(),'m')
    if a.frames:
        r=mujoco.Renderer(M,480,640);r.update_scene(D);out=ROOT/'grasp_demo.png';Image.fromarray(r.render()).save(out);r.close();print('frame:',out)
    if a.view:
        with mujoco.viewer.launch_passive(M,D) as v:
            v.cam.lookat[:]=[.12,.03,.22];v.cam.distance=.72;v.cam.azimuth=135;v.cam.elevation=-22
            while v.is_running(): mujoco.mj_step(M,D);v.sync();time.sleep(M.opt.timestep)
if __name__=='__main__':main()
