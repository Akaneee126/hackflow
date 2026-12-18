"""Run the A6 MuJoCo pick-and-place demo. Add --view for interactive viewer."""
from pathlib import Path
import argparse, time
import numpy as np
import mujoco
import mujoco.viewer

ROOT=Path(__file__).resolve().parent
MODEL=mujoco.MjModel.from_xml_path(str(ROOT/'scene.xml'))
DATA=mujoco.MjData(MODEL)
QIDS=[mujoco.mj_name2id(MODEL,mujoco.mjtObj.mjOBJ_JOINT,n) for n in ('j1_yaw','j2_shoulder','j3_elbow','j4_roll','grip_pinion','jaw0_slide','jaw1_slide')]
ACT=[mujoco.mj_name2id(MODEL,mujoco.mjtObj.mjOBJ_ACTUATOR,n) for n in ('yaw_motor','shoulder_motor','elbow_motor','roll_motor','grip_motor','jaw0_motor','jaw1_motor')]
SITE=mujoco.mj_name2id(MODEL,mujoco.mjtObj.mjOBJ_SITE,'tcp')
QADR=[MODEL.jnt_qposadr[i] for i in QIDS]
DOF=[MODEL.jnt_dofadr[i] for i in QIDS[:4]]

def step(n=1):
    for _ in range(n): mujoco.mj_step(MODEL,DATA)

def move_tcp(target, seconds=1.0):
    """Damped least-squares Cartesian servo using the actual MuJoCo Jacobian."""
    target=np.asarray(target,float); started=time.time(); end=DATA.time+seconds
    while DATA.time<end:
        mujoco.mj_forward(MODEL,DATA)
        jacp=np.zeros((3,MODEL.nv)); jacr=np.zeros((3,MODEL.nv))
        mujoco.mj_jacSite(MODEL,DATA,jacp,jacr,SITE)
        j=jacp[:,DOF]
        err=target-DATA.site_xpos[SITE]
        dq=j.T@np.linalg.solve(j@j.T+0.0025*np.eye(3),err)
        current=DATA.qpos[QADR[:4]].copy()
        DATA.ctrl[ACT[:4]]=current+np.clip(dq,-.035,.035)
        step(6)

def gripper(opening):
    # slide joints are explicitly commanded to achieve 56 mm open / 30 mm closed
    x=.012 if opening else -.0065
    DATA.ctrl[ACT[5]]=x; DATA.ctrl[ACT[6]]=x
    if not opening:
        eq=mujoco.mj_name2id(MODEL,mujoco.mjtObj.mjOBJ_EQUALITY,'demo_grasp')
        DATA.eq_active[eq]=1
    step(250)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--view',action='store_true'); ap.add_argument('--frames',action='store_true'); args=ap.parse_args()
    mujoco.mj_resetData(MODEL,DATA); step(1)
    # Safe demonstrator waypoints. Object at (.28,-.12), tray at (.40,.20).
    gripper(True)
    for p in ((.28,-.12,.20),(.28,-.12,.105),(.28,-.12,.14),(.40,.20,.22),(.40,.20,.10)):
        move_tcp(p,1.1)
    gripper(False)
    for p in ((.40,.20,.22),(.36,0,.30)):
        move_tcp(p,.9)
    gripper(True)
    mujoco.mj_forward(MODEL,DATA)
    print('Simulation finished')
    print('sim time:',round(DATA.time,2),'s')
    print('TCP:',np.round(DATA.site_xpos[SITE],3).tolist(),'m')
    print('object:',np.round(DATA.xpos[mujoco.mj_name2id(MODEL,mujoco.mjtObj.mjOBJ_BODY,'object')],3).tolist(),'m')
    if args.frames:
        renderer=mujoco.Renderer(MODEL,height=720,width=960)
        renderer.update_scene(DATA,camera='overview'); renderer.render()
        from PIL import Image
        out=ROOT/'demo.png'; Image.fromarray(renderer.render()).save(out); renderer.close(); print('frame:',out)
    if args.view:
        with mujoco.viewer.launch_passive(MODEL,DATA) as viewer:
            viewer.cam.lookat[:]=[.25,0,.18]; viewer.cam.distance=.85
            viewer.cam.azimuth=135; viewer.cam.elevation=-25
            while viewer.is_running():
                step(5); viewer.sync(); time.sleep(.01)

if __name__=='__main__': main()
