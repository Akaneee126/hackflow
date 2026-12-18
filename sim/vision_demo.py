"""Generate a virtual-camera reference/current pair and run hackflow perception."""
from pathlib import Path
import mujoco, cv2, numpy as np
from PIL import Image
from hackflow import perception

ROOT=Path(__file__).resolve().parent
m=mujoco.MjModel.from_xml_path(str(ROOT/'grasp_scene.xml')); d=mujoco.MjData(m)
mujoco.mj_resetDataKeyframe(m,d,mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_KEY,'cad_nominal')); mujoco.mj_forward(m,d)
r=mujoco.Renderer(m,480,640); cam='top_camera'
gid=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_GEOM,'demo_cube')
def frame():
    r.update_scene(d,camera=cam); return r.render()[...,::-1].copy() # RGB -> BGR
ref=frame(); old=m.geom_rgba[gid].copy(); m.geom_rgba[gid,3]=0.0; cur=frame(); m.geom_rgba[gid]=old
# Names are intentionally swapped after rendering so current contains the object.
ref,cur=cur,ref
objs=perception.detect(ref,cur,thresh=10,min_frac=0.0002,max_frac=.4)
annot=perception.annotate(cur,objs)
Image.fromarray(cv2.cvtColor(ref,cv2.COLOR_BGR2RGB)).save(ROOT/'vision_reference.png')
Image.fromarray(cv2.cvtColor(cur,cv2.COLOR_BGR2RGB)).save(ROOT/'vision_current.png')
Image.fromarray(cv2.cvtColor(annot,cv2.COLOR_BGR2RGB)).save(ROOT/'vision_annotated.png')
print('detected:',[o.brief() for o in objs])
print('reference:',ROOT/'vision_reference.png');print('current:',ROOT/'vision_current.png');print('annotated:',ROOT/'vision_annotated.png')
r.close()
