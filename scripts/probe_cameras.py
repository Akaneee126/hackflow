"""Probe UVC camera indices and save a frame from each working stream."""
from pathlib import Path
import time, cv2
out=Path('sim/camera_probe');out.mkdir(parents=True,exist_ok=True)
for i in range(6):
    cap=cv2.VideoCapture(i,cv2.CAP_DSHOW)
    if not cap.isOpened():
        print(i,'not open'); continue
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,1440);cap.set(cv2.CAP_PROP_FRAME_HEIGHT,1080)
    cap.set(cv2.CAP_PROP_FOURCC,cv2.VideoWriter_fourcc(*'MJPG'))
    frame=None
    for _ in range(30):
        ok, f=cap.read()
        if ok and f is not None and f.size and int(f.max())>0: frame=f;break
        time.sleep(.1)
    if frame is None: print(i,'open but no non-black frame')
    else:
        p=out/f'camera_{i}.png';cv2.imwrite(str(p),frame);print(i,'OK',frame.shape,'mean',float(frame.mean()),p)
    cap.release()
