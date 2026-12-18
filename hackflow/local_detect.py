"""Local COCO preview with OpenCV Zoo YOLOX (640 x 640)."""
from pathlib import Path
from threading import Lock
import time

import cv2
import numpy as np

MODEL = Path(__file__).resolve().parents[1] / "models/yolox_s.onnx"
NAMES = """人 自行车 汽车 摩托车 飞机 公交车 火车 卡车 船 交通灯 消防栓 停车标志 停车计时器 长椅 鸟 猫 狗 马 羊 牛 大象 熊 斑马 长颈鹿 背包 雨伞 手提包 领带 行李箱 飞盘 滑雪板 单板滑雪 球 风筝 棒球棒 棒球手套 滑板 冲浪板 网球拍 瓶子 酒杯 杯子 叉子 刀 勺子 碗 香蕉 苹果 三明治 橙子 西兰花 胡萝卜 热狗 披萨 甜甜圈 蛋糕 椅子 沙发 盆栽 床 餐桌 马桶 显示器 笔记本电脑 鼠标 遥控器 键盘 手机 微波炉 烤箱 烤面包机 水槽 冰箱 书 时钟 花瓶 剪刀 泰迪熊 吹风机 牙刷""".split()
_lock = Lock()
_net = None


class TrackManager:
    """Keep preview IDs through small frame-to-frame motion and brief missed detections."""

    def __init__(self, max_missed=8):
        self.max_missed = max_missed
        self.next_id = 1
        self.tracks = {}

    def update(self, objects):
        candidates = []
        for tid, track in self.tracks.items():
            for i, obj in enumerate(objects):
                if track["name"] != obj["name"]:
                    continue
                x1,y1,x2,y2=track["box"]
                a1,b1,a2,b2=obj["box"]
                iw=max(0,min(x2,a2)-max(x1,a1))
                ih=max(0,min(y2,b2)-max(y1,b1))
                inter=iw*ih
                union=(x2-x1)*(y2-y1)+(a2-a1)*(b2-b1)-inter
                iou=inter/union if union else 0
                ax,ay=track["center"]; bx,by=obj["center"]
                distance=((ax-bx)**2+(ay-by)**2)**.5
                diag=((x2-x1)**2+(y2-y1)**2)**.5
                limit=max(30,diag*.85)
                if iou>=.05 or distance<=limit:
                    candidates.append((distance/(limit or 1)-iou,tid,i))
        matched_tracks, matched_objects = set(), set()
        for _,tid,i in sorted(candidates):
            if tid in matched_tracks or i in matched_objects:
                continue
            objects[i]["track_id"]=tid
            self.tracks[tid]={"name":objects[i]["name"],"box":objects[i]["box"],
                              "center":objects[i]["center"],"missed":0}
            matched_tracks.add(tid); matched_objects.add(i)
        for tid in list(self.tracks):
            if tid not in matched_tracks:
                self.tracks[tid]["missed"]+=1
                if self.tracks[tid]["missed"]>self.max_missed:
                    del self.tracks[tid]
        for i,obj in enumerate(objects):
            if i not in matched_objects:
                tid=self.next_id; self.next_id+=1
                obj["track_id"]=tid
                self.tracks[tid]={"name":obj["name"],"box":obj["box"],
                                  "center":obj["center"],"missed":0}
        return objects


def decode(raw, shape, threshold):
    h, w = shape[:2]
    scale = 640 / max(h, w)
    scores = raw[:, 4] * raw[:, 5:].max(axis=1)
    ids = np.flatnonzero(scores >= threshold)
    if not len(ids):
        return []
    cls = raw[ids, 5:].argmax(axis=1)
    # YOLOX concatenates the 80, 40 and 20 square feature maps.
    level = np.searchsorted([6400, 8000], ids, side="right")
    stride = 8 << level
    cell = ids - np.array([0, 6400, 8000])[level]
    grid = np.column_stack((cell % (640 // stride), cell // (640 // stride)))
    centers = (raw[ids, :2] + grid) * stride[:, None] / scale
    sizes = np.exp(raw[ids, 2:4]) * stride[:, None] / scale
    boxes = np.column_stack((centers - sizes / 2, sizes))
    results = []
    for i in cv2.dnn.NMSBoxes(boxes.tolist(), scores[ids].tolist(), threshold, .45):
        x, y, bw, bh = boxes[i]
        a, b = max(0, round(x)), max(0, round(y))
        c, d = min(w-1, round(x+bw)), min(h-1, round(y+bh))
        if c > a and d > b:
            results.append(dict(name=NAMES[cls[i]], score=round(float(scores[ids[i]]), 3),
                                box=[a,b,c,d], center=[(a+c)//2,(b+d)//2]))
    return sorted(results, key=lambda r: r["center"][0])


def _infer(frame, threshold):
    global _net
    h, w = frame.shape[:2]
    scale = 640 / max(h, w)
    image = np.full((640, 640, 3), 114, dtype=np.uint8)
    small = cv2.resize(frame, (round(w*scale), round(h*scale)))
    brightness = cv2.mean(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))[0]
    if brightness < 55:
        small = cv2.LUT(small, np.uint8(255 * (np.arange(256)/255)**.5))
    image[:small.shape[0], :small.shape[1]] = small
    with _lock:
        if _net is None:
            _net = cv2.dnn.readNetFromONNX(str(MODEL))
        _net.setInput(cv2.dnn.blobFromImage(image, swapRB=True))
        raw = _net.forward()[0]
    return decode(raw, frame.shape, threshold), round(brightness)


def recognize(frame, threshold=.35):
    start = time.perf_counter()
    objects, brightness = _infer(frame, threshold)
    # The full-frame resize often loses phone details behind foreground objects.
    # Zoom into the central workspace before assigning IDs in original pixels.
    h, w = frame.shape[:2]
    side = min(h, w) * 2 // 3
    if side and not any(o["name"] == "手机" for o in objects):
        x, y = (w - side) // 2, (h - side) // 6
        extra, _ = _infer(frame[y:y+side, x:x+side], threshold)
        for obj in extra:
            if obj["name"] != "手机":
                continue
            a, b, c, d = obj["box"]
            if min(a, b, side-1-c, side-1-d) <= 1:
                continue
            box = [a+x, b+y, c+x, d+y]
            cx, cy = obj["center"]
            objects.append(dict(obj, box=box, center=[cx+x, cy+y]))
        objects.sort(key=lambda o: o["center"][0])
    return dict(objects=objects, brightness=brightness,
                ms=round(1000*(time.perf_counter()-start)))
