"""Local visual checks for one unnumbered GPT proposal, valid for one task."""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Proposal:
    name: str
    box: tuple
    shape: tuple
    template: np.ndarray
    track_id: int

    @classmethod
    def create(cls, candidate, frame, track_id):
        h, w = frame.shape[:2]
        x, y, r, b = (round(v*s/1000) for v, s in zip(candidate.bbox_norm, (w,h,w,h)))
        width, height = r-x, b-y
        if min(width, height) < 24 or width*height > .55*w*h:
            raise ValueError("候选框过小或过大")
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # Require visible boundaries on at least three sides, allowing partial occlusion.
        dx, dy = max(4, width//8), max(4, height//8)
        edges = cv2.Canny(cv2.GaussianBlur(gray, (5,5), 0), 18, 50)
        sides = [edges[y:b, max(0,i-dx):i+dx].any(axis=1).mean() for i in (x,r)]
        sides += [edges[max(0,i-dy):i+dy, x:r].any(axis=0).mean() for i in (y,b)]
        patch = gray[max(0,y-5):b+5, max(0,x-5):r+5].copy()
        if patch.std() < 6 or sum(v >= .25 for v in sides) < 3:
            raise ValueError("候选物体边界不清晰")
        return cls(candidate.name, (x,y,r,b), (h,w), patch, track_id)

    def match(self, frame, objects):
        if frame.shape[:2] != self.shape:
            return None
        x,y,r,b = self.box
        left, top = max(0,x-40), max(0,y-40)
        crop = cv2.cvtColor(frame[top:b+40,left:r+40], cv2.COLOR_BGR2GRAY)
        scores = cv2.matchTemplate(crop, self.template, cv2.TM_CCOEFF_NORMED)
        _, score, _, (u,v) = cv2.minMaxLoc(scores)
        dx, dy = left+u-max(0,x-5), top+v-max(0,y-5)
        if score < .80 or dx*dx+dy*dy > 15**2:
            return None
        x,y,r,b = x+dx,y+dy,r+dx,b+dy
        for obj in objects:
            a,c,e,f = obj["box"]
            overlap = max(0,min(r,e)-max(x,a))*max(0,min(b,f)-max(y,c))
            if overlap > .6*min((e-a)*(f-c), (r-x)*(b-y)):
                return None
        return dict(name=self.name, box=[x,y,r,b], center=[(x+r)//2,(y+b)//2],
                    score=round(score,3), track_id=self.track_id, source="gpt")
