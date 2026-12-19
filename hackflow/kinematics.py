"""A6 joint-space kinematics. Base frame Z up, mm, radians. No motor I/O."""
from dataclasses import dataclass
from math import acos, atan2, cos, pi, sin, sqrt
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

JOINTS = ("j1_yaw", "j2_shoulder", "j3_elbow", "j4_roll")
AXES = ((0, 0, 1), (0, -1, 0), (0, -1, 0), (1, 0, 0))
URDF = Path(__file__).resolve().parents[1] / "sim/imported/MuJoCo_URDF/A6_4Axis_PLA_Basic.urdf"


@dataclass(frozen=True)
class ArmGeometry:
    link1_mm: float
    link2_mm: float
    tool_mm: float
    base_height_mm: float
    lateral_mm: float
    limits: tuple

    @classmethod
    def from_urdf(cls, path=URDF):
        root = ET.parse(path).getroot()
        offsets, limits = [], []
        parent = "base_link"
        for i, name in enumerate((*JOINTS, "tcp_fixed")):
            joint = root.find(f"joint[@name='{name}']")
            if joint is None or joint.find("parent").get("link") != parent:
                raise ValueError(f"unexpected A6 chain at {name}")
            parent = joint.find("child").get("link")
            origin = joint.find("origin")
            if any(map(float, origin.get("rpy", "0 0 0").split())):
                raise ValueError(f"unexpected origin rotation at {name}")
            offsets.append([float(v)*1000 for v in origin.get("xyz").split()])
            if i < 4:
                axis = tuple(map(float, joint.find("axis").get("xyz").split()))
                if axis != AXES[i] or joint.get("type") != "revolute":
                    raise ValueError(f"unexpected axis at {name}")
                limit = joint.find("limit")
                limits.append(tuple(float(limit.get(k)) for k in ("lower", "upper")))
            elif joint.get("type") != "fixed":
                raise ValueError("expected fixed TCP")
        (j1, j2, j3, j4, tcp) = offsets
        if any((j1[0], j1[1], j2[0], j3[0], j4[2], tcp[1], tcp[2])):
            raise ValueError("unsupported A6 offsets")
        return cls(j3[2], j4[0], tcp[0], j1[2]+j2[2], j2[1]+j3[1]+j4[1], tuple(limits))


A6 = ArmGeometry.from_urdf()


def forward(q, g=A6):
    """At zero the upper arm is vertical and the tool points along +X."""
    yaw, shoulder, elbow, roll = q
    if not np.isfinite(q).all():
        raise ValueError("invalid joint angle")
    pitch = shoulder + elbow
    b = g.link2_mm + g.tool_mm
    r = -g.link1_mm*sin(shoulder) + b*cos(pitch)
    z = g.base_height_mm + g.link1_mm*cos(shoulder) + b*sin(pitch)
    return (r*cos(yaw) - g.lateral_mm*sin(yaw),
            r*sin(yaw) + g.lateral_mm*cos(yaw), z)


def orientation(q):
    """TCP axes as columns of Rz(yaw) Ry(-pitch) Rx(roll)."""
    yaw, shoulder, elbow, roll = q
    c, s = cos(yaw), sin(yaw)
    a, b = cos(shoulder+elbow), sin(shoulder+elbow)
    u, v = cos(roll), sin(roll)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ np.array(
        [[a, -b*v, -b*u], [0, u, -v], [b, a*v, a*u]])


def solutions(x, y, z, g=A6, *, roll=pi/2, seed=(0., 0., 0., 0.)):
    """All in-limit branches nearest seed first. Does not check collisions."""
    if np.shape(seed) != (4,) or not np.isfinite(seed).all() or not np.isfinite([x,y,z,roll]).all():
        raise ValueError("invalid target or seed")
    a, b = g.link1_mm, g.link2_mm + g.tool_mm
    r2 = x*x + y*y - g.lateral_mm**2
    h = z - g.base_height_mm
    cosine = (r2 + h*h - a*a - b*b) / (2*a*b)
    if r2 < -1e-8 or abs(cosine) > 1+1e-12:
        raise ValueError("outside CAD reach (out of reach)")
    angle = acos(np.clip(cosine, -1, 1))
    low, high = np.asarray(g.limits).T
    candidates = []
    for r in (sqrt(max(0, r2)), -sqrt(max(0, r2))):
        yaw = atan2(y, x) - atan2(g.lateral_mm, r)
        for delta in (angle, -angle):
            pitch = atan2(h, r) - atan2(b*sin(delta), a+b*cos(delta))
            angles = (np.array([yaw, pitch-pi/2, delta+pi/2]) + pi) % (2*pi) - pi
            q = np.append(angles, roll)
            if np.all((low-1e-10 <= q) & (q <= high+1e-10)):
                candidates.append(np.clip(q, low, high))
    if not candidates:
        raise ValueError("joint limit")
    return sorted(candidates, key=lambda q: np.linalg.norm(q-seed))


def inverse(x, y, z, g=A6, *, roll=pi/2, seed=(0., 0., 0., 0.)):
    return solutions(x, y, z, g, roll=roll, seed=seed)[0].tolist()
