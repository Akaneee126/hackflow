"""A6 CAD simulation only. Cartesian inputs are millimetres in the MJCF world."""
from math import acos, atan2, cos, pi, sin, sqrt
from pathlib import Path

import mujoco as mj
import numpy as np

SCENE = Path(__file__).resolve().parent / "imported/MuJoCo_URDF/scene.xml"
JOINTS = ("j1_yaw", "j2_shoulder", "j3_elbow", "j4_roll")


class CadArm:
    def __init__(self, model=None):
        self.model = m = model if model is not None else mj.MjModel.from_xml_path(str(SCENE))
        self.data = mj.MjData(m)
        self.index = [m.joint(n).qposadr[0] for n in JOINTS]
        self.act = [m.actuator(f"act_j{i}").id for i in range(1, 5)]
        joints = m.jnt_range[[m.joint(n).id for n in JOINTS]]
        controls = m.actuator_ctrlrange[self.act]
        self.low = np.maximum(joints[:, 0], controls[:, 0])
        self.high = np.minimum(joints[:, 1], controls[:, 1])
        mj.mj_resetDataKeyframe(m, self.data, m.key("cad_nominal").id)
        mj.mj_forward(m, self.data)
        self.probe = mj.MjData(m)

    def check(self, q):
        """Evaluate FK and contact pairs without changing the running simulation."""
        if np.shape(q) != (4,) or not np.all((self.low <= q) & (q <= self.high)):
            raise ValueError("joint limit")
        d = self.probe
        d.qpos[:] = self.data.qpos
        d.qpos[self.index] = q
        mj.mj_forward(self.model, d)
        for c in d.contact:
            names = [self.model.geom(i).name for i in c.geom]
            raise ValueError("collision: " + " / ".join(names))
        return d.site("tcp_site").xpos * 1000

    def plan(self, xyz_mm, roll=pi / 2, *, check_path=True):
        """Solve both radial and elbow branches, checking the direct joint path."""
        target = np.asarray(xyz_mm, dtype=float)
        if target.shape != (3,) or not np.isfinite(target).all():
            raise ValueError("invalid target")
        m = self.model
        x, y, z = target / 1000
        shoulder = m.body("shoulder_link").pos + m.body("upper_arm_link").pos
        elbow = m.body("forearm_link").pos
        wrist = m.body("wrist_gripper").pos
        a, b = elbow[2], wrist[0] + m.site("tcp_site").pos[0]
        # J2 and J3 rotate about -Y. Their lateral offsets rotate only with yaw.
        lateral = shoulder[1] + elbow[1] + wrist[1]
        r2 = x*x + y*y - lateral*lateral
        h = z - shoulder[2]
        cosine = (r2 + h*h - a*a - b*b) / (2*a*b)
        if r2 < -1e-14 or abs(cosine) > 1 + 1e-12:
            raise ValueError("outside CAD reach (out of reach)")
        angle = acos(np.clip(cosine, -1, 1))
        start = self.data.qpos[self.index]
        candidates = []
        for r in (sqrt(max(0, r2)), -sqrt(max(0, r2))):
            yaw = atan2(y, x) - atan2(lateral, r)
            for delta in (angle, -angle):
                pitch = atan2(h, r) - atan2(b*sin(delta), a+b*cos(delta))
                q = (np.array([yaw, pitch-pi/2, delta+pi/2]) + pi) % (2*pi) - pi
                candidates.append(np.append(q, roll))
        errors = set()
        for q in sorted(candidates, key=lambda v: np.linalg.norm(v-start)):
            try:
                if not check_path:
                    # Cartesian tracking checks contacts on the live scene at every step.
                    if np.all((self.low <= q) & (q <= self.high)):
                        return q
                    raise ValueError("joint limit")
                if np.linalg.norm(self.check(q) - target) > 1e-5:
                    raise ValueError("CAD FK mismatch")
                count = int(np.ceil(np.max(abs(q-start)) / 0.01))
                for sample in np.linspace(start, q, count+2):
                    self.check(sample)
                return q
            except ValueError as exc:
                errors.add(str(exc))
        raise ValueError("no valid path: " + ", ".join(sorted(errors)))

    def move(self, xyz_mm, sync=None):
        """Drive the original position actuators, with bias compensation."""
        goal = self.plan(xyz_mm)
        m, d = self.model, self.data
        start = d.qpos[self.index]
        dofs = [m.joint(n).dofadr[0] for n in JOINTS]
        kp = m.actuator_gainprm[self.act, 0]
        duration = max(1., 1.5 * np.max(abs(goal-start)))
        for i in range(int((duration + 0.8) / m.opt.timestep)):
            t = min(1., i*m.opt.timestep/duration)
            ref = start + (goal-start)*t*t*(3-2*t)
            command = ref + d.qfrc_bias[dofs]/kp
            d.ctrl[self.act] = np.clip(command, self.low, self.high)
            mj.mj_step(m, d)
            tcp = self.check(d.qpos[self.index])
            if sync and i % 8 == 0:
                sync()
        mj.mj_forward(m, d)
        error = np.linalg.norm(tcp - xyz_mm)
        if not np.isfinite(error) or error > 2:
            raise ValueError(f"TCP tracking error {error:.3f} mm")
        return tcp
