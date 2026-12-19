"""A6 sampled joint trajectories. Units: radians, normalized closure, seconds, mm."""
import math
import threading
import time
from dataclasses import dataclass

from . import kinematics as k
from .arm import JointArm
from .safety import SafetyError, Stopped

DT = .01


@dataclass(frozen=True)
class Limits:
    velocity: tuple
    acceleration: tuple
    following: tuple
    tolerance: tuple
    settle_speed: tuple
    settle_timeout: float
    max_duration: float

    def __post_init__(self):
        for row in (self.velocity, self.acceleration, self.following, self.tolerance, self.settle_speed):
            if len(row) != 5 or not all(math.isfinite(x) and x > 0 for x in row):
                raise ValueError("five positive finite limits required")
        if any(a > b for a,b in zip(self.tolerance, self.following)):
            raise ValueError("tolerance exceeds following limit")
        if not all(math.isfinite(t) and t >= 3*DT for t in (self.settle_timeout, self.max_duration)):
            raise ValueError("invalid time budget")


def profile(start, goal, limits, tcp_speed, speed_cap=0.):
    """Rest-to-rest scalar trapezoid stretched to an integer number of ticks."""
    if (len(start) != 5 or len(goal) != 5 or not all(map(math.isfinite, (*start, *goal)))
            or not math.isfinite(speed_cap) or speed_cap < 0 or not 0 < tcp_speed < math.inf):
        raise SafetyError("invalid trajectory")
    delta = tuple(b-a for a,b in zip(start, goal))
    v = a = math.inf
    for i, distance in enumerate(map(abs, delta)):
        if distance:
            limit = limits.velocity[i]
            if i < 4 and speed_cap:
                limit = min(limit, speed_cap)
            v = min(v, limit/distance)
            a = min(a, limits.acceleration[i]/distance)
    if v == math.inf:
        yield tuple(goal)
        return
    # Triangle inequality on the TCP Jacobian. J4 roll leaves TCP fixed.
    g = k.A6
    fore = g.link2_mm + g.tool_mm
    reach = g.link1_mm + fore
    bound = (math.hypot(reach, g.lateral_mm)*abs(delta[0])
             + reach*abs(delta[1]) + fore*abs(delta[2]))
    if bound:
        v = min(v, tcp_speed/bound)
    v = min(v, math.sqrt(a))
    ramp = v/a
    duration = 1/v + ramp
    if duration > limits.max_duration:
        raise SafetyError("trajectory exceeds time budget")
    count = math.ceil(duration/DT)
    for tick in range(1, count):
        t = duration*tick/count
        if t < ramp:
            u = .5*a*t*t
        elif t > duration-ramp:
            u = 1-.5*a*(duration-t)**2
        else:
            u = v*(t-.5*ramp)
        yield tuple(x+u*d for x,d in zip(start, delta))
    yield tuple(goal)


class MotionController(JointArm):
    """Sole writer to an enabled HybridJointArm. Hold and monitor between moves."""

    def __init__(self, driver, safety, limits, check_collision=None):
        self.driver, self.safety, self.limits = driver, safety, limits
        self.check_collision = CadCollisionCheck() if check_collision is None else check_collision
        self.cancel = threading.Event()
        self.done = threading.Event()
        self._owner = threading.Lock()
        self._pending = None
        self._thread = None
        self.fault = None
        self.ticks = 0
        self.worst_cycle = 0.

    def _guard(self):
        if self.cancel.is_set():
            raise Stopped("motion cancelled")
        self.safety.check_stop()

    def _point(self, q):
        if len(q) != 5 or not all(lo <= x <= hi for x,(lo,hi) in zip(q, (*k.A6.limits, (0,1)))):
            raise SafetyError("joint or gripper limit")
        self.safety.check_point(*k.forward(q[:4]))

    def start(self):
        if self._thread is not None:
            raise RuntimeError("controller already started")
        try:
            self._guard()
            q, speed = self.driver.motion_feedback()
            self._point(q)
            self.driver.validate_target(q)
            if not self._settled(q, q, speed):
                raise SafetyError("axes moving at startup")
            self.check_collision(q)
            self.target = tuple(q)
            self._thread = threading.Thread(target=self._loop, name="A6-motion")
            self._thread.start()
            return self
        except BaseException:
            self.driver.stop()
            raise

    def _settled(self, q, goal, speed):
        return all(abs(x-y) <= tol and abs(v) <= vmax for x,y,v,tol,vmax in
                   zip(q, goal, speed, self.limits.tolerance, self.limits.settle_speed, strict=True))

    def _tick(self, goal):
        self._guard()
        self._point(goal)
        self.driver.set_joints(goal[:4], goal[4])
        q, speed = self.driver.motion_feedback()
        self._point(q)
        for i,(x,y,v,err,vmax) in enumerate(zip(q, goal, speed, self.limits.following,
                                                  self.limits.velocity, strict=True)):
            if not abs(x-y) <= err or not abs(v) <= vmax:
                raise SafetyError(f"axis {i+1} following error or overspeed")
        self.target = goal
        return self._settled(q, goal, speed)

    def _loop(self):
        path = None
        due = time.monotonic()
        try:
            while not self.cancel.is_set():
                delay = due-time.monotonic()
                if delay > 0:
                    time.sleep(delay)
                if self.cancel.is_set():
                    break
                started = time.monotonic()
                if started >= due+DT:
                    raise SafetyError("missed control deadline")
                if self._pending is not None:
                    path, self._pending = iter(self._pending), None
                    stable = 0
                    settle_start = None
                goal = next(path, None) if path is not None else None
                settled = self._tick(goal if goal is not None else self.target)
                elapsed = time.monotonic()-due
                self.worst_cycle = max(self.worst_cycle, elapsed)
                self.ticks += 1
                if elapsed >= DT:
                    raise SafetyError("control cycle exceeded 10 ms")
                due = started + DT  # never compress intervals to catch up
                if path is not None and goal is None:
                    if settle_start is None:
                        settle_start = due
                    stable = stable+1 if settled else 0
                    if stable >= 3:
                        path = None
                        self.done.set()
                    elif due-settle_start >= self.limits.settle_timeout:
                        raise SafetyError("target did not settle")
        except BaseException as exc:
            self.fault = exc
        finally:
            self.cancel.set()
            try:
                self.driver.stop()
            except Exception as exc:
                self.fault = self.fault or exc
            self.done.set()

    def set_joints(self, joints_rad, gripper, speed_cap=0., *, tcp_speed=None):
        if not self._owner.acquire(False):
            raise RuntimeError("motion busy")
        try:
            if self._thread is None:
                raise RuntimeError("controller not started")
            self._guard()
            goal = (*joints_rad, gripper)
            self._point(goal)
            cap = self.safety.max_speed if tcp_speed is None else self.safety.clamp_speed(tcp_speed)
            path = []
            for q in profile(self.target, goal, self.limits, cap, speed_cap):
                self._guard()
                self._point(q)
                self.driver.validate_target(q)
                self.check_collision(q)
                path.append(q)
            self.done.clear()
            self._guard()
            self._pending = path
            while not self.done.wait(.05):
                self._guard()
            if self.fault:
                raise self.fault
            self._guard()
        except BaseException:
            self.stop()
            raise
        finally:
            self._owner.release()

    def home(self):
        self.set_joints((0.,)*4, 0.)

    def stop(self):
        self.cancel.set()
        if self._thread is not None:
            self._thread.join()
        else:
            self.driver.stop()

    def status(self):
        return dict(ticks=self.ticks, worst_cycle_s=self.worst_cycle,
                    fault=str(self.fault) if self.fault else None, driver=self.driver.status())

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()

class CadCollisionCheck:
    """Independent A6 model for nominal table/self collision preflight."""
    def __init__(self):
        from sim.cad_arm import CadArm
        self.arm = CadArm()

    def __call__(self, q):
        m, d = self.arm.model, self.arm.data
        lo, hi = m.joint("grip_pinion").range
        angle = hi + q[4]*(lo-hi)
        d.joint("grip_pinion").qpos[0] = angle
        for jaw in ("jaw0_slide", "jaw1_slide"):
            d.joint(jaw).qpos[0] = angle*.01925
        self.arm.check(q[:4])
