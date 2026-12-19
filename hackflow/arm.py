"""Arm interfaces.

Arm         – Cartesian (x, y, z) interface used by skills.py.
JointArm    – joint-space interface used by real 4-axis arms (H7 MCU in our case).
SerialMcuArm– JointArm over the NUC<->H7 serial protocol (mcu_protocol.py).
Im6014Yaw   – base yaw axis driver (Unitree IM6014 over RS485, im6014_protocol.py).
HybridJointArm – JointArm split: joints[0] -> IM6014 yaw, joints[1:] + gripper -> RS05 set.
CartesianArm– Arm adapter: IK (kinematics.py) + a JointArm.
FakeArm     – records calls instead of moving anything.
SafeArm     – wraps an Arm with stop/workspace/speed checks.
"""
from __future__ import annotations

import math
import threading

from . import im6014_protocol, mcu_protocol, kinematics
from .safety import Safety


class Arm:
    def move_to(self, x: float, y: float, z: float, speed: float) -> None:
        raise NotImplementedError

    def grip(self, on: bool) -> None:
        raise NotImplementedError

    def home(self) -> None:
        raise NotImplementedError


class JointArm:
    """Joint-space driver: 4 joints [base, shoulder, elbow, wrist] in rad + gripper 0..1."""

    def set_joints(self, joints_rad, gripper: float, speed_cap: float = 0.0) -> None:
        raise NotImplementedError

    def home(self) -> None:
        raise NotImplementedError

    def stop(self) -> None:
        raise NotImplementedError

    def status(self) -> dict | None:
        return None


class SerialMcuArm(JointArm):
    """Talks to the H7 motion controller. transport: write(bytes), read(n)->bytes (b"" on timeout)."""

    def __init__(self, transport, query_after_set: bool = False):
        self.t = transport
        self.seq = 0
        self.query_after_set = query_after_set
        self.last_status: dict | None = None

    def _send(self, frame: bytes) -> None:
        self.t.write(frame)

    def _next_seq(self) -> int:
        self.seq = (self.seq + 1) & 0xFF
        return self.seq

    def set_joints(self, joints_rad, gripper: float, speed_cap: float = 0.0) -> None:
        self._send(mcu_protocol.pack_set_joints(self._next_seq(), joints_rad, gripper, speed_cap))
        if self.query_after_set:
            self.status()

    def home(self) -> None:
        self._send(mcu_protocol.pack(mcu_protocol.CMD_HOME, self._next_seq()))

    def stop(self) -> None:
        self._send(mcu_protocol.pack(mcu_protocol.CMD_STOP, self._next_seq()))

    def status(self) -> dict | None:
        self._send(mcu_protocol.pack(mcu_protocol.CMD_QUERY, self._next_seq()))
        buf = b""
        for _ in range(4):
            chunk = self.t.read(64)
            if not chunk:
                break
            buf += chunk
            parsed = mcu_protocol.try_parse(buf)
            if parsed and parsed[0] == mcu_protocol.RESP_STATUS:
                self.last_status = mcu_protocol.parse_status(parsed[2])
                return self.last_status
        return self.last_status


class Im6014Yaw:
    """Unitree IM6014 as the base yaw axis. transport: write(bytes), read(n)->bytes.

    The motor replies to every control frame, so set_yaw() requires a
    status frame. Sending a frame with the timeout-fault bit cleared (any normal
    frame does this) is also how a latched timeout fault is cleared.
    """

    # Conservative output-side defaults for a heavy base axis: stiff enough to hold
    # pose under arm load, torque feedforward zero (PD does the work), speed capped
    # by the caller. Bench-tune kp/kd: too low sags, too high oscillates on backlash.
    DEFAULT_KP = 30.0   # Nm/rad at the output shaft
    DEFAULT_KD = 2.0    # Nm/(rad/s) at the output shaft

    def __init__(self, transport, motor_id: int = 0, gear_ratio: float = 38.0,
                 kp: float = DEFAULT_KP, kd: float = DEFAULT_KD):
        if type(motor_id) is not int or not 0 <= motor_id < 15:
            raise ValueError("expected unicast IM6014 ID")
        if not all(math.isfinite(v) and v > 0 for v in (gear_ratio, kp, kd)):
            raise ValueError("invalid yaw configuration")
        self.t = transport
        self.id = motor_id
        self.gear_ratio = gear_ratio
        self.kp = kp
        self.kd = kd
        self.last_frame: bytes | None = None
        self.last_status: dict | None = None

    def _send(self, frame, read_reply=False):
        self.last_status = None
        if read_reply and getattr(self.t, "in_waiting", 0):
            raise OSError("unexpected buffered IM6014 data")
        self.last_frame = frame
        count = self.t.write(frame)
        if count is not None and count != len(frame):
            raise OSError("short IM6014 write")
        if read_reply:
            return self.receive((frame[2] >> 4) & 7)

    def receive(self, expected_mode):
        buf = bytearray()
        while len(buf) < im6014_protocol.RET_LEN:
            chunk = self.t.read(im6014_protocol.RET_LEN - len(buf))
            if not chunk:
                raise TimeoutError("missing IM6014 reply")
            buf.extend(chunk)
        reply = im6014_protocol.parse_return(bytes(buf), self.gear_ratio)
        if reply["id"] != self.id or reply["status"] != expected_mode:
            raise OSError("unexpected IM6014 address or mode")
        self.last_status = reply
        if reply["error_bits"] or reply["timeout_fault"] or reply["warning_bits"]:
            raise OSError(f"IM6014 fault {reply}")
        return reply

    def set_yaw(self, angle_rad: float, speed_cap_rad_s: float = 0.0) -> None:
        frame = im6014_protocol.pack_control(
            self.id, pos_rad=angle_rad, spd_rad_s=0.0,  # desired velocity, never a speed limit
            kp_nm_per_rad=self.kp, kd_nm_per_rad_s=self.kd,
            gear_ratio=self.gear_ratio, status=1, timeout_enable=True)
        self._send(frame, read_reply=True)

    def stop(self) -> None:
        frame = im6014_protocol.pack_control(
            self.id, gear_ratio=self.gear_ratio, status=0, timeout_enable=True)
        self._send(frame)

    def status(self) -> dict | None:
        return self.last_status.copy() if self.last_status else None

    def status_stop_probe(self) -> dict | None:
        frame = im6014_protocol.pack_control(
            self.id, gear_ratio=self.gear_ratio, status=0, timeout_enable=True)
        return self._send(frame, read_reply=True)


class Rs05ArmSet:
    """The RS05 shoulder, elbow and wrist axes + RS05 gripper, behind one joint-space call."""

    def close(self):
        raise NotImplementedError

    def enable(self, calibration, *, watchdog_ticks):
        raise NotImplementedError

    def validate_arm(self, joints3_rad, gripper, speed_cap):
        raise NotImplementedError

    def set_arm(self, joints3_rad, gripper: float, speed_cap: float = 0.0) -> None:
        raise NotImplementedError

    def home(self) -> None:
        raise NotImplementedError

    def stop(self) -> None:
        raise NotImplementedError

    def status(self) -> dict | None:
        return None


class HybridJointArm(JointArm):
    """Exclusive owner of J1 RS485 and J2/J3/J4/gripper CAN. No motion on construction."""

    def __init__(self, yaw: Im6014Yaw, rs05s: Rs05ArmSet):
        self.yaw = yaw
        self.rs05s = rs05s
        self._lock = threading.RLock()
        self._stopping = threading.Event()
        self._state = "disabled"
        self._fault = None
        self._stop_errors = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        try:
            if self._state == "enabled":
                self.stop()
        finally:
            try:
                self.rs05s.close()
            finally:
                self.yaw.t.close()

    def _check_running(self):
        if self._stopping.is_set():
            raise InterruptedError("stop requested")

    def enable(self, calibration, *, watchdog_ticks, yaw_zero, yaw_direction, yaw_limits):
        with self._lock:
            if self._state != "disabled" or self._stopping.is_set():
                raise RuntimeError("requires a fresh disabled controller")
            lo, hi = yaw_limits
            if yaw_direction not in (-1, 1) or not (math.isfinite(lo) and math.isfinite(hi)
                                                    and lo < yaw_zero < hi):
                raise ValueError("invalid yaw calibration")
            self._zero, self._direction, self._limits = yaw_zero, yaw_direction, (lo, hi)
            try:
                initial = self.yaw.status_stop_probe()["pos_rad"]
                if not lo <= initial <= hi:
                    raise ValueError("yaw outside calibrated limits")
                self._check_running()
                self.rs05s.enable(calibration, watchdog_ticks=watchdog_ticks)
                self._check_running()
                self.yaw.set_yaw(initial)
                self._check_running()
                self._state = "enabled"
            except BaseException as exc:
                self._abort(exc)
                raise

    def motion_feedback(self):
        with self._lock:
            if self._state != "enabled":
                raise RuntimeError("joint controller disabled")
            yaw = self.yaw.status()
            q, v = self.rs05s.motion_feedback()
            return (((yaw["pos_rad"]-self._zero)*self._direction, *q),
                    (yaw["speed_rad_s"]*self._direction, *v))

    def validate_target(self, q):
        with self._lock:
            self._check_running()
            pos = self._zero + self._direction*q[0]
            if not self._limits[0] <= pos <= self._limits[1]:
                raise ValueError("yaw travel exceeded")
            self.rs05s.validate_arm(q[1:4], q[4], 0.)

    def set_joints(self, joints_rad, gripper, speed_cap=0.0):
        with self._lock:
            if self._state != "enabled":
                raise RuntimeError("joint controller disabled")
            try:
                q = tuple(joints_rad)
                if len(q) != 4 or any(not lo <= v <= hi for v,(lo,hi) in zip(q, kinematics.A6.limits)):
                    raise ValueError("A6 joint limit")
                pos = self._zero + self._direction*q[0]
                lo, hi = self._limits
                if not lo <= pos <= hi:
                    raise ValueError("yaw travel exceeded")
                self.rs05s.validate_arm(q[1:], gripper, speed_cap)
                self._check_running()
                self.yaw.set_yaw(pos)
                if not lo <= self.yaw.status()["pos_rad"] <= hi:
                    raise ValueError("yaw feedback outside travel")
                self._check_running()
                self.rs05s.set_arm(list(q[1:]), gripper, speed_cap)
                self._check_running()
            except BaseException as exc:
                self._abort(exc)
                raise

    def home(self):
        self.set_joints((0., 0., 0., 0.), 0.)

    def _abort(self, exc):
        self._fault = str(exc)
        try:
            self.stop()
        except OSError as stop_error:
            exc.add_note(str(stop_error))

    def stop(self):
        self._stopping.set()
        with self._lock:
            if self._state in ("stopped", "fault"):
                if self._stop_errors:
                    raise OSError("; ".join(self._stop_errors))
                return
            sent = False
            try:
                self.yaw.stop()
                sent = True
            except Exception as exc:
                self._stop_errors.append(f"yaw write: {exc}")
            try:
                self.rs05s.stop()
            except Exception as exc:
                self._stop_errors.append(f"RS05: {exc}")
            if sent:
                try:
                    self.yaw.receive(0)
                except Exception as exc:
                    self._stop_errors.append(f"yaw stop unconfirmed: {exc}")
            self._state = "fault" if self._fault is not None or self._stop_errors else "stopped"
            if self._stop_errors:
                raise OSError("; ".join(self._stop_errors))

    def status(self):
        with self._lock:
            return dict(state=self._state, fault=self._fault, stop_errors=self._stop_errors.copy(),
                        yaw=self.yaw.status(), rs05=self.rs05s.status())


def open_serial_transport(port: str, baud: int = 115200):
    """Real pyserial transport. Imported lazily so tests need no hardware/pyserial."""
    import serial  # pyserial

    ser = serial.Serial(port, baud, timeout=0.2, write_timeout=0.2)

    return ser


class CartesianArm(Arm):
    """Arm (Cartesian) on top of a JointArm, via 4-DOF IK. J4 rolls the tool about its axis."""

    def __init__(self, joint_arm: JointArm, geom: kinematics.ArmGeometry = kinematics.A6):
        if isinstance(joint_arm, HybridJointArm):
            raise ValueError("wrap HybridJointArm in MotionController before Cartesian moves")
        self.ja = joint_arm
        self.geom = geom
        from .motion import MotionController
        initial = joint_arm.target if isinstance(joint_arm, MotionController) else (0.,)*5
        self.gripper = initial[4]
        self.joints = list(initial[:4])

    def move_to(self, x, y, z, speed):
        from .motion import MotionController
        if not math.isfinite(speed) or speed <= 0:
            raise ValueError("invalid Cartesian speed")
        goal = kinematics.inverse(x, y, z, self.geom, seed=self.joints)
        if isinstance(self.ja, MotionController):
            self.ja.set_joints(goal, self.gripper, tcp_speed=speed)
        else:
            self.ja.set_joints(goal, self.gripper, speed / 300.)
        self.joints = goal

    def grip(self, on: bool) -> None:
        goal = 1.0 if on else 0.0
        self.ja.set_joints(self.joints, goal, 0.0)
        self.gripper = goal

    def home(self) -> None:
        self.ja.home()
        self.joints = [0.0, 0.0, 0.0, 0.0]
        self.gripper = 0.0


class FakeArm(Arm):
    """Records calls instead of moving anything."""

    def __init__(self):
        self.log: list[tuple] = []

    def move_to(self, x, y, z, speed):
        self.log.append(("move", round(x, 1), round(y, 1), round(z, 1), speed))

    def grip(self, on):
        self.log.append(("grip", on))

    def home(self):
        self.log.append(("home",))


class SafeArm(Arm):
    """Every command passes the stop flag and workspace checks before reaching the driver."""

    def __init__(self, arm: Arm, safety: Safety):
        self.arm = arm
        self.safety = safety

    def move_to(self, x, y, z, speed):
        self.safety.check_stop()
        self.safety.check_point(x, y, z)
        self.arm.move_to(x, y, z, self.safety.clamp_speed(speed))

    def grip(self, on):
        self.safety.check_stop()
        self.arm.grip(on)

    def home(self):
        self.safety.check_stop()
        self.arm.home()
