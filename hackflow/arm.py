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

    The motor replies to every control frame, so set_yaw() optionally harvests a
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
        self.t = transport
        self.id = motor_id
        self.gear_ratio = gear_ratio
        self.kp = kp
        self.kd = kd
        self.last_frame: bytes | None = None
        self.last_status: dict | None = None

    def _send(self, frame: bytes, read_reply: bool = False) -> dict | None:
        self.last_frame = frame
        self.t.write(frame)
        if read_reply:
            buf = b""
            for _ in range(3):
                chunk = self.t.read(im6014_protocol.RET_LEN)
                if not chunk:
                    break
                buf += chunk
                found = im6014_protocol.find_return(buf, self.gear_ratio)
                if found:
                    self.last_status = found[0]
                    return self.last_status
        return self.last_status

    def set_yaw(self, angle_rad: float, speed_cap_rad_s: float = 0.0) -> None:
        frame = im6014_protocol.pack_control(
            self.id, pos_rad=angle_rad, spd_rad_s=speed_cap_rad_s,
            kp_nm_per_rad=self.kp, kd_nm_per_rad_s=self.kd,
            gear_ratio=self.gear_ratio, status=1, timeout_enable=True)
        self._send(frame, read_reply=True)

    def stop(self) -> None:
        frame = im6014_protocol.pack_control(
            self.id, gear_ratio=self.gear_ratio, status=0, timeout_enable=True)
        self._send(frame)

    def status(self) -> dict | None:
        # No query-only frame exists: resend the last command and parse its reply.
        if self.last_frame is not None:
            return self._send(self.last_frame, read_reply=True)
        return self.status_stop_probe()

    def status_stop_probe(self) -> dict | None:
        frame = im6014_protocol.pack_control(
            self.id, gear_ratio=self.gear_ratio, status=0, timeout_enable=True)
        return self._send(frame, read_reply=True)


class Rs05ArmSet:
    """The three RS05 pitch axes + RS05 gripper, behind one joint-space call."""

    def set_arm(self, joints3_rad, gripper: float, speed_cap: float = 0.0) -> None:
        raise NotImplementedError

    def home(self) -> None:
        raise NotImplementedError

    def stop(self) -> None:
        raise NotImplementedError

    def status(self) -> dict | None:
        return None


class HybridJointArm(JointArm):
    """JointArm whose base axis is the IM6014 and whose other 3 axes + gripper are RS05s.

    joints = [base(IM6014), shoulder(RS05), elbow(RS05), wrist(RS05)], gripper -> RS05.
    CartesianArm / skills.py see no difference.
    """

    def __init__(self, yaw: Im6014Yaw, rs05s: Rs05ArmSet):
        self.yaw = yaw
        self.rs05s = rs05s

    def set_joints(self, joints_rad, gripper: float, speed_cap: float = 0.0) -> None:
        self.yaw.set_yaw(joints_rad[0], speed_cap)
        self.rs05s.set_arm(list(joints_rad[1:4]), gripper, speed_cap)

    def home(self) -> None:
        self.rs05s.home()
        self.yaw.set_yaw(0.0, 0.0)

    def stop(self) -> None:
        self.yaw.stop()
        self.rs05s.stop()

    def status(self) -> dict | None:
        return {"yaw": self.yaw.status(), "rs05": self.rs05s.status()}


def open_serial_transport(port: str, baud: int = 115200):
    """Real pyserial transport. Imported lazily so tests need no hardware/pyserial."""
    import serial  # pyserial

    ser = serial.Serial(port, baud, timeout=0.2)

    class _T:
        def write(self, data: bytes) -> None:
            ser.write(data)

        def read(self, n: int) -> bytes:
            return ser.read(n)

    return _T()


class CartesianArm(Arm):
    """Arm (Cartesian) on top of a JointArm, via 4-DOF IK. Tool points down by default."""

    def __init__(self, joint_arm: JointArm, geom: kinematics.ArmGeometry):
        self.ja = joint_arm
        self.geom = geom
        self.gripper = 0.0
        self.joints = [0.0, 0.0, 0.0, 0.0]

    def move_to(self, x, y, z, speed):
        # speed (mm/s) is passed through as a conservative joint-speed cap (rad/s);
        # the MCU does the actual limited interpolation. 0 = MCU default.
        cap = max(0.2, speed / 300.0)
        self.joints = kinematics.inverse(x, y, z, self.geom)
        self.ja.set_joints(self.joints, self.gripper, cap)

    def grip(self, on: bool) -> None:
        self.gripper = 1.0 if on else 0.0
        self.ja.set_joints(self.joints, self.gripper, 0.0)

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
