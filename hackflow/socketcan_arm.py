"""Four independent RS05 buses, classic Linux SocketCAN, CSP position mode.

One owner per bus. Disable unsolicited periodic reporting before use.
Only the caller can supply measured calibration and bench-approved limits.
"""
from contextlib import ExitStack
from dataclasses import dataclass
import math
import socket
import struct
import threading
from time import monotonic

from .arm import Rs05ArmSet
from .kinematics import A6
from .rs05_protocol import Frame, Param, RS05

ROLES = ("shoulder", "elbow", "wrist", "gripper")
_PACKET = struct.Struct("=IB3x8s")
_EFF = 0x80000000


def open_channel(name):
    if not hasattr(socket, "AF_CAN"):
        raise OSError("SocketCAN requires Linux CAN support")
    bus = socket.socket(socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW)
    try:
        bus.bind((name,))
        return bus
    except BaseException:
        bus.close()
        raise


def pack(frame):
    return _PACKET.pack(frame.arbitration_id | _EFF, 8, frame.data)


def unpack(packet):
    if len(packet) != _PACKET.size:
        raise ValueError("invalid classic CAN frame length")
    ident, dlc, data = _PACKET.unpack(packet)
    if ident >> 29 != 4 or dlc != 8:
        raise ValueError("expected extended data frame with DLC 8")
    return Frame(ident ^ _EFF, data)


@dataclass(frozen=True)
class Axis:
    """Output radians. Gripper endpoints are normalized open/closed commands."""
    zero: float
    direction: int
    low: float
    high: float
    speed: float
    current: float

    def __post_init__(self):
        if self.direction not in (-1, 1) or not (-12.57 <= self.low < self.high <= 12.57):
            raise ValueError("invalid direction or travel")
        if not (self.low <= self.zero <= self.high and 0 < self.speed <= 50 and 0 < self.current <= 11):
            raise ValueError("invalid zero, speed or current")

    def position(self, value, grip):
        if grip:
            if not 0 <= value <= 1:
                raise ValueError("invalid grip")
            end = self.high if self.direction == 1 else self.low
            return self.zero + value * (end-self.zero)
        result = self.zero + self.direction * value
        if not self.low <= result <= self.high:
            raise ValueError("motor travel exceeded")
        return result


class SocketCANArm(Rs05ArmSet):
    """Constructing opens sockets only. Call enable explicitly before set_arm."""

    def __init__(self, motors, *, host, timeout=.05, opener=open_channel):
        entries = [motors[r] for r in ROLES]
        names = [e["can"] for e in entries]
        if (len(set(names)) != 4 or any(not isinstance(n, str) or not n for n in names)
                or any(e["type"] != "RS05" for e in entries) or not 0 < timeout <= 1):
            raise ValueError("expected four distinct RS05 interfaces and a bounded timeout")
        self.devices = [RS05(e["id"], host) for e in entries]
        self.timeout = timeout
        self._lock = threading.RLock()
        self._stack = ExitStack()
        self._buses = []
        self._active = False
        self._closed = False
        self._fault = None
        self._last = {}
        self._speeds = None
        try:
            for name in names:
                bus = opener(name)
                self._stack.callback(bus.close)
                self._buses.append(bus)
        except BaseException:
            self._stack.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        with self._lock:
            if not self._closed:
                try:
                    if self._active:
                        self.stop()
                finally:
                    self._closed = True
                    self._stack.close()

    @staticmethod
    def _remaining(bus, deadline):
        left = deadline - monotonic()
        if left <= 0:
            raise TimeoutError("CAN batch deadline exceeded")
        bus.settimeout(left)

    def _exchange(self, frames, decode):
        if self._closed:
            raise RuntimeError("closed")
        deadline = monotonic() + self.timeout
        results = []
        for role, bus, frame in zip(ROLES, self._buses, frames, strict=True):
            try:
                bus.setblocking(False)
                try:
                    bus.recv(72)
                except BlockingIOError:
                    pass
                else:
                    raise ValueError("unexpected queued CAN data")
                self._remaining(bus, deadline)
                if bus.send(pack(frame)) != _PACKET.size:
                    raise OSError("short CAN send")
            except (OSError, ValueError) as exc:
                raise OSError(f"{role} TX: {exc}") from exc
        for role, bus, dev in zip(ROLES, self._buses, self.devices, strict=True):
            try:
                self._remaining(bus, deadline)
                reply = unpack(bus.recv(72))
                if reply.arbitration_id >> 24 == 21:
                    raise ValueError(f"fault/warning {dev.fault_words(reply)}")
                results.append(decode(dev, reply))
            except (OSError, ValueError) as exc:
                raise OSError(f"{role} RX: {exc}") from exc
        return results

    def read_all(self, param):
        with self._lock:
            if self._active:
                raise RuntimeError("diagnostic reads require disabled axes")
            return dict(zip(ROLES, self._read(param)))

    def _read(self, param):
        return self._exchange([d.read(param) for d in self.devices],
                              lambda d, f: d.parse_read(f, param))

    def _feedback(self, frames, mode):
        def decode(dev, reply):
            fb = dev.feedback(reply)
            if fb.faults or fb.mode != mode:
                raise ValueError(f"mode={fb.mode} faults={fb.faults!r}")
            return fb
        self._last = dict(zip(ROLES, self._exchange(frames, decode)))

    def _write(self, param, values, mode):
        self._feedback([d.write(param, v) for d, v in zip(self.devices, values, strict=True)], mode)
        if param != Param.LOC_REF:
            if any(not math.isclose(x, y, rel_tol=1e-6)
                   for x, y in zip(self._read(param), values, strict=True)):
                raise ValueError(f"{param.name} readback mismatch")

    def _abort(self, error):
        self._fault = str(error)
        try:
            self.stop()
        except OSError as exc:
            self._fault += f"; stop failed: {exc}"
            error.add_note(self._fault)

    def enable(self, calibration, *, watchdog_ticks):
        with self._lock:
            if self._closed or self._active or self._fault is not None:
                raise RuntimeError("requires a fresh disabled driver")
            axes = tuple(calibration[r] for r in ROLES)
            if not all(isinstance(a, Axis) for a in axes):
                raise ValueError("missing axis calibration")
            if type(watchdog_ticks) is not int or not 1 <= watchdog_ticks <= 20000:
                raise ValueError("watchdog must be 1..20000 ticks")
            self._axes = axes
            try:
                positions = self._read(Param.POSITION)
                if any(not a.low <= p <= a.high for a,p in zip(axes, positions)):
                    raise ValueError("initial position outside calibrated travel")
                for param, values in ((Param.CAN_TIMEOUT, [watchdog_ticks]*4),
                                      (Param.RUN_MODE, [5]*4),
                                      (Param.LIMIT_CURRENT, [a.current for a in axes])):
                    self._write(param, values, 0)
                self._feedback([d.enable() for d in self.devices], 2)
                self._speeds = [a.speed for a in axes]
                self._write(Param.LIMIT_SPEED, self._speeds, 2)
                self._write(Param.LOC_REF, positions, 2)
                self._active = True
            except BaseException as exc:
                self._abort(exc)
                raise

    def motion_feedback(self):
        with self._lock:
            if not self._active:
                raise RuntimeError("RS05 disabled")
            positions, velocities = [], []
            for role, axis in zip(ROLES, self._axes):
                fb = self._last[role]
                scale = axis.direction
                if role == "gripper":
                    scale = axis.position(1., True) - axis.zero
                if not scale or not axis.low <= fb.position_rad <= axis.high:
                    raise ValueError(f"{role} feedback outside travel")
                positions.append((fb.position_rad-axis.zero)/scale)
                velocities.append(fb.velocity_rad_s/scale)
            return positions, velocities

    def validate_arm(self, joints3_rad, gripper, speed_cap):
        with self._lock:
            if not self._active:
                raise RuntimeError("axes disabled")
            joints = tuple(joints3_rad)
            if len(joints) != 3 or not math.isfinite(speed_cap) or speed_cap < 0:
                raise ValueError("invalid joints or speed")
            if any(not lo <= q <= hi for q,(lo,hi) in zip(joints,A6.limits[1:])):
                raise ValueError("CAD joint limit")
            targets = [a.position(q, i == 3) for i,(a,q) in
                       enumerate(zip(self._axes, (*joints, gripper)))]
            speeds = [min(a.speed, speed_cap) if speed_cap else a.speed for a in self._axes]
            return targets, speeds

    def set_arm(self, joints3_rad, gripper, speed_cap=0.0):
        with self._lock:
            if not self._active:
                raise RuntimeError("axes disabled")
            try:
                targets, speeds = self.validate_arm(joints3_rad, gripper, speed_cap)
                if speeds != self._speeds:
                    self._write(Param.LIMIT_SPEED, speeds, 2)
                    self._speeds = speeds
                self._write(Param.LOC_REF, targets, 2)
            except BaseException as exc:
                self._abort(exc)
                raise

    def home(self):
        self.set_arm((0., 0., 0.), 0.)

    def stop(self):
        with self._lock:
            self._active = False
            if self._closed:
                return
            errors = []
            sent = []
            for role, bus, dev in zip(ROLES, self._buses, self.devices):
                try:
                    bus.setblocking(False)
                    if bus.send(pack(dev.stop())) != _PACKET.size:
                        raise OSError("short stop send")
                    sent.append((role, bus, dev))
                except OSError as exc:
                    errors.append(f"{role}: {exc}")
            # Send all four stops before waiting, even if one bus is offline.
            deadline = monotonic() + self.timeout
            for role, bus, dev in sent:
                try:
                    while True:
                        self._remaining(bus, deadline)
                        frame = unpack(bus.recv(72))
                        if frame.arbitration_id >> 24 != 2:
                            continue
                        fb = dev.feedback(frame)
                        if fb.mode == 0:
                            self._last[role] = fb
                            if fb.faults:
                                errors.append(f"{role}: {fb.faults!r}")
                            break
                except (OSError, ValueError) as exc:
                    errors.append(f"{role} stop unconfirmed: {exc}")
            if errors:
                self._fault = "; ".join(errors)
                raise OSError(self._fault)

    def status(self):
        with self._lock:
            return dict(enabled=self._active, closed=self._closed, fault=self._fault,
                        last_feedback=self._last.copy())
