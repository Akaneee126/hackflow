"""RobStride RS05 private classic CAN, manual 260713 sections 4.1 and 4.4.

Pure codec. IDs are 29-bit extended identifiers without SocketCAN flags.
Wire ranges are not mechanical limits. Angles use the SDK example's 12.57 rad.
"""
from dataclasses import dataclass
from enum import IntEnum, IntFlag
import math
import struct


@dataclass(frozen=True)
class Frame:
    arbitration_id: int
    data: bytes = bytes(8)

    def __post_init__(self):
        if type(self.arbitration_id) is not int or not 0 <= self.arbitration_id < 1 << 29:
            raise ValueError("expected bare 29-bit CAN ID")
        if not isinstance(self.data, bytes) or len(self.data) != 8:
            raise ValueError("expected eight payload bytes")


class Fault(IntFlag):
    UNDERVOLTAGE = 1
    OVERCURRENT = 2
    OVERTEMP = 4
    ENCODER = 8
    STALL = 16
    UNCALIBRATED = 32


@dataclass(frozen=True)
class Feedback:
    motor: int
    mode: int
    faults: Fault
    position_rad: float
    velocity_rad_s: float
    torque_nm: float
    temperature_c: float


class Param(IntEnum):
    RUN_MODE = 0x7005
    IQ_REF = 0x7006
    SPEED_REF = 0x700A
    LIMIT_TORQUE = 0x700B
    LOC_REF = 0x7016
    LIMIT_SPEED = 0x7017
    LIMIT_CURRENT = 0x7018
    POSITION = 0x7019
    CURRENT = 0x701A
    VELOCITY = 0x701B
    BUS_VOLTAGE = 0x701C
    LOC_KP = 0x701E
    CAN_TIMEOUT = 0x7028


# Only allow writes with explicit bounds. CAN_TIMEOUT uses raw ticks (20000/s).
_WRITABLE = {
    Param.RUN_MODE: (0, 5), Param.IQ_REF: (-11, 11), Param.SPEED_REF: (-50, 50),
    Param.LIMIT_TORQUE: (0, 5.5), Param.LOC_REF: (-12.57, 12.57),
    Param.LIMIT_SPEED: (0, 50), Param.LIMIT_CURRENT: (0, 11),
    Param.CAN_TIMEOUT: (1, 0xffffffff),
}
_FORMAT = {Param.RUN_MODE: "<B", Param.CAN_TIMEOUT: "<I"}


def _check(value, low, high):
    if type(value) not in (float, int) or not low <= value <= high:
        raise ValueError(f"expected {low}..{high}")
    return value


def _encode(value, low, high):
    return int((_check(value, low, high)-low)*65535/(high-low))


def _signed(raw, maximum):
    return (2*raw/65535-1)*maximum


@dataclass(frozen=True)
class RS05:
    motor: int
    host: int

    def __post_init__(self):
        for address in (self.motor, self.host):
            if type(address) is not int or not 0 <= address <= 0xfd:
                raise ValueError("invalid or reserved CAN address")
        if self.motor == self.host:
            raise ValueError("host and motor addresses must differ")

    def _request(self, kind, data=bytes(8)):
        return Frame(kind << 24 | self.host << 8 | self.motor, data)

    def identify(self):
        return self._request(0)

    def parse_identity(self, frame):
        if frame.arbitration_id != self.motor << 8 | 0xfe:
            raise ValueError("unexpected identity reply")
        return frame.data

    def enable(self):
        return self._request(3)

    def stop(self):
        return self._request(4)

    def clear_fault(self):
        return self._request(4, b"\x01" + bytes(7))

    def version_request(self):
        """A stop-family request. Only query while stationary and disabled."""
        return self._request(4, b"\x00\xc4" + bytes(6))

    def parse_version(self, frame):
        self._reply(frame, 2)
        if not frame.data.startswith(b"\x00\xc4\x56"):
            raise ValueError("unexpected version reply")
        return int.from_bytes(frame.data[3:7], "big")

    def control(self, *, position_rad, velocity_rad_s, kp, kd, torque_nm):
        torque = _encode(torque_nm, -5.5, 5.5)
        data = struct.pack(">4H", _encode(position_rad, -12.57, 12.57),
                           _encode(velocity_rad_s, -50, 50),
                           _encode(kp, 0, 500), _encode(kd, 0, 5))
        return Frame(1 << 24 | torque << 8 | self.motor, data)

    def _reply(self, frame, kind):
        ident = frame.arbitration_id
        if ident >> 24 != kind or (ident & 0xffff) != (self.motor << 8 | self.host):
            raise ValueError("wrong reply type, motor or host")
        return (ident >> 16) & 255

    def feedback(self, frame):
        flags = self._reply(frame, 2)
        if frame.data.startswith(b"\x00\xc4\x56") or flags >> 6 == 3:
            raise ValueError("ambiguous version reply or reserved mode")
        pos, vel, torque, temperature = struct.unpack(">4H", frame.data)
        return Feedback(self.motor, flags >> 6, Fault(flags & 63),
                        _signed(pos, 12.57), _signed(vel, 50),
                        _signed(torque, 5.5), temperature/10)

    def fault_words(self, frame):
        """Type 21 raw fault and warning masks. Verify little endian on hardware."""
        self._reply(frame, 21)
        return struct.unpack("<II", frame.data)

    def read(self, param):
        return self._request(17, struct.pack("<H6x", Param(param)))

    def write(self, param, value):
        param = Param(param)
        if param not in _WRITABLE:
            raise ValueError("parameter not enabled for writing")
        _check(value, *_WRITABLE[param])
        if param in _FORMAT and type(value) is not int:
            raise ValueError("integer required")
        if param == Param.RUN_MODE and value == 4:
            raise ValueError("unknown mode")
        payload = struct.pack(_FORMAT.get(param, "<f"), value)
        return self._request(18, struct.pack("<H2x", param) + payload.ljust(4, b"\0"))

    def parse_read(self, frame, expected):
        if self._reply(frame, 17):
            raise ValueError("parameter read failed")
        param = Param(expected)
        if frame.data[:4] != struct.pack("<H2x", param):
            raise ValueError("unexpected parameter reply")
        value, = struct.unpack_from(_FORMAT.get(param, "<f"), frame.data, 4)
        if not math.isfinite(value):
            raise ValueError("non-finite parameter")
        return value
