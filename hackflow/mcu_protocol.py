"""NUC <-> STM32H7 motion-controller serial protocol, v1.

Frame: [0xAA 0x55] [len u8] [cmd u8] [seq u8] [payload...] [crc16 u16 LE]
len counts cmd+seq+payload. CRC-16/Modbus over everything after the header.

Commands (NUC -> MCU):
  0x01 SET_JOINTS  payload: 4 x float32 joint rad (base, shoulder, elbow, wrist)
                             + float32 gripper 0..1 + float32 speed cap (rad/s, 0 = MCU default)
  0x02 HOME        payload: empty
  0x03 STOP        payload: empty   (MCU must also stop on serial watchdog timeout)
  0x04 QUERY       payload: empty

Response (MCU -> NUC):
  0x81 STATUS      payload: 4 x float32 joint rad + 4 x float32 current A
                             + float32 gripper + u8 fault bitmask + u8 motor temp C (max)

Fault bits: 1=overcurrent 2=overtemp 4=can_timeout 8=joint_limit 16=serial_watchdog

The MCU firmware must do trajectory interpolation, joint soft limits and a serial
watchdog (stop if no SET_JOINTS within ~500 ms). See docs/HARDWARE.md.
"""
from __future__ import annotations

import struct

HEADER = b"\xaa\x55"
CMD_SET_JOINTS = 0x01
CMD_HOME = 0x02
CMD_STOP = 0x03
CMD_QUERY = 0x04
RESP_STATUS = 0x81

FAULT_OVERCURRENT = 0x01
FAULT_OVERTEMP = 0x02
FAULT_CAN_TIMEOUT = 0x04
FAULT_JOINT_LIMIT = 0x08
FAULT_SERIAL_WATCHDOG = 0x10

_SET_JOINTS_FMT = "<5f"   # joints(4) + gripper, then speed appended separately


def crc16(data: bytes) -> int:
    crc = 0xFFFF
    for b in data:
        crc ^= b
        for _ in range(8):
            crc = (crc >> 1) ^ 0xA001 if crc & 1 else crc >> 1
    return crc


def pack(cmd: int, seq: int, payload: bytes = b"") -> bytes:
    body = bytes([cmd, seq & 0xFF]) + payload
    frame = HEADER + bytes([len(body)]) + body
    return frame + struct.pack("<H", crc16(frame[len(HEADER):]))


def pack_set_joints(seq: int, joints_rad, gripper: float, speed_cap: float = 0.0) -> bytes:
    if len(joints_rad) != 4:
        raise ValueError("need exactly 4 joint angles")
    payload = struct.pack(_SET_JOINTS_FMT, *joints_rad, gripper) + struct.pack("<f", speed_cap)
    return pack(CMD_SET_JOINTS, seq, payload)


def try_parse(buf: bytes):
    """Return (cmd, seq, payload, rest) or None if incomplete/invalid head."""
    i = buf.find(HEADER)
    if i < 0:
        return None
    if len(buf) < i + 4:
        return None
    ln = buf[i + 2]
    total = 2 + 1 + ln + 2
    if len(buf) < i + total:
        return None
    frame = buf[i:i + total]
    want = struct.unpack("<H", frame[-2:])[0]
    if crc16(frame[len(HEADER):-2]) != want:
        return None
    return frame[3], frame[4], frame[5:-2], buf[i + total:]


def parse_status(payload: bytes) -> dict:
    joints = struct.unpack_from("<4f", payload, 0)
    currents = struct.unpack_from("<4f", payload, 16)
    gripper = struct.unpack_from("<f", payload, 32)[0]
    faults = payload[36]
    temp_c = payload[37]
    return {"joints_rad": list(joints), "currents_a": list(currents),
            "gripper": gripper, "faults": faults, "max_temp_c": temp_c}
