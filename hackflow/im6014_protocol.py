"""Unitree IM6014 RS485 protocol (from the official development guide screenshots in DEP/IM6014/).

Physical: RS485 half-duplex, 8N1, 4 Mbps or 6 Mbps. Motor power via XT30(2+2),
signal via GH1.25-3Pin into the motor adapter board.

Control frame (20 bytes), all multi-byte fields little-endian (verify on bench via CRC):
  [0]    0xFE  [1] 0xEE            header (included in CRC)
  [2]    bits 3:0 motor id (0-14, 15 broadcast), bits 6:4 status (0 stop / 1 FOC), bit 7 timeout enable
  [3]    reserved
  [4:6]  tor_des  int16, 2560 counts = 1 Nm (rotor side)
  [6:8]  spd_des  int16, 64/(2*pi) counts = 1 rad/s (rotor side)
  [8:12] pos_des  int32, 32768/(2*pi) counts = 1 rad (rotor side)
  [12:14] k_pos   uint16, 12800 counts = 1 Nm/rad (rotor side)
  [14:16] k_spd   uint16, 51200 counts = 1 Nm/(rad/s) (rotor side)
  [16:20] CRC32-MPEG2 (poly 0x04C11DB7, init 0xFFFFFFFF, no reflection, xorout 0) over bytes 0..15

Return frame (26 bytes), sent in reply to a control frame:
  [0]    0xFC  [1] 0xEE            header (NOT included in CRC)
  [2]    same bitfield as control byte 2; bit 7 = timeout fault (clear by sending timeout bit 0)
  [3]    int8 drive temperature (degC), [4] uint8 winding temp (degC)
  [5]    supply voltage, counts/2 = volts
  [6:8]  torque int16 (2560 = 1 Nm, rotor), [8:10] speed int16 (64/(2pi) = 1 rad/s, rotor)
  [10:14] pos int32 (32768/(2pi) = 1 rad, rotor)
  [14:18] MError uint32 bitfield (fault stops the motor), [18:20] MWarning bits, [20:22] reserved
  [22:26] CRC32-MPEG2 over bytes 2..21

The guide warns every parameter above is rotor-side: divide/multiply by the gear
ratio to get output-side values. The ratio is a bench calibration item (rotate the
output shaft exactly one turn and count rotor revolutions). This module takes the
values in OUTPUT units and converts, assuming an ideal gearbox:
  pos/spd:  rotor = output * ratio
  torque:   rotor = output / ratio
  kp/kd:    rotor = output / ratio^2
"""
from __future__ import annotations

import struct

CTRL_HEADER = b"\xfe\xee"
RET_HEADER = b"\xfc\xee"
CTRL_LEN = 20
RET_LEN = 26

_TOR_PER_NM = 2560.0
_SPD_PER_RAD_S = 64.0 / (2 * 3.141592653589793)
_POS_PER_RAD = 32768.0 / (2 * 3.141592653589793)
_KPOS_PER_NM_RAD = 12800.0
_KSPD_PER_NM_RAD_S = 51200.0


def crc32_mpeg2(data: bytes) -> int:
    crc = 0xFFFFFFFF
    for b in data:
        crc ^= b << 24
        for _ in range(8):
            crc = ((crc << 1) ^ 0x04C11DB7) & 0xFFFFFFFF if crc & 0x80000000 else (crc << 1) & 0xFFFFFFFF
    return crc


def _clamp_i16(x: float) -> int:
    return max(-32768, min(32767, int(round(x))))


def _clamp_u16(x: float) -> int:
    return max(0, min(65535, int(round(x))))


def pack_control(motor_id: int, *, pos_rad: float = 0.0, spd_rad_s: float = 0.0,
                 torque_nm: float = 0.0, kp_nm_per_rad: float = 0.0,
                 kd_nm_per_rad_s: float = 0.0, gear_ratio: float,
                 status: int = 1, timeout_enable: bool = True) -> bytes:
    """Positional/MIT control frame. Angles/torques/stiffness in OUTPUT-side units."""
    if not 0 <= motor_id <= 15:
        raise ValueError("motor_id must be 0..15 (15 = broadcast)")
    if gear_ratio <= 0:
        raise ValueError("gear_ratio must be positive")
    b2 = ( motor_id & 0x0F) | ((status & 0x07) << 4) | (0x80 if timeout_enable else 0)
    pos_counts = int(round(pos_rad * gear_ratio * _POS_PER_RAD))
    pos_counts = max(-2**31, min(2**31 - 1, pos_counts))
    frame = bytearray(CTRL_LEN)
    frame[0:2] = CTRL_HEADER
    frame[2] = b2
    struct.pack_into("<h", frame, 4, _clamp_i16(torque_nm / gear_ratio * _TOR_PER_NM))
    struct.pack_into("<h", frame, 6, _clamp_i16(spd_rad_s * gear_ratio * _SPD_PER_RAD_S))
    struct.pack_into("<i", frame, 8, pos_counts)
    struct.pack_into("<H", frame, 12, _clamp_u16(kp_nm_per_rad / gear_ratio**2 * _KPOS_PER_NM_RAD))
    struct.pack_into("<H", frame, 14, _clamp_u16(kd_nm_per_rad_s / gear_ratio**2 * _KSPD_PER_NM_RAD_S))
    struct.pack_into("<I", frame, 16, crc32_mpeg2(bytes(frame[:16])))
    return bytes(frame)


def parse_return(frame: bytes, gear_ratio: float) -> dict:
    """Parse a 26-byte return frame. Values converted back to OUTPUT-side units."""
    if len(frame) < RET_LEN or frame[0:2] != RET_HEADER:
        raise ValueError("not an IM6014 return frame")
    want = struct.unpack_from("<I", frame, 22)[0]
    if crc32_mpeg2(frame[2:22]) != want:
        raise ValueError("CRC32 mismatch on return frame")
    b2 = frame[2]
    torque_counts, speed_counts = struct.unpack_from("<hh", frame, 6)
    pos_counts = struct.unpack_from("<i", frame, 10)[0]
    return {
        "id": b2 & 0x0F,
        "status": (b2 >> 4) & 0x07,
        "timeout_fault": bool(b2 & 0x80),
        "temp_drive_c": struct.unpack_from("<b", frame, 3)[0],
        "temp_winding_c": frame[4],
        "voltage_v": frame[5] / 2.0,
        "torque_nm": torque_counts / _TOR_PER_NM * gear_ratio,
        "speed_rad_s": speed_counts / _SPD_PER_RAD_S / gear_ratio,
        "pos_rad": pos_counts / _POS_PER_RAD / gear_ratio,
        "error_bits": struct.unpack_from("<I", frame, 14)[0],
        "warning_bits": struct.unpack_from("<H", frame, 18)[0],
    }


def find_return(buf: bytes, gear_ratio: float) -> tuple[dict, bytes] | None:
    """Scan a byte stream for the next valid return frame; None if incomplete."""
    i = buf.find(RET_HEADER)
    if i < 0 or len(buf) < i + RET_LEN:
        return None
    try:
        return parse_return(buf[i:i + RET_LEN], gear_ratio), buf[i + RET_LEN:]
    except ValueError:
        return None
