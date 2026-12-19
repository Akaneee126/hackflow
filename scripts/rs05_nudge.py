#!/usr/bin/env python3
"""Single-motor RS05 nudge: CSP mode, tiny slow move of +delta rad and back.
Usage: python3 scripts/rs05_nudge.py [channel] [motor] [delta_rad]
Aborts on fault bits, wrong mode readback, or a STOP file in the working directory.
Always sends stop in a finally block. One owner per bus: close the Lingzu tool first."""
import socket, struct, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hackflow.rs05_protocol import RS05, Param  # noqa: E402

CH = sys.argv[1] if len(sys.argv) > 1 else "can3"
MOTOR = int(sys.argv[2]) if len(sys.argv) > 2 else 1
DELTA = float(sys.argv[3]) if len(sys.argv) > 3 else 0.1
HOST = 0xFD
EFF = 0x80000000
STOP_FILE = Path("STOP")

if abs(DELTA) > 0.2:
    sys.exit("delta too large for a first test (max 0.2 rad)")

sock = socket.socket(socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW)
sock.bind((CH,))
sock.settimeout(0.05)
m = RS05(MOTOR, HOST)


def send(frame):
    sock.send(struct.pack("=IB3x8s", frame.arbitration_id | EFF, 8, frame.data))


def drain(wait):
    out, end = [], time.time() + wait
    while time.time() < end:
        try:
            raw = sock.recv(16)
        except socket.timeout:
            continue
        cid, dlc = struct.unpack_from("=IB", raw)
        out.append((cid & 0x1FFFFFFF, raw[8:8 + dlc]))
    return out


def check_frames(frames):
    """Abort on fault bits found in any feedback (type 2) frame from our motor."""
    for cid, d in frames:
        if cid >> 24 & 31 == 2 and cid >> 8 & 0xFF == MOTOR:
            faults = cid >> 16 & 0x3F
            if faults:
                raise RuntimeError(f"fault bits 0x{faults:02X} in frame 0x{cid:08X} {d.hex(' ')}")


def read_param(param):
    send(m.read(param))
    for cid, d in drain(0.2):
        if cid >> 24 & 31 == 17:
            return m.parse_read(type("F", (), {"arbitration_id": cid, "data": bytes(d)})(), param)
    raise RuntimeError(f"no reply reading {param!r}")


def write_param(param, value):
    send(m.write(param, value))
    frames = drain(0.1)
    check_frames(frames)
    return frames


def hold(seconds, label):
    end = time.time() + seconds
    pos = None
    while time.time() < end:
        if STOP_FILE.exists():
            raise RuntimeError("STOP file present")
        pos = read_param(Param.POSITION)
        time.sleep(0.1)
    print(f"  {label}: mechPos = {pos:.4f} rad")
    return pos


try:
    send(m.clear_fault())
    check_frames(drain(0.2))
    p0 = read_param(Param.POSITION)
    print(f"start mechPos = {p0:.4f} rad, VBUS = {read_param(Param.BUS_VOLTAGE):.2f} V")

    write_param(Param.RUN_MODE, 5)
    mode = read_param(Param.RUN_MODE)
    if mode != 5:
        raise RuntimeError(f"run_mode readback {mode}, expected 5")
    print("run_mode = 5 (CSP)")

    send(m.enable())
    check_frames(drain(0.2))
    write_param(Param.LIMIT_SPEED, 0.2)
    write_param(Param.LIMIT_CURRENT, 2.0)
    write_param(Param.LIMIT_TORQUE, 1.0)
    print("limits: 0.2 rad/s, 2 A, 1 Nm")

    write_param(Param.LOC_REF, p0 + DELTA)
    hold(1.5, f"target {p0 + DELTA:.4f}")
    write_param(Param.LOC_REF, p0)
    hold(1.5, f"back to {p0:.4f}")
except (RuntimeError, OSError, KeyboardInterrupt) as e:
    print("ABORT:", e)
finally:
    try:
        send(m.stop())
        drain(0.2)
    except OSError as e:
        print("stop send failed:", e)
    sock.close()
    print("stop sent")
