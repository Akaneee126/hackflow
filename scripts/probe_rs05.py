#!/usr/bin/env python3
"""Read-only RS05 probe: passive listen, then type-0 identify and type-17 reads.
Never sends enable, stop, mode writes or motion. One owner per bus: close the Lingzu tool first."""
import socket, struct, sys, time

EFF = 0x80000000
CHANNELS = sys.argv[1].split(",") if len(sys.argv) > 1 else ["can0", "can1", "can2", "can3"]
IDS = range(1, 5)
HOSTS = (0xFD, 0xFF)
READS = {0x701C: "VBUS", 0x7019: "mechPos", 0x7005: "run_mode"}


def open_bus(ch):
    s = socket.socket(socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW)
    s.bind((ch,))
    s.settimeout(0.05)
    return s


def send(s, arb, data=bytes(8)):
    try:
        s.send(struct.pack("=IB3x8s", arb | EFF, 8, data))
    except OSError:
        pass  # TX queue full: no node is acking this bus


def drain(s, wait):
    out, end = [], time.time() + wait
    while time.time() < end:
        try:
            raw = s.recv(16)
        except socket.timeout:
            continue
        cid, dlc = struct.unpack_from("=IB", raw)
        out.append((cid & 0x1FFFFFFF, raw[8:8 + dlc]))
    return out


def show(frames):
    for cid, d in frames:
        print(f"    id=0x{cid:08X} type={cid >> 24 & 31} data={d.hex(' ')}")


for ch in CHANNELS:
    print(f"== {ch}")
    try:
        s = open_bus(ch)
    except OSError as e:
        print("  open failed:", e)
        continue
    passive = drain(s, 1.0)
    print(f"  passive frames: {len(passive)}")
    show(passive[:5])
    for host in HOSTS:
        for m in IDS:
            send(s, 0 << 24 | host << 8 | m)
            frames = [f for f in drain(s, 0.15) if f[0] & 0xFF != m or f[0] >> 24 & 31 != 0]
            if frames:
                print(f"  host=0x{host:02X} motor={m}: replied")
                show(frames)
                for idx, name in READS.items():
                    send(s, 17 << 24 | host << 8 | m, struct.pack("<H6x", idx))
                    for cid, d in drain(s, 0.15):
                        if cid >> 24 & 31 == 17 and d[:2] == struct.pack("<H", idx):
                            fmt = "<B" if idx == 0x7005 else "<f"
                            print(f"    {name} = {struct.unpack_from(fmt, d, 4)[0]}")
    s.close()
