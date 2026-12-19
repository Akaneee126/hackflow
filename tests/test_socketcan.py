"""Offline RS05 tests. Optional integration only on Linux virtual CAN devices."""
import json
from pathlib import Path
import socket
import struct
from concurrent.futures import ThreadPoolExecutor
import unittest

from hackflow.socketcan_arm import Axis, ROLES, SocketCANArm, open_channel, pack, unpack
from hackflow.rs05_protocol import Frame, Param


def motors():
    path = Path(__file__).resolve().parents[1] / "config/default.json"
    return json.loads(path.read_text(encoding="utf-8-sig"))["arm"]["motors"]


class Bus:
    def __init__(self, motor):
        self.motor = motor
        self.values = {Param.POSITION: bytes(4)}
        self.mode = 0
        self.sent = []
        self.pending = None
        self.closed = False
        self.failure = None

    def close(self):
        self.closed = True

    def settimeout(self, timeout):
        self.blocking = True

    def setblocking(self, value):
        self.blocking = value

    def send(self, packet):
        frame = unpack(packet)
        kind = frame.arbitration_id >> 24
        if frame.arbitration_id & 65535 != 0xfd00 | self.motor:
            raise AssertionError("wrong channel or address")
        self.sent.append(kind)
        index = int.from_bytes(frame.data[:2], "little")
        source = self.motor << 8 | 0xfd
        if kind == 17:
            value = self.values[index]
            if self.failure == "readback" and index == Param.CAN_TIMEOUT:
                value = bytes(4)
            reply = Frame(17 << 24 | source, frame.data[:4]+value)
        else:
            if kind == 18:
                self.values[index] = frame.data[4:]
            elif kind == 3:
                self.mode = 2
            elif kind == 4:
                self.mode = 0
                if self.failure == "offline":
                    raise OSError("disconnected")
            reply = Frame(2 << 24 | self.mode << 22 | source)
        if self.failure == "fault":
            reply = Frame(21 << 24 | source, bytes([1])+bytes(7))
        if self.failure == "address":
            reply = Frame(reply.arbitration_id ^ 256, reply.data)
        if self.failure == "stall":
            reply = Frame(reply.arbitration_id | (1 << 20), reply.data)
        self.pending = None if self.failure in ("timeout", "offline") else pack(reply)
        return len(packet)

    def recv(self, size):
        if self.pending is None:
            if self.blocking:
                raise TimeoutError("no feedback")
            raise BlockingIOError
        packet, self.pending = self.pending, None
        return packet


class DriverTests(unittest.TestCase):
    def setUp(self):
        self.config = motors()
        self.axes = {name: Axis(.1, -1, -1, 1, .4, .5) for name in ROLES}
        self.buses = {f"can{i}": Bus(i+1) for i in range(4)}

    def driver(self):
        arm = SocketCANArm(self.config, host=253, opener=self.buses.__getitem__)
        self.addCleanup(arm.close)
        return arm

    def test_wire(self):
        frame = Frame(0x1100fd01, bytes(range(8)))
        self.assertEqual(pack(frame), struct.pack("=II", 0x9100fd01, 8)+frame.data)
        for ident, dlc in [(1,8), (0xc0000001,8), (0xa0000001,8), (0x80000001,7)]:
            with self.assertRaises(ValueError):
                unpack(struct.pack("=IB11x", ident, dlc))
        with self.assertRaises(ValueError):
            unpack(bytes(72))

    def test_open_and_close(self):
        arm = self.driver()
        with self.assertRaises(RuntimeError):
            arm.home()
        self.assertFalse(any(b.sent for b in self.buses.values()))
        self.assertEqual(arm.read_all(Param.POSITION), dict.fromkeys(ROLES, 0.))
        arm.enable(self.axes, watchdog_ticks=2000)
        arm.set_arm([.1, .2, .3], .5, .2)
        for bus, value in zip(self.buses.values(), [0., -.1, -.2, -.45]):
            self.assertAlmostEqual(struct.unpack("<f", bus.values[Param.LOC_REF])[0], value)
            self.assertAlmostEqual(struct.unpack("<f", bus.values[Param.LIMIT_SPEED])[0], .2)
        self.assertEqual(list(arm.status()["last_feedback"]), list(ROLES))
        arm.home()
        arm.close()
        self.assertTrue(all(b.closed and b.sent[-1] == 4 for b in self.buses.values()))

    def test_faults_stop_every_channel(self):
        for fault in ("timeout", "address", "stall", "fault", "offline", "stale"):
            with self.subTest(fault=fault):
                self.setUp()
                arm = self.driver()
                arm.enable(self.axes, watchdog_ticks=2000)
                bad = self.buses["can1"]
                bad.failure = fault
                if fault == "stale":
                    bad.pending = bytes(16)
                with self.assertRaisesRegex(OSError, "elbow"):
                    arm.home()
                self.assertTrue(all(b.sent[-1] == 4 for b in self.buses.values()))
                self.assertFalse(arm.status()["enabled"])
                with self.assertRaises(RuntimeError):
                    arm.enable(self.axes, watchdog_ticks=2000)

    def test_invalid_target(self):
        arm = self.driver()
        arm.enable(self.axes, watchdog_ticks=2000)
        with self.assertRaises(ValueError):
            arm.set_arm([0,0,0], 1.1)
        self.assertFalse(arm.status()["enabled"])

    def test_watchdog_mismatch(self):
        arm = self.driver()
        self.buses["can2"].failure = "readback"
        with self.assertRaisesRegex(ValueError, "CAN_TIMEOUT"):
            arm.enable(self.axes, watchdog_ticks=2000)
        self.assertTrue(all(3 not in b.sent for b in self.buses.values()))

    def test_configuration_and_cleanup(self):
        self.config["wrist"]["can"] = "can0"
        with self.assertRaises(ValueError):
            self.driver()
        self.config["wrist"]["can"] = "missing"
        with self.assertRaises(KeyError):
            self.driver()
        self.assertTrue(self.buses["can0"].closed and self.buses["can1"].closed)


@unittest.skipUnless(hasattr(socket, "AF_CAN") and all(
    Path(f"/sys/devices/virtual/net/vcan{i}").exists() for i in range(4)), "requires Linux vcan0..3")
class VirtualTests(unittest.TestCase):
    def test_four_real_sockets(self):
        def respond(bus, i):
            bus.settimeout(1)
            request = unpack(bus.recv(72))
            self.assertEqual(request.arbitration_id, 0x1100fd01+i)
            bus.send(pack(Frame(0x110001fd+(i<<8), request.data[:4]+struct.pack("<f", i))))
        config = motors()
        with ThreadPoolExecutor(4) as pool:
            futures = []
            for i, role in enumerate(ROLES):
                name = f"vcan{i}"
                config[role]["can"] = name
                bus = self.enterContext(open_channel(name))
                futures.append(pool.submit(respond, bus, i))
            with SocketCANArm(config, host=253, timeout=1) as arm:
                self.assertEqual(list(arm.read_all(Param.POSITION).values()), [0,1,2,3])
            for future in futures:
                future.result()
