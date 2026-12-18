import math
import struct
import unittest

from hackflow import kinematics, mcu_protocol
from hackflow.arm import CartesianArm, SerialMcuArm

G = kinematics.ArmGeometry(link1_mm=200, link2_mm=180, tool_mm=60, base_height_mm=80)


class TestKinematics(unittest.TestCase):
    def test_fk_ik_roundtrip(self):
        for target in [(200, 0, 60), (150, 120, 40), (80, -140, 120), (250, 60, 30)]:
            q = kinematics.inverse(*target, G)
            p = kinematics.forward(q, G)
            for got, want in zip(p, target):
                self.assertAlmostEqual(got, want, delta=1e-6)

    def test_elbow_up_geometry(self):
        q = kinematics.inverse(200, 0, 60, G)
        # elbow height vs the straight shoulder->wrist line: elbow must sit above it
        ex = 200 * math.cos(q[1])
        ez = G.base_height_mm + 200 * math.sin(q[1])
        wx = 200 - 60 * math.cos(-math.pi / 2)
        wz = 60 - G.base_height_mm - 60 * math.sin(-math.pi / 2)
        t = ex / wx if wx else 0
        line_z = G.base_height_mm + (wz - 0) * t
        self.assertGreater(ez, line_z)

    def test_tool_points_down(self):
        q = kinematics.inverse(180, 40, 50, G)
        self.assertAlmostEqual(q[1] + q[2] + q[3], -math.pi / 2, places=9)

    def test_unreachable_rejected(self):
        with self.assertRaises(ValueError):
            kinematics.inverse(1000, 0, 0, G)
        # wrist centre 5 mm from the shoulder axis: inside the |L1-L2| dead zone
        with self.assertRaises(ValueError):
            kinematics.inverse(5, 0, 20, G)


class TestProtocol(unittest.TestCase):
    def test_set_joints_roundtrip(self):
        frame = mcu_protocol.pack_set_joints(7, [0.1, -0.2, 0.3, 0.4], 0.5, 1.2)
        cmd, seq, payload, rest = mcu_protocol.try_parse(b"\x00\xff" + frame + b"tail")
        self.assertEqual((cmd, seq), (mcu_protocol.CMD_SET_JOINTS, 7))
        vals = struct.unpack("<6f", payload)
        self.assertEqual(vals[:4], (0.10000000149011612, -0.20000000298023224,
                                    0.30000001192092896, 0.40000000596046448))
        self.assertAlmostEqual(vals[4], 0.5, places=6)
        self.assertAlmostEqual(vals[5], 1.2, places=6)
        self.assertEqual(rest, b"tail")

    def test_corrupted_crc_rejected(self):
        frame = bytearray(mcu_protocol.pack_set_joints(1, [0, 0, 0, 0], 0.0))
        frame[-1] ^= 0xFF
        self.assertIsNone(mcu_protocol.try_parse(bytes(frame)))

    def test_incomplete_frame_waits(self):
        frame = mcu_protocol.pack(mcu_protocol.CMD_HOME, 3)
        self.assertIsNone(mcu_protocol.try_parse(frame[:4]))

    def test_status_parse(self):
        payload = struct.pack("<4f", 1, 2, 3, 4) + struct.pack("<4f", .1, .2, .3, .4) \
            + struct.pack("<f", 0.75) + bytes([0x05, 42])
        st = mcu_protocol.parse_status(payload)
        self.assertEqual(st["joints_rad"], [1, 2, 3, 4])
        self.assertEqual(st["faults"], 0x05)
        self.assertEqual(st["max_temp_c"], 42)


class FakeTransport:
    def __init__(self):
        self.written: list[bytes] = []
        self.responses: list[bytes] = []

    def write(self, data: bytes) -> None:
        self.written.append(data)

    def read(self, n: int) -> bytes:
        return self.responses.pop(0) if self.responses else b""


def status_frame(seq=1):
    payload = struct.pack("<4f", 0, 0, 0, 0) + struct.pack("<4f", 0, 0, 0, 0) \
        + struct.pack("<f", 0.0) + bytes([0, 30])
    return mcu_protocol.pack(mcu_protocol.RESP_STATUS, seq, payload)


class TestSerialArm(unittest.TestCase):
    def test_cartesian_move_sends_joint_frame(self):
        t = FakeTransport()
        arm = CartesianArm(SerialMcuArm(t), G)
        arm.move_to(200, 0, 60, speed=100)
        cmd, seq, payload, _ = mcu_protocol.try_parse(t.written[-1])
        self.assertEqual(cmd, mcu_protocol.CMD_SET_JOINTS)
        joints = struct.unpack_from("<4f", payload, 0)
        expect = kinematics.inverse(200, 0, 60, G)
        for got, want in zip(joints, expect):
            self.assertAlmostEqual(got, want, places=5)

    def test_grip_and_home(self):
        t = FakeTransport()
        arm = CartesianArm(SerialMcuArm(t), G)
        arm.grip(True)
        _, _, payload, _ = mcu_protocol.try_parse(t.written[-1])
        self.assertAlmostEqual(struct.unpack_from("<f", payload, 16)[0], 1.0, places=6)
        arm.home()
        cmd, _, _, _ = mcu_protocol.try_parse(t.written[-1])
        self.assertEqual(cmd, mcu_protocol.CMD_HOME)

    def test_status_query_parses_response(self):
        t = FakeTransport()
        t.responses = [b"noise" + status_frame()]
        arm = SerialMcuArm(t)
        st = arm.status()
        self.assertIsNotNone(st)
        self.assertEqual(st["max_temp_c"], 30)

    def test_unreachable_target_sends_nothing(self):
        t = FakeTransport()
        arm = CartesianArm(SerialMcuArm(t), G)
        with self.assertRaises(ValueError):
            arm.move_to(9999, 0, 0, 100)
        self.assertEqual(t.written, [])


if __name__ == "__main__":
    unittest.main()
