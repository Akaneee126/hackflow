import struct
import unittest

from hackflow import im6014_protocol as p
from hackflow.arm import HybridJointArm, Im6014Yaw


def make_return(ratio=10.0, pos_rad=0.5, torque_nm=2.0, temp1=40, vol_v=48.0, err=0, motor=3, mode=1, timeout=False):
    f = bytearray(p.RET_LEN)
    f[0:2] = p.RET_HEADER
    f[2] = motor | mode << 4 | int(timeout) << 7
    struct.pack_into("<b", f, 3, temp1)
    f[4] = 55
    f[5] = int(vol_v * 2)
    struct.pack_into("<h", f, 6, int(round(torque_nm / ratio * 2560)))
    struct.pack_into("<h", f, 8, int(round(0.3 * ratio * 64 / (2 * 3.141592653589793))))
    struct.pack_into("<i", f, 10, int(round(pos_rad * ratio * 32768 / (2 * 3.141592653589793))))
    struct.pack_into("<I", f, 14, err)
    struct.pack_into("<I", f, 22, p.crc32_mpeg2(bytes(f[2:22])))
    return bytes(f)


class TestCrc(unittest.TestCase):
    def test_mpeg2_check_value(self):
        # CRC-32/MPEG-2 check value for b"123456789" is 0x0376E6E7
        self.assertEqual(p.crc32_mpeg2(b"123456789"), 0x0376E6E7)
        self.assertEqual(p.crc32_mpeg2(b""), 0xFFFFFFFF)


class TestControlFrame(unittest.TestCase):
    def test_layout_and_scaling(self):
        f = p.pack_control(2, pos_rad=1.0, spd_rad_s=0.5, torque_nm=5.0,
                           kp_nm_per_rad=100.0, kd_nm_per_rad_s=1.0, gear_ratio=10.0,
                           status=1, timeout_enable=True)
        self.assertEqual(len(f), 20)
        self.assertEqual(f[0:2], b"\xfe\xee")
        self.assertEqual(f[2], 2 | (1 << 4) | 0x80)
        self.assertEqual(f[3], 0)
        self.assertEqual(struct.unpack_from("<h", f, 4)[0], round(5.0 / 10 * 2560))
        self.assertEqual(struct.unpack_from("<h", f, 6)[0], round(0.5 * 10 * 64 / (2 * 3.141592653589793)))
        self.assertEqual(struct.unpack_from("<i", f, 8)[0], round(1.0 * 10 * 32768 / (2 * 3.141592653589793)))
        self.assertEqual(struct.unpack_from("<I", f, 16)[0], p.crc32_mpeg2(f[:16]))

    def test_stop_frame(self):
        f = p.pack_control(0, gear_ratio=38.0, status=0, timeout_enable=True)
        self.assertEqual(f[2], 0x80)
        self.assertEqual(struct.unpack_from("<i", f, 8)[0], 0)

    def test_bad_id_and_ratio_rejected(self):
        with self.assertRaises(ValueError):
            p.pack_control(16, gear_ratio=10.0)
        with self.assertRaises(ValueError):
            p.pack_control(0, gear_ratio=0.0)


class TestReturnFrame(unittest.TestCase):
    def test_parse(self):
        st = p.parse_return(make_return(), gear_ratio=10.0)
        self.assertEqual(st["id"], 3)
        self.assertEqual(st["status"], 1)
        self.assertEqual(st["temp_drive_c"], 40)
        self.assertEqual(st["temp_winding_c"], 55)
        self.assertAlmostEqual(st["voltage_v"], 48.0)
        self.assertAlmostEqual(st["torque_nm"], 2.0, places=3)
        self.assertAlmostEqual(st["pos_rad"], 0.5, places=3)
        self.assertAlmostEqual(st["speed_rad_s"], 0.3, places=2)

    def test_bad_crc_rejected(self):
        f = bytearray(make_return())
        f[24] ^= 0xFF
        with self.assertRaises(ValueError):
            p.parse_return(bytes(f), 10.0)

    def test_find_in_stream(self):
        stream = b"\x00\x11" + make_return() + b"tail"
        found = p.find_return(stream, 10.0)
        self.assertIsNotNone(found)
        st, rest = found
        self.assertEqual(st["id"], 3)
        self.assertEqual(rest, b"tail")
        self.assertIsNone(p.find_return(b"\x00\x11", 10.0))


class T:
    def __init__(self, replies=None):
        self.written = []
        self.replies = list(replies or [])

    def close(self):
        self.closed = True

    def write(self, data):
        self.written.append(data)

    def read(self, n):
        return self.replies.pop(0) if self.replies else b""


class TestIm6014Yaw(unittest.TestCase):
    def test_set_yaw_sends_foc_frame_and_parses_reply(self):
        t = T([make_return(ratio=38.0, motor=0)])
        yaw = Im6014Yaw(t, motor_id=0, gear_ratio=38.0)
        yaw.set_yaw(0.25, 0.4)
        frame = t.written[-1]
        self.assertEqual(frame[2] & 0x70, 1 << 4)  # status = FOC in bits 6:4
        self.assertTrue(frame[2] & 0x80)          # timeout protection enabled
        self.assertIsNotNone(yaw.last_status)

    def test_stop_sends_status0(self):
        t = T()
        Im6014Yaw(t, gear_ratio=38.0).stop()
        self.assertEqual(t.written[-1][2] & 0x70, 0)


class TestHybrid(unittest.TestCase):
    def build(self):
        from tests.test_socketcan import Bus, motors
        from hackflow.socketcan_arm import SocketCANArm, Axis, ROLES
        self.t = T()
        self.buses = {f"can{i}": Bus(i+1) for i in range(4)}
        self.rs = SocketCANArm(motors(), host=253, opener=self.buses.__getitem__)
        self.addCleanup(self.rs.close)
        self.arm = HybridJointArm(Im6014Yaw(self.t, motor_id=3), self.rs)
        self.axes = {r: Axis(0, 1, -1, 1, .4, .5) for r in ROLES}

    def enable(self):
        self.build()
        self.t.replies = [make_return(38, mode=0), make_return(38)]
        self.arm.enable(self.axes, watchdog_ticks=2000, yaw_zero=.1,
                        yaw_direction=-1, yaw_limits=(-2, 2))

    def test_split_dispatch(self):
        from hackflow.rs05_protocol import Param
        self.enable()
        self.t.replies = [make_return(38), make_return(38), make_return(38, mode=0)]
        self.arm.set_joints([.7, -.2, .3, .1], gripper=1., speed_cap=.5)
        self.assertEqual(struct.unpack_from("<i", self.t.written[-1],8)[0],
                         round(-.6*38*32768/(2*3.141592653589793)))
        self.assertEqual(struct.unpack_from("<h", self.t.written[-1],6)[0], 0)
        for bus, target in zip(self.buses.values(), [-.2,.3,.1,1.]):
            self.assertAlmostEqual(struct.unpack("<f", bus.values[Param.LOC_REF])[0], target)
        n = len(self.t.written)
        self.assertEqual(self.arm.status()["state"], "enabled")
        self.assertEqual(len(self.t.written), n)
        self.arm.home()
        self.arm.stop()
        self.assertEqual(self.arm.status()["state"], "stopped")

    def test_context_closes_all_devices(self):
        self.enable()
        self.t.replies = [make_return(38, mode=0)]
        with self.arm:
            self.t.in_waiting = 26
            with self.assertRaisesRegex(OSError, "buffered"):
                self.arm.home()
        self.assertTrue(self.t.closed)
        self.assertTrue(all(b.closed for b in self.buses.values()))
        self.assert_stopped()

    def test_yaw_faults(self):
        for reply in [b"", bytes(26), make_return(38, err=1), make_return(38,motor=1),
                      make_return(38, mode=0), make_return(38, timeout=True)]:
            with self.subTest(reply=reply):
                self.enable()
                self.t.replies = [reply, make_return(38, mode=0)]
                with self.assertRaises((OSError,ValueError)):
                    self.arm.home()
                self.assert_stopped()

    def assert_stopped(self):
        self.assertTrue(all(b.sent[-1] == 4 for b in self.buses.values()))
        self.assertEqual(self.t.written[-1][2] & 0x70, 0)
        self.assertEqual(self.arm.status()["state"], "fault")
        with self.assertRaises(RuntimeError):
            self.arm.home()

    def test_can_faults(self):
        for bus in range(4):
            with self.subTest(bus=bus):
                self.enable()
                self.t.replies = [make_return(38), make_return(38,mode=0)]
                self.buses[f"can{bus}"].failure = "offline"
                with self.assertRaises(OSError):
                    self.arm.home()
                self.assert_stopped()
                self.assertTrue(self.arm.status()["stop_errors"])

    def test_invalid_target_before_yaw(self):
        self.enable()
        self.t.replies = [make_return(38, mode=0)]
        with self.assertRaises(ValueError):
            self.arm.set_joints([.1, .2, .3, 1.2], 0)
        self.assertEqual(len(self.t.written), 3)
        self.assert_stopped()

    def test_stop_write_failure(self):
        self.enable()
        def disconnected(data):
            raise OSError("port gone")
        self.t.write = disconnected
        with self.assertRaises(OSError):
            self.arm.stop()
        self.assertTrue(all(b.sent[-1] == 4 for b in self.buses.values()))

    def test_startup_failure(self):
        self.build()
        with self.assertRaises(RuntimeError):
            self.arm.home()
        self.assertFalse(self.t.written)
        self.t.replies = [make_return(38, mode=0), make_return(38, mode=0)]
        self.buses["can2"].failure = "readback"
        with self.assertRaises(ValueError):
            self.arm.enable(self.axes, watchdog_ticks=2000, yaw_zero=0,
                            yaw_direction=1, yaw_limits=(-2,2))
        self.assert_stopped()


if __name__ == "__main__":
    unittest.main()
