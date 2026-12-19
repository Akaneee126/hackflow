import unittest

from hackflow.rs05_protocol import Fault, Frame, Param, RS05


class TestRS05(unittest.TestCase):
    def setUp(self):
        self.motor = RS05(0x7f, 0xfd)

    def test_manual_section_4_1_15(self):
        request = Frame(0x1100fd7f, bytes.fromhex("1e 70 00 00 00 00 00 00"))
        reply = Frame(0x11007ffd, bytes.fromhex("1e 70 00 00 00 00 f0 41"))
        self.assertEqual(self.motor.read(Param.LOC_KP), request)
        self.assertEqual(self.motor.parse_read(reply, Param.LOC_KP), 30)

    def test_control(self):
        f = self.motor.control
        self.assertEqual(f(position_rad=-12.57, velocity_rad_s=50, kp=500, kd=0, torque_nm=5.5),
                         Frame(0x01ffff7f, bytes.fromhex("0000 ffff ffff 0000")))
        self.assertEqual(f(position_rad=0, velocity_rad_s=0, kp=0, kd=0, torque_nm=0),
                         Frame(0x017fff7f, bytes.fromhex("7fff 7fff 0000 0000")))
        for value in (51, float("nan"), float("inf"), True):
            with self.assertRaises(ValueError):
                f(position_rad=0, velocity_rad_s=value, kp=0, kd=0, torque_nm=0)

    def test_feedback(self):
        f = self.motor.feedback(Frame(0x02957ffd, bytes.fromhex("ffff 0000 8000 0177")))
        self.assertEqual(f.mode, 2)
        self.assertEqual(f.faults, Fault.STALL | Fault.OVERTEMP | Fault.UNDERVOLTAGE)
        self.assertEqual(f.position_rad, 12.57)
        self.assertEqual(f.velocity_rad_s, -50)
        self.assertAlmostEqual(f.torque_nm, 0, delta=.0001)
        self.assertEqual(f.temperature_c, 37.5)

    def test_management(self):
        self.assertEqual(self.motor.identify(), Frame(0xfd7f))
        self.assertEqual(self.motor.parse_identity(Frame(0x7ffe, b"12345678")), b"12345678")
        self.assertEqual(self.motor.enable(), Frame(0x0300fd7f))
        self.assertEqual(self.motor.stop(), Frame(0x0400fd7f))
        self.assertEqual(self.motor.clear_fault().data, bytes([1])+bytes(7))
        frame = Frame(0x15007ffd, bytes.fromhex("00000100 01000000"))
        self.assertEqual(self.motor.fault_words(frame), (65536, 1))

    def test_version(self):
        frame = Frame(0x02007ffd, bytes.fromhex("00c456 01020304 00"))
        self.assertEqual(self.motor.parse_version(frame), 0x01020304)
        with self.assertRaises(ValueError):
            self.motor.feedback(frame)

    def test_parameter_types(self):
        for param, value, hexdata in [(Param.RUN_MODE, 5, "0570 0000 05000000"),
                                      (Param.CAN_TIMEOUT, 20000, "2870 0000 204e0000"),
                                      (Param.LIMIT_TORQUE, 1.5, "0b70 0000 0000c03f")]:
            payload = bytes.fromhex(hexdata)
            self.assertEqual(self.motor.write(param, value), Frame(0x1200fd7f, payload))
            self.assertEqual(self.motor.parse_read(Frame(0x11007ffd, payload), param), value)

    def test_reject_invalid(self):
        for param, value in [(Param.RUN_MODE, 4), (Param.CAN_TIMEOUT, 0), (Param.POSITION, 1),
                             (Param.LIMIT_TORQUE, 6), (Param.RUN_MODE, 1.0)]:
            with self.assertRaises(ValueError):
                self.motor.write(param, value)
        for ident in (0x11017ffd, 0x11007ffc, 0x11007efd, 0x12007ffd, 0x11007ffd):
            with self.assertRaises(ValueError):
                self.motor.parse_read(Frame(ident, bytes.fromhex("1970 0000 00000000")), Param.VELOCITY)
        for ident, data in [(1 << 29, bytes(8)), (1, bytes(7)), (-1, bytes(8))]:
            with self.assertRaises(ValueError):
                Frame(ident, data)
