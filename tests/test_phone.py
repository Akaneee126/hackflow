import unittest
from unittest.mock import patch

import numpy as np

from hackflow import local_detect


class PhoneDetectionTests(unittest.TestCase):
    def test_zoom_maps_to_original_pixels_and_filters_edges(self):
        frame = np.zeros((1080, 1440, 3), np.uint8)
        phone = dict(name="手机", box=[184, 143, 424, 613], center=[304, 378], score=.69)
        extra = [phone, dict(phone, name="鼠标"), dict(phone, box=[0, 5, 20, 30])]
        with patch.object(local_detect, "_infer", side_effect=[([], 65), (extra, 80)]) as infer:
            result = local_detect.recognize(frame, .55)
        self.assertEqual(infer.call_args.args[1], .55)
        self.assertEqual(result["objects"], [
            dict(phone, box=[544, 203, 784, 673], center=[664, 438])])

    def test_existing_phone_skips_zoom(self):
        with patch.object(local_detect, "_infer", return_value=([dict(name="手机")], 65)) as infer:
            local_detect.recognize(np.zeros((480, 640, 3), np.uint8))
        infer.assert_called_once()
