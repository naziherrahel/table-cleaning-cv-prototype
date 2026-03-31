from __future__ import annotations

import unittest

from table_cleaning_cv.roi import parse_roi


class RoiParsingTests(unittest.TestCase):
    def test_parse_roi_reads_xywh(self) -> None:
        roi = parse_roi("10,20,30,40")
        self.assertEqual((roi.x, roi.y, roi.w, roi.h), (10, 20, 30, 40))

    def test_parse_roi_rejects_invalid_shape(self) -> None:
        with self.assertRaises(ValueError):
            parse_roi("10,20,30")


if __name__ == "__main__":
    unittest.main()
