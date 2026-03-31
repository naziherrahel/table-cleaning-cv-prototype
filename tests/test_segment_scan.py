from __future__ import annotations

import unittest

from table_cleaning_cv.segment_scan import ScanWindow, build_scan_windows, summarize_window


class SegmentScanTests(unittest.TestCase):
    def test_build_scan_windows_creates_overlapping_windows(self) -> None:
        windows = build_scan_windows(
            total_frames=5000,
            fps=15.0,
            start_frame=2700,
            end_frame=4050,
            window_frames=900,
            step_frames=450,
        )

        self.assertEqual(len(windows), 2)
        self.assertEqual((windows[0].start_frame, windows[0].end_frame), (2700, 3600))
        self.assertEqual((windows[1].start_frame, windows[1].end_frame), (3150, 4050))

    def test_summarize_window_marks_event_flags(self) -> None:
        summary = summarize_window(
            window=ScanWindow(start_frame=2700, end_frame=3600, start_sec=180.0, end_sec=240.0),
            events=[
                {
                    "event": "table_empty",
                    "timestamp_hhmmss": "00:03:44.667",
                },
                {
                    "event": "approach_after_empty",
                    "timestamp_hhmmss": "00:03:58.000",
                },
            ],
            normalized_events=[
                {"event_id": "evt-1"},
                {"event_id": "evt-2"},
            ],
        )

        self.assertEqual(summary["events_count"], 2)
        self.assertTrue(summary["has_table_empty"])
        self.assertTrue(summary["has_approach_after_empty"])
        self.assertEqual(summary["first_event_type"], "table_empty")
        self.assertEqual(summary["normalized_event_ids"], "evt-1,evt-2")


if __name__ == "__main__":
    unittest.main()
