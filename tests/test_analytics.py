from __future__ import annotations

import unittest

from table_cleaning_cv.analytics import build_event_timeline, build_events_dataframe, compute_delay_dataframe
from table_cleaning_cv.constants import EVENT_APPROACH_AFTER_EMPTY, EVENT_TABLE_EMPTY, EVENT_TABLE_OCCUPIED, STATE_EMPTY, STATE_OCCUPIED
from table_cleaning_cv.core import SampleFrame


def make_sample(frame_index: int, raw_state: str, people_in_roi: int = 0) -> SampleFrame:
    return SampleFrame(
        frame_index=frame_index,
        detections=[],
        people_in_roi=people_in_roi,
        strong_people=0,
        weak_people=0,
        active_tracks=0,
        occupying_tracks=0,
        occupying_track_ids=[],
        raw_state=raw_state,
        signal_label="none",
        presence_score=0,
    )


class AnalyticsTests(unittest.TestCase):
    def test_event_timeline_emits_empty_and_approach_sequence(self) -> None:
        samples = [
            make_sample(0, STATE_OCCUPIED, people_in_roi=1),
            make_sample(1, STATE_OCCUPIED, people_in_roi=1),
            make_sample(2, STATE_EMPTY),
            make_sample(3, STATE_EMPTY),
            make_sample(4, STATE_OCCUPIED, people_in_roi=1),
            make_sample(5, STATE_OCCUPIED, people_in_roi=1),
        ]

        events = build_event_timeline(samples, confirmation_steps=2, fps=1.0)

        self.assertEqual(
            [event["event"] for event in events],
            [EVENT_TABLE_EMPTY, EVENT_TABLE_OCCUPIED, EVENT_APPROACH_AFTER_EMPTY],
        )

    def test_delay_dataframe_pairs_empty_with_next_approach(self) -> None:
        events = [
            {
                "frame_index": 10,
                "timestamp_sec": 10.0,
                "timestamp_hhmmss": "00:00:10.000",
                "event": EVENT_TABLE_EMPTY,
                "state": STATE_EMPTY,
                "people_in_roi": 0,
            },
            {
                "frame_index": 25,
                "timestamp_sec": 25.0,
                "timestamp_hhmmss": "00:00:25.000",
                "event": EVENT_TABLE_OCCUPIED,
                "state": STATE_OCCUPIED,
                "people_in_roi": 1,
            },
            {
                "frame_index": 25,
                "timestamp_sec": 25.0,
                "timestamp_hhmmss": "00:00:25.000",
                "event": EVENT_APPROACH_AFTER_EMPTY,
                "state": STATE_OCCUPIED,
                "people_in_roi": 1,
            },
        ]

        delays_df = compute_delay_dataframe(build_events_dataframe(events))

        self.assertEqual(len(delays_df), 1)
        self.assertAlmostEqual(float(delays_df.iloc[0]["delay_sec"]), 15.0)


if __name__ == "__main__":
    unittest.main()
