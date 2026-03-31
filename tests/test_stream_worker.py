from __future__ import annotations

import unittest

from table_cleaning_cv.core import SampleFrame
from table_cleaning_cv.storage import initialize_event_store, record_worker_heartbeat
from table_cleaning_cv.stream_worker import RollingDelayTracker, RollingEventProcessor, compute_reconnect_delay


def make_sample(frame_index: int, raw_state: str, people_in_roi: int = 1) -> SampleFrame:
    return SampleFrame(
        frame_index=frame_index,
        detections=[],
        people_in_roi=people_in_roi,
        strong_people=people_in_roi,
        weak_people=0,
        active_tracks=people_in_roi,
        occupying_tracks=people_in_roi if raw_state == "occupied" else 0,
        occupying_track_ids=[1] if raw_state == "occupied" else [],
        raw_state=raw_state,
        signal_label="tracked_presence" if raw_state == "occupied" else "none",
        presence_score=people_in_roi * 5,
    )


class StreamWorkerLogicTests(unittest.TestCase):
    def test_rolling_event_processor_emits_approach_after_empty(self) -> None:
        processor = RollingEventProcessor(confirmation_steps=2)
        samples = [
            make_sample(0, "occupied"),
            make_sample(1, "occupied"),
            make_sample(2, "empty", people_in_roi=0),
            make_sample(3, "empty", people_in_roi=0),
            make_sample(4, "occupied"),
            make_sample(5, "occupied"),
        ]

        emitted = []
        for sample in samples:
            emitted.extend(processor.process_sample(sample, timestamp_sec=float(sample.frame_index)))

        event_types = [event["event"] for event in emitted]
        self.assertEqual(event_types, ["table_empty", "table_occupied", "approach_after_empty"])

    def test_rolling_delay_tracker_pairs_empty_with_next_approach(self) -> None:
        tracker = RollingDelayTracker()

        pairs = tracker.process_events(
            [
                {
                    "event": "table_empty",
                    "frame_index": 10,
                    "timestamp_sec": 10.0,
                    "timestamp_hhmmss": "00:00:10.000",
                },
                {
                    "event": "approach_after_empty",
                    "frame_index": 15,
                    "timestamp_sec": 12.5,
                    "timestamp_hhmmss": "00:00:12.500",
                },
            ]
        )

        self.assertEqual(len(pairs), 1)
        self.assertAlmostEqual(float(pairs[0]["delay_sec"]), 2.5)

    def test_compute_reconnect_delay_caps_exponential_backoff(self) -> None:
        delays = [compute_reconnect_delay(attempt, 1.0, 5.0) for attempt in range(1, 6)]
        self.assertEqual(delays, [1.0, 2.0, 4.0, 5.0, 5.0])

    def test_record_worker_heartbeat_creates_heartbeat_row(self) -> None:
        from pathlib import Path
        from tempfile import TemporaryDirectory
        import sqlite3

        with TemporaryDirectory() as temp_dir:
            db_path = Path(temp_dir) / "events.sqlite"
            initialize_event_store(db_path)
            record_worker_heartbeat(
                db_path,
                {
                    "worker_name": "hall-cam-02-worker",
                    "deployment_id": "dodo-live-hall-02",
                    "camera_id": "hall-cam-02",
                    "source_kind": "stream",
                    "source_ref": "rtsp://camera/stream1",
                    "status": "running",
                    "frames_seen": 150,
                    "emitted_events": 2,
                    "reconnect_count": 1,
                },
            )

            connection = sqlite3.connect(db_path)
            try:
                row = connection.execute(
                    "SELECT worker_name, status, frames_seen, emitted_events, reconnect_count FROM worker_heartbeats"
                ).fetchone()
            finally:
                connection.close()

            self.assertEqual(row, ("hall-cam-02-worker", "running", 150, 2, 1))


if __name__ == "__main__":
    unittest.main()
