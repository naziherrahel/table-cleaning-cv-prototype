from __future__ import annotations

import json
import unittest
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from table_cleaning_cv.config import PyrusConfig, ResolvedRuntimeConfig
from table_cleaning_cv.contracts import build_normalized_events, build_run_context, write_normalized_events_jsonl
from table_cleaning_cv.core import Roi


def make_runtime() -> ResolvedRuntimeConfig:
    return ResolvedRuntimeConfig(
        config_path=Path("configs/dodo_demo.toml"),
        deployment_id="dodo-demo-video-2",
        restaurant_id="RU-DEMO-001",
        restaurant_name="Dodo Pizza Demo",
        city="Irkutsk",
        timezone="Asia/Irkutsk",
        camera_id="hall-cam-02",
        default_roi=Roi(291, 292, 929, 788),
        source_kind="file",
        source_label=None,
        stream_uri=None,
        stream_uri_env=None,
        fps_hint=None,
        pyrus=PyrusConfig(),
        model="yolov8n.pt",
        conf_threshold=0.40,
        overlap_threshold=0.03,
        center_margin_ratio=0.08,
        context_padding=220,
        frame_stride=10,
        confirmation_steps=3,
        max_frames=None,
        imgsz=640,
        device="cpu",
        tracker="bytetrack.yaml",
        min_occupancy_sec=2.0,
        table_id="1",
        occlusion_hold_sec=2.0,
        show_candidate_boxes=False,
        output_scale=0.5,
        output_frame_step=2,
        show=False,
        preview_scale=0.6,
        progress_every=500,
    )


class ContractTests(unittest.TestCase):
    def test_normalized_events_include_deployment_metadata(self) -> None:
        runtime = make_runtime()
        run_context = build_run_context(
            "videos/video_2.mp4",
            "video_2.mp4",
            "file",
            Roi(291, 292, 929, 788),
            runtime,
            fps=15.0,
            processed_frames=100,
        )
        normalized = build_normalized_events(
            [
                {
                    "frame_index": 25,
                    "timestamp_sec": 25.0,
                    "timestamp_hhmmss": "00:00:25.000",
                    "event": "table_occupied",
                    "state": "occupied",
                    "people_in_roi": 1,
                    "signal_label": "tracked_presence",
                    "presence_score": 8,
                    "active_tracks": 1,
                    "occupying_tracks": 1,
                    "artifact_refs": {"event_snapshot": "artifacts/event_snapshots/evt-1.jpg"},
                }
            ],
            run_context,
        )

        self.assertEqual(len(normalized), 1)
        event = normalized[0]
        self.assertEqual(event["deployment_id"], "dodo-demo-video-2")
        self.assertEqual(event["camera_id"], "hall-cam-02")
        self.assertEqual(event["table_id"], "1")
        self.assertEqual(event["event_time_source"], "video_relative")
        self.assertEqual(event["source_kind"], "file")
        self.assertEqual(event["source_name"], "video_2.mp4")
        self.assertIsNone(event["occurred_at_utc"])
        self.assertEqual(event["artifact_refs"]["event_snapshot"], "artifacts/event_snapshots/evt-1.jpg")
        self.assertEqual(event["roi"]["w"], 929)
        self.assertTrue(event["event_id"])

    def test_stream_events_use_stream_session_time_source(self) -> None:
        runtime = make_runtime()
        stream_runtime = ResolvedRuntimeConfig(
            **{
                **runtime.__dict__,
                "deployment_id": "dodo-live-hall-02",
                "source_kind": "stream",
                "source_label": "hall-cam-02-live",
                "stream_uri_env": "DODO_CAM_RTSP",
                "fps_hint": 15.0,
            }
        )
        run_context = build_run_context(
            "rtsp://hall-cam-02/stream1",
            "hall-cam-02-live",
            "stream",
            Roi(291, 292, 929, 788),
            stream_runtime,
            fps=15.0,
            processed_frames=100,
            session_key="live-session-1",
            session_started_at_utc=datetime(2026, 4, 1, 10, 0, 0, tzinfo=timezone.utc),
        )
        normalized = build_normalized_events(
            [
                {
                    "frame_index": 30,
                    "timestamp_sec": 2.0,
                    "timestamp_hhmmss": "00:00:02.000",
                    "event": "approach_after_empty",
                    "state": "occupied",
                    "people_in_roi": 1,
                }
            ],
            run_context,
        )

        event = normalized[0]
        self.assertEqual(event["event_time_source"], "stream_session_relative")
        self.assertEqual(event["source_kind"], "stream")
        self.assertEqual(event["source_name"], "hall-cam-02-live")
        self.assertEqual(event["session_key"], "live-session-1")
        self.assertEqual(event["occurred_at_utc"], "2026-04-01T10:00:02Z")
        self.assertIsNone(event["source_video_name"])

    def test_jsonl_writer_persists_one_json_object_per_line(self) -> None:
        with TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "events.jsonl"
            write_normalized_events_jsonl(path, [{"event_id": "abc", "event_type": "table_empty"}])

            lines = path.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 1)
            self.assertEqual(json.loads(lines[0])["event_id"], "abc")


if __name__ == "__main__":
    unittest.main()
