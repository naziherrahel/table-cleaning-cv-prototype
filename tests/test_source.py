from __future__ import annotations

import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from table_cleaning_cv.config import PyrusConfig, ResolvedRuntimeConfig
from table_cleaning_cv.core import Roi
from table_cleaning_cv.source import resolve_capture_source


def make_runtime(**overrides) -> ResolvedRuntimeConfig:
    payload = {
        "config_path": Path("configs/dodo_demo.toml"),
        "deployment_id": "dodo-demo-video-2",
        "restaurant_id": "RU-DEMO-001",
        "restaurant_name": "Dodo Pizza Demo",
        "city": "Irkutsk",
        "timezone": "Asia/Irkutsk",
        "camera_id": "hall-cam-02",
        "default_roi": Roi(291, 292, 929, 788),
        "source_kind": "file",
        "source_label": None,
        "stream_uri": None,
        "stream_uri_env": None,
        "fps_hint": None,
        "pyrus": PyrusConfig(),
        "model": "yolov8n.pt",
        "conf_threshold": 0.40,
        "overlap_threshold": 0.03,
        "center_margin_ratio": 0.08,
        "context_padding": 220,
        "frame_stride": 10,
        "confirmation_steps": 3,
        "max_frames": None,
        "imgsz": 640,
        "device": "cpu",
        "tracker": "bytetrack.yaml",
        "min_occupancy_sec": 2.0,
        "table_id": "1",
        "occlusion_hold_sec": 2.0,
        "show_candidate_boxes": False,
        "output_scale": 0.5,
        "output_frame_step": 2,
        "show": False,
        "preview_scale": 0.6,
        "progress_every": 500,
    }
    payload.update(overrides)
    return ResolvedRuntimeConfig(**payload)


class SourceResolutionTests(unittest.TestCase):
    def test_file_source_resolves_seekable_path(self) -> None:
        with TemporaryDirectory() as temp_dir:
            video_path = Path(temp_dir) / "sample.mp4"
            video_path.write_bytes(b"demo")
            runtime = make_runtime()
            args = SimpleNamespace(video=str(video_path), source_uri=None, source_uri_env=None)

            source = resolve_capture_source(args, runtime)

            self.assertEqual(source.kind, "file")
            self.assertTrue(source.is_seekable)
            self.assertEqual(source.display_name, "sample.mp4")

    def test_stream_source_redacts_credentials_from_env_uri(self) -> None:
        runtime = make_runtime(
            deployment_id="dodo-live-hall-02",
            source_kind="stream",
            source_label="hall-cam-02-live",
            stream_uri_env="DODO_CAM_RTSP",
            fps_hint=15.0,
        )
        args = SimpleNamespace(video=None, source_uri=None, source_uri_env=None)

        previous = os.environ.get("DODO_CAM_RTSP")
        os.environ["DODO_CAM_RTSP"] = "rtsp://operator:secret@10.0.0.5:554/stream1?token=abc"
        try:
            source = resolve_capture_source(args, runtime)
        finally:
            if previous is None:
                del os.environ["DODO_CAM_RTSP"]
            else:
                os.environ["DODO_CAM_RTSP"] = previous

        self.assertEqual(source.kind, "stream")
        self.assertFalse(source.is_seekable)
        self.assertEqual(source.display_name, "hall-cam-02-live")
        self.assertEqual(source.reference, "rtsp://operator:***@10.0.0.5:554/stream1")
        self.assertAlmostEqual(source.fps_hint, 15.0)


if __name__ == "__main__":
    unittest.main()
