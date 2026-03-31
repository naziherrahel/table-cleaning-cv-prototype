from __future__ import annotations

import textwrap
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from table_cleaning_cv.config import resolve_runtime_config


def make_args(config_path: Path, **overrides):
    payload = {
        "video": "videos/video_2.mp4",
        "source_uri": None,
        "source_uri_env": None,
        "config": str(config_path),
        "deployment_id": None,
        "output": "artifacts/output.mp4",
        "events_csv": "artifacts/events.csv",
        "delays_csv": "artifacts/delays.csv",
        "summary": "artifacts/summary.txt",
        "problem_frame": "artifacts/problem_frame.jpg",
        "roi": None,
        "select_roi": None,
        "model": None,
        "conf_threshold": None,
        "overlap_threshold": None,
        "center_margin_ratio": None,
        "context_padding": None,
        "frame_stride": None,
        "confirmation_steps": None,
        "max_frames": None,
        "imgsz": None,
        "device": None,
        "tracker": None,
        "min_occupancy_sec": None,
        "table_id": None,
        "occlusion_hold_sec": None,
        "show_candidate_boxes": None,
        "output_scale": None,
        "output_frame_step": None,
        "show": None,
        "preview_scale": None,
        "progress_every": None,
    }
    payload.update(overrides)
    return SimpleNamespace(**payload)


class ConfigResolutionTests(unittest.TestCase):
    def test_runtime_config_auto_matches_deployment_by_video_name(self) -> None:
        with TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir) / "runtime.toml"
            config_path.write_text(
                textwrap.dedent(
                    """
                    [defaults]
                    context_padding = 300
                    frame_stride = 7
                    table_id = "9"

                    [[deployments]]
                    id = "dodo-video-2"
                    restaurant_id = "RU-001"
                    restaurant_name = "Dodo Irkutsk"
                    city = "Irkutsk"
                    timezone = "Asia/Irkutsk"
                    camera_id = "hall-2"
                    table_id = "1"
                    video_patterns = ["video_2.mp4"]
                    roi = [291, 292, 929, 788]
                    min_occupancy_sec = 2.5
                    """
                ).strip(),
                encoding="utf-8",
            )

            runtime = resolve_runtime_config(make_args(config_path))

            self.assertEqual(runtime.deployment_id, "dodo-video-2")
            self.assertEqual(runtime.restaurant_name, "Dodo Irkutsk")
            self.assertEqual(runtime.camera_id, "hall-2")
            self.assertEqual(runtime.table_id, "1")
            self.assertEqual(runtime.context_padding, 300)
            self.assertEqual(runtime.frame_stride, 7)
            self.assertAlmostEqual(runtime.min_occupancy_sec, 2.5)
            self.assertIsNotNone(runtime.default_roi)
            self.assertEqual(runtime.source_kind, "file")
            self.assertEqual(
                (runtime.default_roi.x, runtime.default_roi.y, runtime.default_roi.w, runtime.default_roi.h),
                (291, 292, 929, 788),
            )
            self.assertFalse(runtime.pyrus.enabled)

    def test_cli_override_wins_over_config_value(self) -> None:
        with TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir) / "runtime.toml"
            config_path.write_text(
                textwrap.dedent(
                    """
                    [defaults]
                    context_padding = 300

                    [[deployments]]
                    id = "dodo-video-2"
                    table_id = "1"
                    video_patterns = ["video_2.mp4"]
                    roi = [291, 292, 929, 788]
                    """
                ).strip(),
                encoding="utf-8",
            )

            runtime = resolve_runtime_config(make_args(config_path, table_id="17", context_padding=180))

            self.assertEqual(runtime.table_id, "17")
            self.assertEqual(runtime.context_padding, 180)

    def test_pyrus_config_loads_field_map_and_event_filters(self) -> None:
        with TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir) / "runtime.toml"
            config_path.write_text(
                textwrap.dedent(
                    """
                    [defaults]
                    table_id = "1"

                    [pyrus]
                    enabled = true
                    form_id = 77
                    bot_login_env = "PYRUS_BOT_LOGIN"
                    bot_key_env = "PYRUS_SECURITY_KEY"
                    event_types = ["table_empty"]
                    attachment_artifacts = ["problem_frame", "summary"]

                    [pyrus.field_map]
                    event_id = "event_id"
                    table_id = "table_id"

                    [[deployments]]
                    id = "dodo-video-2"
                    video_patterns = ["video_2.mp4"]
                    roi = [291, 292, 929, 788]
                    """
                ).strip(),
                encoding="utf-8",
            )

            runtime = resolve_runtime_config(make_args(config_path))

            self.assertTrue(runtime.pyrus.enabled)
            self.assertEqual(runtime.pyrus.form_id, 77)
            self.assertEqual(runtime.pyrus.event_types, ("table_empty",))
            self.assertEqual(runtime.pyrus.field_map["event_id"], "event_id")
            self.assertEqual(runtime.pyrus.attachment_artifacts, ("problem_frame", "summary"))

    def test_stream_deployment_loads_source_metadata(self) -> None:
        with TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir) / "runtime.toml"
            config_path.write_text(
                textwrap.dedent(
                    """
                    [defaults]
                    table_id = "1"

                    [[deployments]]
                    id = "dodo-live-hall-02"
                    restaurant_id = "RU-001"
                    camera_id = "hall-cam-02"
                    source_kind = "stream"
                    source_label = "hall-cam-02-live"
                    stream_uri_env = "DODO_CAM_RTSP"
                    fps_hint = 15.0
                    roi = [291, 292, 929, 788]
                    """
                ).strip(),
                encoding="utf-8",
            )

            runtime = resolve_runtime_config(make_args(config_path, video=None, deployment_id="dodo-live-hall-02"))

            self.assertEqual(runtime.deployment_id, "dodo-live-hall-02")
            self.assertEqual(runtime.source_kind, "stream")
            self.assertEqual(runtime.source_label, "hall-cam-02-live")
            self.assertEqual(runtime.stream_uri_env, "DODO_CAM_RTSP")
            self.assertAlmostEqual(runtime.fps_hint, 15.0)


if __name__ == "__main__":
    unittest.main()
