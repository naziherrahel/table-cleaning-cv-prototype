from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import cv2
from ultralytics import YOLO

from .analytics import build_event_timeline
from .config import resolve_runtime_config
from .contracts import build_normalized_events, build_run_context
from .pipeline import collect_sample_frames
from .roi import resolve_roi
from .utils import ensure_parent


@dataclass(frozen=True)
class ScanWindow:
    start_frame: int
    end_frame: int
    start_sec: float
    end_sec: float


def build_scan_windows(
    *,
    total_frames: int,
    fps: float,
    start_frame: int,
    end_frame: int,
    window_frames: int,
    step_frames: int,
) -> List[ScanWindow]:
    if window_frames <= 0:
        raise ValueError("window_frames must be positive.")
    if step_frames <= 0:
        raise ValueError("step_frames must be positive.")
    if end_frame <= start_frame:
        return []

    windows: List[ScanWindow] = []
    current = max(0, start_frame)
    capped_end = min(total_frames, end_frame) if total_frames else end_frame

    while current < capped_end:
        window_end = min(capped_end, current + window_frames)
        windows.append(
            ScanWindow(
                start_frame=current,
                end_frame=window_end,
                start_sec=current / fps if fps else 0.0,
                end_sec=window_end / fps if fps else 0.0,
            )
        )
        if window_end >= capped_end:
            break
        current += step_frames

    return windows


def summarize_window(
    *,
    window: ScanWindow,
    events: List[Dict[str, object]],
    normalized_events: List[Dict[str, object]],
) -> Dict[str, object]:
    event_types = [str(event["event"]) for event in events]
    return {
        "window_start_frame": window.start_frame,
        "window_end_frame": window.end_frame,
        "window_start_sec": round(window.start_sec, 3),
        "window_end_sec": round(window.end_sec, 3),
        "events_count": len(events),
        "event_types": ",".join(event_types),
        "has_table_empty": any(event_type == "table_empty" for event_type in event_types),
        "has_table_occupied": any(event_type == "table_occupied" for event_type in event_types),
        "has_approach_after_empty": any(event_type == "approach_after_empty" for event_type in event_types),
        "first_event_type": event_types[0] if event_types else "",
        "first_event_time": str(events[0]["timestamp_hhmmss"]) if events else "",
        "normalized_event_ids": ",".join(str(event["event_id"]) for event in normalized_events),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Scan a long video in short windows and report windows with CV events.")
    parser.add_argument("--video", required=True, help="Path to input MP4 video.")
    parser.add_argument("--config", help="Optional TOML runtime config with per-camera calibration and defaults.")
    parser.add_argument("--deployment-id", help="Optional deployment id from the TOML config.")
    parser.add_argument("--roi", help="Manual ROI as x,y,w,h in original frame coordinates.")
    parser.add_argument("--select-roi", action="store_true", default=None, help="Open ROI selector on the first frame.")
    parser.add_argument("--start-frame", type=int, help="Start scanning from this absolute source frame.")
    parser.add_argument("--start-sec", type=float, help="Start scanning from this source timestamp in seconds.")
    parser.add_argument("--end-frame", type=int, help="Stop scanning at this absolute source frame.")
    parser.add_argument("--end-sec", type=float, help="Stop scanning at this source timestamp in seconds.")
    parser.add_argument("--window-sec", type=float, default=60.0, help="Window size in seconds. Default: 60.")
    parser.add_argument("--step-sec", type=float, default=30.0, help="Window step in seconds. Default: 30.")
    parser.add_argument(
        "--output-csv",
        default="artifacts/segment_scan.csv",
        help="Path to CSV summary of scanned windows.",
    )
    parser.add_argument(
        "--output-json",
        default="artifacts/segment_scan.json",
        help="Path to JSON summary of scanned windows.",
    )
    parser.add_argument(
        "--only-with-events",
        action="store_true",
        help="Write only windows that contain at least one business event.",
    )
    return parser


def _resolve_scan_frame_args(args, fps: float, total_frames: int) -> tuple[int, int]:
    if args.start_frame is not None and args.start_sec is not None:
        raise ValueError("Use only one of --start-frame or --start-sec.")
    if args.end_frame is not None and args.end_sec is not None:
        raise ValueError("Use only one of --end-frame or --end-sec.")

    start_frame = max(0, int(round(args.start_sec * fps))) if args.start_sec is not None else max(0, int(args.start_frame or 0))
    end_frame = (
        max(start_frame + 1, int(round(args.end_sec * fps)))
        if args.end_sec is not None
        else (int(args.end_frame) if args.end_frame is not None else total_frames)
    )
    if total_frames:
        end_frame = min(end_frame, total_frames)
    return start_frame, end_frame


def scan_video_segments(args: argparse.Namespace) -> List[Dict[str, object]]:
    runtime = resolve_runtime_config(args)
    video_path = Path(args.video)
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    output_csv_path = Path(args.output_csv)
    output_json_path = Path(args.output_json)
    ensure_parent(output_csv_path)
    ensure_parent(output_json_path)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        ok, first_frame = cap.read()
        if not ok:
            raise RuntimeError(f"Could not read the first frame of {video_path}")

        roi = resolve_roi(
            first_frame,
            frame_width,
            frame_height,
            video_path,
            args.roi,
            bool(args.select_roi),
            default_roi=runtime.default_roi,
        )
        start_frame, end_frame = _resolve_scan_frame_args(args, fps, total_frames)
        window_frames = max(1, int(round(args.window_sec * fps)))
        step_frames = max(1, int(round(args.step_sec * fps)))
        windows = build_scan_windows(
            total_frames=total_frames,
            fps=fps,
            start_frame=start_frame,
            end_frame=end_frame,
            window_frames=window_frames,
            step_frames=step_frames,
        )

        model = YOLO(runtime.model)
        summaries: List[Dict[str, object]] = []

        for index, window in enumerate(windows, start=1):
            samples, processed_frames, _ = collect_sample_frames(
                cap=cap,
                model=model,
                roi=roi,
                fps=fps,
                frame_width=frame_width,
                frame_height=frame_height,
                frame_stride=runtime.frame_stride,
                context_padding=runtime.context_padding,
                conf_threshold=runtime.conf_threshold,
                overlap_threshold=runtime.overlap_threshold,
                center_margin_ratio=runtime.center_margin_ratio,
                imgsz=runtime.imgsz,
                device=runtime.device,
                tracker_config=runtime.tracker,
                min_occupancy_sec=runtime.min_occupancy_sec,
                occlusion_hold_sec=runtime.occlusion_hold_sec,
                table_id=runtime.table_id,
                show_candidate_boxes=False,
                max_frames=window.end_frame - window.start_frame,
                show=False,
                preview_scale=runtime.preview_scale,
                progress_every=max(1, runtime.progress_every),
                total_frames=total_frames,
                start_frame=window.start_frame,
            )
            events = build_event_timeline(samples, runtime.confirmation_steps, fps)
            run_context = build_run_context(str(video_path), video_path.name, "file", roi, runtime, fps, processed_frames)
            normalized_events = build_normalized_events(events, run_context)
            summary = summarize_window(window=window, events=events, normalized_events=normalized_events)
            if not args.only_with_events or summary["events_count"]:
                summaries.append(summary)
            print(
                "[scan] {0}/{1} window {2:.1f}-{3:.1f}s events={4}".format(
                    index,
                    len(windows),
                    window.start_sec,
                    window.end_sec,
                    summary["events_count"],
                )
            )

        output_csv_path.write_text(_to_csv(summaries), encoding="utf-8")
        output_json_path.write_text(json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8")
        return summaries
    finally:
        cap.release()


def _to_csv(rows: List[Dict[str, object]]) -> str:
    if not rows:
        return (
            "window_start_frame,window_end_frame,window_start_sec,window_end_sec,events_count,event_types,"
            "has_table_empty,has_table_occupied,has_approach_after_empty,first_event_type,first_event_time,normalized_event_ids\n"
        )
    headers = list(rows[0].keys())
    lines = [",".join(headers)]
    for row in rows:
        values = []
        for header in headers:
            text = str(row.get(header, ""))
            if "," in text or "\"" in text:
                text = '"' + text.replace('"', '""') + '"'
            values.append(text)
        lines.append(",".join(values))
    return "\n".join(lines) + "\n"


def main() -> None:
    args = build_arg_parser().parse_args()
    summaries = scan_video_segments(args)
    print("Scanned windows written: {0}".format(len(summaries)))


if __name__ == "__main__":
    main()
