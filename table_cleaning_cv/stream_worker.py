from __future__ import annotations

import argparse
import csv
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional
from uuid import uuid4

import cv2
from ultralytics import YOLO

from .config import resolve_runtime_config
from .contracts import build_normalized_events, build_run_context
from .core import DebouncedStateTracker, SampleFrame
from .event_artifacts import artifact_paths_from_event, attach_event_snapshot_refs, build_event_snapshot_path, save_event_snapshot
from .integrations.pyrus import PyrusClient, PyrusSyncService
from .monitor import TableFrameAnalyzer
from .roi import resolve_roi
from .source import resolve_capture_source
from .storage import (
    initialize_event_store,
    record_pyrus_sync_results,
    record_worker_heartbeat,
    upsert_normalized_events,
    upsert_run_artifacts,
)
from .utils import ensure_parent, format_timestamp
from .visuals import save_selected_roi_preview


EVENT_HEADERS = [
    "frame_index",
    "timestamp_sec",
    "timestamp_hhmmss",
    "event",
    "state",
    "people_in_roi",
    "signal_label",
    "presence_score",
    "active_tracks",
    "occupying_tracks",
]

DELAY_HEADERS = [
    "empty_frame_index",
    "empty_timestamp_sec",
    "empty_timestamp_hhmmss",
    "approach_frame_index",
    "approach_timestamp_sec",
    "approach_timestamp_hhmmss",
    "delay_sec",
]


class RollingEventProcessor:
    def __init__(self, confirmation_steps: int) -> None:
        self.confirmation_steps = confirmation_steps
        self.reset()

    def reset(self) -> None:
        self.tracker = DebouncedStateTracker(self.confirmation_steps)
        self.seen_real_empty_event = False
        self.last_event_label = "none"
        self.event_highlight_until = -1

    @property
    def confirmed_state(self) -> str:
        return self.tracker.confirmed_state

    def process_sample(self, sample: SampleFrame, *, timestamp_sec: float) -> List[Dict[str, object]]:
        changed, previous_state, confirmed_state = self.tracker.update(sample.raw_state)
        sample.display_state = confirmed_state if confirmed_state != "unknown" else sample.raw_state

        events: List[Dict[str, object]] = []
        if changed:
            if previous_state == "unknown":
                sample.last_event_label = self.last_event_label
                sample.event_highlight_until = self.event_highlight_until
                return events

            timestamp_hhmmss = format_timestamp(timestamp_sec)
            base_event = {
                "frame_index": sample.frame_index,
                "timestamp_sec": timestamp_sec,
                "timestamp_hhmmss": timestamp_hhmmss,
                "state": confirmed_state,
                "people_in_roi": sample.people_in_roi,
                "signal_label": sample.signal_label,
                "presence_score": sample.presence_score,
                "active_tracks": sample.active_tracks,
                "occupying_tracks": sample.occupying_tracks,
            }

            if confirmed_state == "empty":
                events.append({**base_event, "event": "table_empty"})
                self.last_event_label = "table_empty"
                self.seen_real_empty_event = True
            elif confirmed_state == "occupied":
                events.append({**base_event, "event": "table_occupied"})
                self.last_event_label = "table_occupied"
                if previous_state == "empty" and self.seen_real_empty_event:
                    events.append({**base_event, "event": "approach_after_empty"})
                    self.last_event_label = "approach_after_empty"

            self.event_highlight_until = sample.frame_index + 1

        sample.last_event_label = self.last_event_label
        sample.event_highlight_until = self.event_highlight_until
        return events


class RollingDelayTracker:
    def __init__(self) -> None:
        self.pending_empty: Optional[Dict[str, object]] = None

    def process_events(self, events: Iterable[Dict[str, object]]) -> List[Dict[str, object]]:
        pairs: List[Dict[str, object]] = []
        for event in events:
            event_type = str(event.get("event") or "")
            if event_type == "table_empty":
                self.pending_empty = event
            elif event_type == "approach_after_empty" and self.pending_empty is not None:
                empty_event = self.pending_empty
                pairs.append(
                    {
                        "empty_frame_index": int(empty_event["frame_index"]),
                        "empty_timestamp_sec": float(empty_event["timestamp_sec"]),
                        "empty_timestamp_hhmmss": str(empty_event["timestamp_hhmmss"]),
                        "approach_frame_index": int(event["frame_index"]),
                        "approach_timestamp_sec": float(event["timestamp_sec"]),
                        "approach_timestamp_hhmmss": str(event["timestamp_hhmmss"]),
                        "delay_sec": float(event["timestamp_sec"]) - float(empty_event["timestamp_sec"]),
                    }
                )
                self.pending_empty = None
        return pairs


def compute_reconnect_delay(attempt: int, initial_sec: float, max_sec: float) -> float:
    capped_attempt = max(0, attempt - 1)
    return min(max_sec, initial_sec * (2**capped_attempt))


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Continuous stream worker for table-cleaning CV camera sessions.")
    parser.add_argument("--video", help="Optional local file source for validation of the continuous worker.")
    parser.add_argument("--source-uri", help="Camera stream URI, for example RTSP/HTTP.")
    parser.add_argument("--source-uri-env", help="Environment variable name that stores the camera stream URI.")
    parser.add_argument("--config", help="Optional TOML runtime config with per-camera calibration and defaults.")
    parser.add_argument("--deployment-id", help="Optional deployment id from the TOML config.")
    parser.add_argument("--roi", help="Manual ROI as x,y,w,h in original frame coordinates.")
    parser.add_argument("--select-roi", action="store_true", default=None, help="Open ROI selector on the first frame.")
    parser.add_argument("--start-frame", type=int, help="Optional source frame offset for seekable file validation runs.")
    parser.add_argument("--start-sec", type=float, help="Optional timestamp offset for seekable file validation runs.")
    parser.add_argument("--max-frames", type=int, help="Optional cap on processed frames for controlled validation runs.")
    parser.add_argument("--max-runtime-sec", type=float, help="Optional cap on worker uptime in seconds.")
    parser.add_argument("--worker-name", help="Optional worker name used in heartbeat logs.")
    parser.add_argument("--heartbeat-sec", type=float, default=30.0, help="Heartbeat interval in seconds.")
    parser.add_argument("--reconnect-initial-sec", type=float, default=1.0, help="Initial reconnect delay in seconds.")
    parser.add_argument("--reconnect-max-sec", type=float, default=30.0, help="Maximum reconnect delay in seconds.")
    parser.add_argument("--max-reconnects", type=int, help="Optional cap on reconnect attempts before the worker stops.")
    parser.add_argument("--normalized-events", default="artifacts/stream_events.normalized.jsonl", help="Rolling JSONL event sink.")
    parser.add_argument("--event-snapshots-dir", default="artifacts/stream_event_snapshots", help="Directory for per-event screenshots.")
    parser.add_argument("--events-csv", default="artifacts/stream_events.csv", help="Rolling event CSV sink.")
    parser.add_argument("--delays-csv", default="artifacts/stream_delays.csv", help="Rolling delay CSV sink.")
    parser.add_argument("--event-db", default="artifacts/stream_event_store.sqlite", help="SQLite event store path.")
    parser.add_argument("--summary", default="artifacts/stream_worker_summary.txt", help="Rolling worker summary path.")
    parser.add_argument("--heartbeat-log", default="artifacts/stream_heartbeats.jsonl", help="Heartbeat JSONL log path.")
    parser.add_argument("--selected-roi-output", default="artifacts/stream_selected_roi.jpg", help="Selected ROI preview path.")
    parser.add_argument("--problem-frame", default="artifacts/stream_problem_frame.jpg", help="Best ambiguous frame path.")
    parser.add_argument("--skip-pyrus-sync", action="store_true", help="Disable live Pyrus sync even if enabled in the config.")
    return parser


def _append_jsonl(path: Path, rows: Iterable[Dict[str, object]]) -> None:
    ensure_parent(path)
    with path.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _append_csv_rows(path: Path, headers: List[str], rows: Iterable[Dict[str, object]]) -> None:
    rows = list(rows)
    if not rows:
        return
    ensure_parent(path)
    file_exists = path.exists() and path.stat().st_size > 0
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=headers)
        if not file_exists:
            writer.writeheader()
        for row in rows:
            writer.writerow({header: row.get(header, "") for header in headers})


def _format_utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _write_summary(
    path: Path,
    *,
    worker_name: str,
    source_kind: str,
    source_ref: str,
    deployment_id: Optional[str],
    camera_id: Optional[str],
    status: str,
    source_run_id: str,
    session_key: str,
    frames_seen: int,
    samples_seen: int,
    emitted_events: int,
    reconnect_count: int,
    current_state: str,
    last_event_type: Optional[str],
    last_error: Optional[str],
    uptime_sec: float,
) -> None:
    ensure_parent(path)
    lines = [
        f"worker_name={worker_name}",
        f"source_kind={source_kind}",
        f"source_ref={source_ref}",
        f"deployment_id={deployment_id or ''}",
        f"camera_id={camera_id or ''}",
        f"status={status}",
        f"source_run_id={source_run_id}",
        f"session_key={session_key}",
        f"frames_seen={frames_seen}",
        f"samples_seen={samples_seen}",
        f"emitted_events={emitted_events}",
        f"reconnect_count={reconnect_count}",
        f"current_state={current_state}",
        f"last_event_type={last_event_type or ''}",
        f"last_error={last_error or ''}",
        f"uptime_sec={uptime_sec:.3f}",
        f"updated_at_utc={_format_utc_now()}",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _build_heartbeat(
    *,
    worker_name: str,
    runtime,
    source,
    status: str,
    source_run_id: str,
    session_key: str,
    started_monotonic: float,
    frames_seen: int,
    samples_seen: int,
    emitted_events: int,
    reconnect_count: int,
    current_state: str,
    last_frame_at_utc: Optional[str],
    last_event: Optional[Dict[str, object]],
    last_error: Optional[str],
    next_reconnect_delay_sec: Optional[float] = None,
) -> Dict[str, object]:
    uptime_sec = max(0.0, time.monotonic() - started_monotonic)
    return {
        "heartbeat_at_utc": _format_utc_now(),
        "worker_name": worker_name,
        "deployment_id": runtime.deployment_id,
        "camera_id": runtime.camera_id,
        "table_id": runtime.table_id,
        "restaurant_id": runtime.restaurant_id,
        "source_kind": source.kind,
        "source_ref": source.reference,
        "source_run_id": source_run_id,
        "session_key": session_key,
        "status": status,
        "uptime_sec": round(uptime_sec, 3),
        "frames_seen": frames_seen,
        "samples_seen": samples_seen,
        "emitted_events": emitted_events,
        "reconnect_count": reconnect_count,
        "current_state": current_state,
        "last_frame_at_utc": last_frame_at_utc,
        "last_event_id": last_event.get("event_id") if last_event else None,
        "last_event_type": last_event.get("event_type") if last_event else None,
        "last_event_at_utc": last_event.get("occurred_at_utc") if last_event else None,
        "last_event_relative_sec": last_event.get("relative_timestamp_sec") if last_event else None,
        "last_error": last_error,
        "next_reconnect_delay_sec": next_reconnect_delay_sec,
        "processing_fps_estimate": round(frames_seen / uptime_sec, 3) if uptime_sec > 0 else 0.0,
    }


def _emit_heartbeat(
    *,
    heartbeat: Dict[str, object],
    heartbeat_log_path: Path,
    event_db_path: Path,
    summary_path: Path,
) -> None:
    _append_jsonl(heartbeat_log_path, [heartbeat])
    record_worker_heartbeat(event_db_path, heartbeat)
    print(
        "[heartbeat] status={0} uptime={1:.1f}s frames={2} events={3} reconnects={4}".format(
            heartbeat["status"],
            float(heartbeat["uptime_sec"]),
            int(heartbeat["frames_seen"]),
            int(heartbeat["emitted_events"]),
            int(heartbeat["reconnect_count"]),
        )
    )
    _write_summary(
        summary_path,
        worker_name=str(heartbeat["worker_name"]),
        source_kind=str(heartbeat["source_kind"]),
        source_ref=str(heartbeat["source_ref"]),
        deployment_id=heartbeat.get("deployment_id"),
        camera_id=heartbeat.get("camera_id"),
        status=str(heartbeat["status"]),
        source_run_id=str(heartbeat["source_run_id"]),
        session_key=str(heartbeat["session_key"]),
        frames_seen=int(heartbeat["frames_seen"]),
        samples_seen=int(heartbeat["samples_seen"]),
        emitted_events=int(heartbeat["emitted_events"]),
        reconnect_count=int(heartbeat["reconnect_count"]),
        current_state=str(heartbeat["current_state"]),
        last_event_type=str(heartbeat["last_event_type"]) if heartbeat.get("last_event_type") else None,
        last_error=str(heartbeat["last_error"]) if heartbeat.get("last_error") else None,
        uptime_sec=float(heartbeat["uptime_sec"]),
    )


def _read_first_frame(cap: cv2.VideoCapture):
    ok, frame = cap.read()
    return ok, frame


def _resolve_start_frame(args, fps: float, total_frames: int, seekable: bool) -> int:
    if not seekable:
        if args.start_frame is not None or args.start_sec is not None:
            raise ValueError("Start offsets are supported only for seekable file sources.")
        return 0

    if args.start_frame is not None and args.start_sec is not None:
        raise ValueError("Use only one of --start-frame or --start-sec.")
    if args.start_sec is not None:
        start_frame = max(0, int(round(args.start_sec * fps)))
    else:
        start_frame = max(0, int(args.start_frame or 0))
    if total_frames and start_frame >= total_frames:
        raise ValueError("Start frame {0} is beyond the source length ({1} frames).".format(start_frame, total_frames))
    return start_frame


def run_worker(args: argparse.Namespace) -> None:
    started_at_utc = datetime.now(timezone.utc)
    started_monotonic = time.monotonic()
    session_key = "{0}-{1}".format(started_at_utc.strftime("%Y%m%dT%H%M%SZ"), uuid4().hex[:8])
    runtime = resolve_runtime_config(args)
    source = resolve_capture_source(args, runtime)
    worker_name = args.worker_name or runtime.camera_id or runtime.deployment_id or "table-cleaning-stream-worker"

    normalized_events_path = Path(args.normalized_events)
    event_snapshots_dir = Path(args.event_snapshots_dir)
    events_csv_path = Path(args.events_csv)
    delays_csv_path = Path(args.delays_csv)
    event_db_path = Path(args.event_db)
    summary_path = Path(args.summary)
    heartbeat_log_path = Path(args.heartbeat_log)
    selected_roi_path = Path(args.selected_roi_output)
    problem_frame_path = Path(args.problem_frame)
    for path in [
        normalized_events_path,
        event_snapshots_dir / ".keep",
        events_csv_path,
        delays_csv_path,
        event_db_path,
        summary_path,
        heartbeat_log_path,
        selected_roi_path,
        problem_frame_path,
    ]:
        ensure_parent(path)
    event_snapshots_dir.mkdir(parents=True, exist_ok=True)
    initialize_event_store(event_db_path)

    pyrus_service = None
    if runtime.pyrus.enabled and not args.skip_pyrus_sync:
        pyrus_service = PyrusSyncService(PyrusClient(runtime.pyrus), runtime.pyrus)

    event_processor = RollingEventProcessor(runtime.confirmation_steps)
    delay_tracker = RollingDelayTracker()
    roi = None
    source_run_id = ""
    run_context = None
    last_event: Optional[Dict[str, object]] = None
    last_error: Optional[str] = None
    last_frame_at_utc: Optional[str] = None
    frames_seen = 0
    samples_seen = 0
    emitted_events = 0
    reconnect_count = 0
    consecutive_disconnects = 0
    current_frame_index = 0
    next_heartbeat = time.monotonic() + max(1.0, float(args.heartbeat_sec))
    saved_problem_score = -1.0
    stop_requested = False

    while True:
        if stop_requested:
            break
        if args.max_runtime_sec is not None and time.monotonic() - started_monotonic >= args.max_runtime_sec:
            break

        cap = cv2.VideoCapture(source.open_target)
        if not cap.isOpened():
            last_error = "capture_open_failed"
            if not source.is_stream:
                raise RuntimeError("Failed to open source: {0}".format(source.reference))
            reconnect_count += 1
            consecutive_disconnects += 1
            delay_sec = compute_reconnect_delay(
                consecutive_disconnects,
                args.reconnect_initial_sec,
                args.reconnect_max_sec,
            )
            heartbeat = _build_heartbeat(
                worker_name=worker_name,
                runtime=runtime,
                source=source,
                status="disconnected",
                source_run_id=source_run_id,
                session_key=session_key,
                started_monotonic=started_monotonic,
                frames_seen=frames_seen,
                samples_seen=samples_seen,
                emitted_events=emitted_events,
                reconnect_count=reconnect_count,
                current_state=event_processor.confirmed_state,
                last_frame_at_utc=last_frame_at_utc,
                last_event=last_event,
                last_error=last_error,
                next_reconnect_delay_sec=delay_sec,
            )
            _emit_heartbeat(
                heartbeat=heartbeat,
                heartbeat_log_path=heartbeat_log_path,
                event_db_path=event_db_path,
                summary_path=summary_path,
            )
            if args.max_reconnects is not None and reconnect_count >= args.max_reconnects:
                break
            time.sleep(delay_sec)
            event_processor.reset()
            continue

        try:
            fps = cap.get(cv2.CAP_PROP_FPS) or source.fps_hint or runtime.fps_hint or 20.0
            frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            start_frame = _resolve_start_frame(args, fps, total_frames, source.is_seekable)
            ok, first_frame = _read_first_frame(cap)
            if not ok:
                last_error = "first_frame_unavailable"
                if not source.is_stream:
                    raise RuntimeError("Could not read the first frame from {0}".format(source.reference))
                reconnect_count += 1
                consecutive_disconnects += 1
                delay_sec = compute_reconnect_delay(
                    consecutive_disconnects,
                    args.reconnect_initial_sec,
                    args.reconnect_max_sec,
                )
                heartbeat = _build_heartbeat(
                    worker_name=worker_name,
                    runtime=runtime,
                    source=source,
                    status="disconnected",
                    source_run_id=source_run_id,
                    session_key=session_key,
                    started_monotonic=started_monotonic,
                    frames_seen=frames_seen,
                    samples_seen=samples_seen,
                    emitted_events=emitted_events,
                    reconnect_count=reconnect_count,
                    current_state=event_processor.confirmed_state,
                    last_frame_at_utc=last_frame_at_utc,
                    last_event=last_event,
                    last_error=last_error,
                    next_reconnect_delay_sec=delay_sec,
                )
                _emit_heartbeat(
                    heartbeat=heartbeat,
                    heartbeat_log_path=heartbeat_log_path,
                    event_db_path=event_db_path,
                    summary_path=summary_path,
                )
                if args.max_reconnects is not None and reconnect_count >= args.max_reconnects:
                    break
                time.sleep(delay_sec)
                event_processor.reset()
                continue

            source_path = Path(args.video) if getattr(args, "video", None) else Path(source.display_name)
            if roi is None:
                roi = resolve_roi(
                    first_frame,
                    frame_width,
                    frame_height,
                    source_path,
                    args.roi,
                    bool(args.select_roi),
                    default_roi=runtime.default_roi,
                )
                save_selected_roi_preview(selected_roi_path, first_frame, roi, runtime.table_id)
                run_context = build_run_context(
                    source.reference,
                    source.display_name,
                    source.kind,
                    roi,
                    runtime,
                    fps,
                    processed_frames=0,
                    session_key=session_key,
                    session_started_at_utc=started_at_utc if source.is_stream else None,
                )
                source_run_id = run_context.source_run_id
                upsert_run_artifacts(
                    event_db_path,
                    source_run_id,
                    {
                        "normalized_events": normalized_events_path,
                        "events_csv": events_csv_path,
                        "delays_csv": delays_csv_path,
                        "summary": summary_path,
                        "heartbeat_log": heartbeat_log_path,
                        "selected_roi": selected_roi_path,
                        "problem_frame": problem_frame_path,
                        "event_snapshots_dir": event_snapshots_dir,
                    },
                )

            analyzer = TableFrameAnalyzer(
                roi=roi,
                fps=fps,
                frame_width=frame_width,
                frame_height=frame_height,
                frame_stride=runtime.frame_stride,
                context_padding=runtime.context_padding,
                overlap_threshold=runtime.overlap_threshold,
                center_margin_ratio=runtime.center_margin_ratio,
                min_occupancy_sec=runtime.min_occupancy_sec,
                occlusion_hold_sec=runtime.occlusion_hold_sec,
            )
            consecutive_disconnects = 0

            model = YOLO(runtime.model)
            if source.is_seekable:
                prefetched_frame = first_frame if start_frame == 0 else None
                if start_frame > 0:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
                current_frame_index = start_frame if frames_seen == 0 else current_frame_index
            else:
                prefetched_frame = first_frame

            while True:
                if args.max_runtime_sec is not None and time.monotonic() - started_monotonic >= args.max_runtime_sec:
                    stop_requested = True
                    break
                if args.max_frames is not None and frames_seen >= args.max_frames:
                    stop_requested = True
                    break

                if prefetched_frame is not None:
                    frame = prefetched_frame
                    prefetched_frame = None
                    ok = True
                else:
                    ok, frame = cap.read()
                if not ok:
                    last_error = None if source.is_seekable else "capture_read_failed"
                    break

                last_frame_at_utc = _format_utc_now()
                sample = analyzer.process_frame(
                    frame=frame,
                    frame_index=current_frame_index,
                    model=model,
                    conf_threshold=runtime.conf_threshold,
                    imgsz=runtime.imgsz,
                    device=runtime.device,
                    tracker_config=runtime.tracker,
                )
                frames_seen += 1

                if sample is not None:
                    samples_seen += 1
                    event_timestamp_sec = (
                        current_frame_index / fps
                        if source.is_seekable
                        else max(0.0, time.monotonic() - started_monotonic)
                    )
                    rolling_events = event_processor.process_sample(sample, timestamp_sec=event_timestamp_sec)
                    if rolling_events and run_context is not None:
                        normalized_events = build_normalized_events(rolling_events, run_context)
                        snapshot_paths = {}
                        for event in normalized_events:
                            image_path = build_event_snapshot_path(event_snapshots_dir, event)
                            save_event_snapshot(
                                image_path=image_path,
                                frame=frame,
                                roi=roi,
                                table_id=runtime.table_id,
                                event=event,
                                sample=sample,
                                show_candidate_boxes=runtime.show_candidate_boxes,
                            )
                            snapshot_paths[str(event.get("event_id") or "")] = image_path
                        attach_event_snapshot_refs(normalized_events, snapshot_paths)
                        _append_csv_rows(events_csv_path, EVENT_HEADERS, rolling_events)
                        _append_jsonl(normalized_events_path, normalized_events)
                        upsert_normalized_events(event_db_path, normalized_events)
                        delay_rows = delay_tracker.process_events(rolling_events)
                        _append_csv_rows(delays_csv_path, DELAY_HEADERS, delay_rows)
                        emitted_events += len(normalized_events)
                        last_event = normalized_events[-1]

                        if pyrus_service is not None:
                            sync_results = []
                            for event in normalized_events:
                                event_artifacts = {
                                    "normalized_events": normalized_events_path,
                                    "selected_roi": selected_roi_path,
                                    "problem_frame": problem_frame_path,
                                    "summary": summary_path,
                                    "heartbeat_log": heartbeat_log_path,
                                }
                                event_artifacts.update(artifact_paths_from_event(event))
                                result = pyrus_service.sync_event(event, event_artifacts)
                                if not result.synced and result.skipped_reason not in {None, "event_type_not_enabled"}:
                                    print(
                                        "[pyrus] sync_failed event_id={0} reason={1}".format(
                                            result.event_id,
                                            result.skipped_reason,
                                        )
                                    )
                                sync_results.append(result)
                            if sync_results:
                                record_pyrus_sync_results(event_db_path, sync_results)

                if analyzer.best_problem_frame is not None and analyzer.best_problem_score > saved_problem_score:
                    if cv2.imwrite(str(problem_frame_path), analyzer.best_problem_frame):
                        saved_problem_score = analyzer.best_problem_score

                if time.monotonic() >= next_heartbeat and run_context is not None:
                    heartbeat = _build_heartbeat(
                        worker_name=worker_name,
                        runtime=runtime,
                        source=source,
                        status="running",
                        source_run_id=source_run_id,
                        session_key=session_key,
                        started_monotonic=started_monotonic,
                        frames_seen=frames_seen,
                        samples_seen=samples_seen,
                        emitted_events=emitted_events,
                        reconnect_count=reconnect_count,
                        current_state=event_processor.confirmed_state,
                        last_frame_at_utc=last_frame_at_utc,
                        last_event=last_event,
                        last_error=last_error,
                    )
                    _emit_heartbeat(
                        heartbeat=heartbeat,
                        heartbeat_log_path=heartbeat_log_path,
                        event_db_path=event_db_path,
                        summary_path=summary_path,
                    )
                    next_heartbeat = time.monotonic() + max(1.0, float(args.heartbeat_sec))

                current_frame_index += 1

            if not source.is_stream:
                break
            if stop_requested:
                break

            reconnect_count += 1
            consecutive_disconnects += 1
            delay_sec = compute_reconnect_delay(
                consecutive_disconnects,
                args.reconnect_initial_sec,
                args.reconnect_max_sec,
            )
            heartbeat = _build_heartbeat(
                worker_name=worker_name,
                runtime=runtime,
                source=source,
                status="disconnected",
                source_run_id=source_run_id,
                session_key=session_key,
                started_monotonic=started_monotonic,
                frames_seen=frames_seen,
                samples_seen=samples_seen,
                emitted_events=emitted_events,
                reconnect_count=reconnect_count,
                current_state=event_processor.confirmed_state,
                last_frame_at_utc=last_frame_at_utc,
                last_event=last_event,
                last_error=last_error,
                next_reconnect_delay_sec=delay_sec,
            )
            _emit_heartbeat(
                heartbeat=heartbeat,
                heartbeat_log_path=heartbeat_log_path,
                event_db_path=event_db_path,
                summary_path=summary_path,
            )
            if args.max_reconnects is not None and reconnect_count >= args.max_reconnects:
                break
            event_processor.reset()
            time.sleep(delay_sec)
        finally:
            cap.release()

        if not source.is_stream:
            break

    final_heartbeat = _build_heartbeat(
        worker_name=worker_name,
        runtime=runtime,
        source=source,
        status="stopped",
        source_run_id=source_run_id,
        session_key=session_key,
        started_monotonic=started_monotonic,
        frames_seen=frames_seen,
        samples_seen=samples_seen,
        emitted_events=emitted_events,
        reconnect_count=reconnect_count,
        current_state=event_processor.confirmed_state,
        last_frame_at_utc=last_frame_at_utc,
        last_event=last_event,
        last_error=last_error,
    )
    _emit_heartbeat(
        heartbeat=final_heartbeat,
        heartbeat_log_path=heartbeat_log_path,
        event_db_path=event_db_path,
        summary_path=summary_path,
    )


def main() -> None:
    args = build_arg_parser().parse_args()
    run_worker(args)


if __name__ == "__main__":
    main()
