from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Iterable, List
from zoneinfo import ZoneInfo

from .config import ResolvedRuntimeConfig
from .core import Roi
from .utils import ensure_parent


PIPELINE_VERSION = "0.3.0"


@dataclass(frozen=True)
class RunContext:
    source_run_id: str
    source_ref: str
    source_name: str
    source_kind: str
    roi: Roi
    runtime: ResolvedRuntimeConfig
    fps: float
    processed_frames: int
    session_key: str | None = None
    session_started_at_utc: datetime | None = None


def build_run_context(
    source_ref: str,
    source_name: str,
    source_kind: str,
    roi: Roi,
    runtime: ResolvedRuntimeConfig,
    fps: float,
    processed_frames: int,
    session_key: str | None = None,
    session_started_at_utc: datetime | None = None,
) -> RunContext:
    normalized_session_start = None
    if session_started_at_utc is not None:
        if session_started_at_utc.tzinfo is None:
            normalized_session_start = session_started_at_utc.replace(tzinfo=timezone.utc)
        else:
            normalized_session_start = session_started_at_utc.astimezone(timezone.utc)
    run_key = "|".join(
        [
            source_ref,
            source_kind,
            runtime.deployment_id or "",
            runtime.restaurant_id or "",
            runtime.camera_id or "",
            runtime.table_id,
            "{0},{1},{2},{3}".format(roi.x, roi.y, roi.w, roi.h),
            runtime.model,
            PIPELINE_VERSION,
            session_key or "",
        ]
    )
    source_run_id = hashlib.sha1(run_key.encode("utf-8")).hexdigest()[:16]
    return RunContext(
        source_run_id=source_run_id,
        source_ref=source_ref,
        source_name=source_name,
        source_kind=source_kind,
        roi=roi,
        runtime=runtime,
        fps=fps,
        processed_frames=processed_frames,
        session_key=session_key,
        session_started_at_utc=normalized_session_start,
    )


def _format_datetime_iso(value: datetime | None) -> str | None:
    if value is None:
        return None
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _resolve_local_timestamp(value: datetime, timezone_name: str | None) -> str | None:
    if not timezone_name:
        return None
    try:
        return value.astimezone(ZoneInfo(timezone_name)).isoformat()
    except Exception:
        return None


def build_normalized_events(events: Iterable[Dict[str, Any]], run_context: RunContext) -> List[Dict[str, Any]]:
    normalized: List[Dict[str, Any]] = []
    roi = run_context.roi
    runtime = run_context.runtime

    for event in events:
        dedupe_seed = "|".join(
            [
                run_context.source_run_id,
                str(event["event"]),
                str(event["frame_index"]),
            ]
        )
        dedupe_key = hashlib.sha1(dedupe_seed.encode("utf-8")).hexdigest()[:20]
        occurred_at_utc = None
        occurred_at_local = None
        if run_context.session_started_at_utc is not None:
            occurred_dt = run_context.session_started_at_utc + timedelta(seconds=float(event["timestamp_sec"]))
            occurred_at_utc = _format_datetime_iso(occurred_dt)
            occurred_at_local = _resolve_local_timestamp(occurred_dt, runtime.timezone)
        normalized.append(
            {
                "event_id": dedupe_key,
                "dedupe_key": dedupe_key,
                "source_run_id": run_context.source_run_id,
                "session_key": run_context.session_key,
                "session_started_at_utc": _format_datetime_iso(run_context.session_started_at_utc),
                "pipeline_version": PIPELINE_VERSION,
                "model_name": runtime.model,
                "event_type": event["event"],
                "state": event["state"],
                "event_time_source": "video_relative" if run_context.source_kind == "file" else "stream_session_relative",
                "relative_timestamp_sec": float(event["timestamp_sec"]),
                "relative_timestamp_hhmmss": event["timestamp_hhmmss"],
                "occurred_at_utc": occurred_at_utc,
                "occurred_at_local": occurred_at_local,
                "artifact_refs": dict(event.get("artifact_refs") or {}),
                "frame_index": int(event["frame_index"]),
                "people_in_roi": int(event["people_in_roi"]),
                "signal_label": event.get("signal_label"),
                "presence_score": int(event.get("presence_score", 0)),
                "active_tracks": int(event.get("active_tracks", 0)),
                "occupying_tracks": int(event.get("occupying_tracks", 0)),
                "deployment_id": runtime.deployment_id,
                "restaurant_id": runtime.restaurant_id,
                "restaurant_name": runtime.restaurant_name,
                "city": runtime.city,
                "timezone": runtime.timezone,
                "camera_id": runtime.camera_id,
                "table_id": runtime.table_id,
                "source_kind": run_context.source_kind,
                "source_name": run_context.source_name,
                "source_ref": run_context.source_ref,
                "source_video_name": run_context.source_name if run_context.source_kind == "file" else None,
                "source_video_path": run_context.source_ref if run_context.source_kind == "file" else None,
                "roi": {"x": roi.x, "y": roi.y, "w": roi.w, "h": roi.h},
            }
        )

    return normalized


def write_normalized_events_jsonl(path: Path, events: Iterable[Dict[str, Any]]) -> None:
    ensure_parent(path)
    lines = [json.dumps(event, ensure_ascii=False, sort_keys=True) for event in events]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
