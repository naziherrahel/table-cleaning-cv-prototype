from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, Mapping, MutableMapping, Optional

import cv2

from .core import Roi, SampleFrame
from .utils import ensure_parent, event_label_ru, table_label
from .visuals import draw_detections, draw_roi_label, put_text_block, state_color


def _snapshot_filename(event: Mapping[str, object]) -> str:
    event_id = str(event.get("event_id") or "event")
    event_type = str(event.get("event_type") or event.get("event") or "event")
    safe_type = event_type.replace(" ", "_")
    return "{0}_{1}.jpg".format(safe_type, event_id)


def build_event_snapshot_path(output_dir: Path, event: Mapping[str, object]) -> Path:
    return output_dir / _snapshot_filename(event)


def save_event_snapshot(
    *,
    image_path: Path,
    frame,
    roi: Roi,
    table_id: str,
    event: Mapping[str, object],
    sample: Optional[SampleFrame] = None,
    show_candidate_boxes: bool = False,
) -> Path:
    ensure_parent(image_path)
    preview = frame.copy()
    state = str(event.get("state") or getattr(sample, "raw_state", "unknown"))
    color = state_color(state)
    cv2.rectangle(preview, (roi.x, roi.y), (roi.x2, roi.y2), color, 4)

    if sample is not None:
        draw_detections(
            preview,
            sample.detections,
            occupying_track_ids=sample.occupying_track_ids,
            show_candidate_boxes=show_candidate_boxes,
        )

    draw_roi_label(preview, table_label(table_id), roi, color)
    put_text_block(
        preview,
        [
            "Событие: {0}".format(event_label_ru(str(event.get("event_type") or event.get("event") or ""))),
            "Столик: {0}".format(table_label(table_id)),
            "Время: {0}".format(event.get("relative_timestamp_hhmmss") or event.get("timestamp_hhmmss") or ""),
        ],
        origin=(18, 58),
    )
    if not cv2.imwrite(str(image_path), preview):
        raise RuntimeError(f"Failed to save event snapshot: {image_path}")
    return image_path


def attach_event_snapshot_refs(
    normalized_events: Iterable[MutableMapping[str, object]],
    snapshot_paths_by_event_id: Mapping[str, Path],
) -> Dict[str, Dict[str, Path]]:
    artifact_paths_by_event_id: Dict[str, Dict[str, Path]] = {}
    for event in normalized_events:
        event_id = str(event.get("event_id") or "")
        snapshot_path = snapshot_paths_by_event_id.get(event_id)
        artifact_refs = dict(event.get("artifact_refs") or {})
        if snapshot_path is not None:
            artifact_refs["event_snapshot"] = str(snapshot_path)
            artifact_paths_by_event_id[event_id] = {"event_snapshot": snapshot_path}
        event["artifact_refs"] = artifact_refs
    return artifact_paths_by_event_id


def artifact_paths_from_event(event: Mapping[str, object]) -> Dict[str, Path]:
    refs = event.get("artifact_refs") or {}
    if not isinstance(refs, dict):
        return {}
    return {str(name): Path(str(path)) for name, path in refs.items() if path}


def export_event_snapshots_from_video(
    *,
    video_source: str,
    normalized_events: Iterable[MutableMapping[str, object]],
    roi: Roi,
    table_id: str,
    output_dir: Path,
    sample_lookup: Optional[Mapping[int, SampleFrame]] = None,
    show_candidate_boxes: bool = False,
) -> Dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(video_source)
    if not capture.isOpened():
        raise RuntimeError(f"Failed to open video for event snapshot export: {video_source}")

    snapshot_paths: Dict[str, Path] = {}
    try:
        for event in normalized_events:
            frame_index = int(event.get("frame_index") or 0)
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ok, frame = capture.read()
            if not ok:
                continue
            image_path = build_event_snapshot_path(output_dir, event)
            sample = sample_lookup.get(frame_index) if sample_lookup is not None else None
            save_event_snapshot(
                image_path=image_path,
                frame=frame,
                roi=roi,
                table_id=table_id,
                event=event,
                sample=sample,
                show_candidate_boxes=show_candidate_boxes,
            )
            snapshot_paths[str(event.get("event_id") or "")] = image_path
    finally:
        capture.release()

    return snapshot_paths
