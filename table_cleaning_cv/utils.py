from __future__ import annotations

from pathlib import Path

from .constants import (
    EVENT_APPROACH_AFTER_EMPTY,
    EVENT_TABLE_EMPTY,
    EVENT_TABLE_OCCUPIED,
    STATE_EMPTY,
    STATE_OCCUPIED,
    STATE_UNKNOWN,
)


def ensure_parent(path: Path) -> None:
    if path.parent != Path(""):
        path.parent.mkdir(parents=True, exist_ok=True)


def format_timestamp(seconds: float) -> str:
    total_ms = int(round(seconds * 1000))
    hours = total_ms // 3_600_000
    minutes = (total_ms % 3_600_000) // 60_000
    secs = (total_ms % 60_000) // 1000
    milliseconds = total_ms % 1000
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{milliseconds:03d}"


def state_label_ru(state: str) -> str:
    return {
        STATE_UNKNOWN: "неизвестно",
        STATE_EMPTY: "пусто",
        STATE_OCCUPIED: "занят",
    }.get(state, state)


def signal_label_ru(signal_label: str) -> str:
    return {
        "tracked_presence": "подтвержденный трек",
        "soft_track_hold": "мягкое удержание по треку",
        "occlusion_hold": "удержание при перекрытии",
        "candidate_track": "неподтвержденный трек",
        "edge_touch": "касание границы ROI",
        "none": "нет",
    }.get(signal_label, signal_label)


def event_label_ru(event_label: str) -> str:
    return {
        "none": "нет",
        EVENT_TABLE_EMPTY: "стол пустой",
        EVENT_TABLE_OCCUPIED: "стол занят",
        EVENT_APPROACH_AFTER_EMPTY: "подход после освобождения",
    }.get(event_label, event_label)


def table_label(table_id: str) -> str:
    return "Стол {0}".format(table_id.strip()) if table_id.strip() else "Стол"
