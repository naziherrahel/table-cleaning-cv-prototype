from __future__ import annotations

from typing import Any, Dict, List

import pandas as pd

from .constants import (
    EVENT_APPROACH_AFTER_EMPTY,
    EVENT_TABLE_EMPTY,
    EVENT_TABLE_OCCUPIED,
    STATE_EMPTY,
    STATE_OCCUPIED,
    STATE_UNKNOWN,
)
from .core import DebouncedStateTracker, SampleFrame
from .utils import format_timestamp


def build_event_timeline(
    samples: List[SampleFrame],
    confirmation_steps: int,
    fps: float,
) -> List[Dict[str, Any]]:
    tracker = DebouncedStateTracker(confirmation_steps)
    events: List[Dict[str, Any]] = []
    last_event_label = "none"
    event_highlight_until = -1
    seen_real_empty_event = False

    for sample in samples:
        changed, previous_state, confirmed_state = tracker.update(sample.raw_state)
        sample.display_state = confirmed_state if confirmed_state != STATE_UNKNOWN else sample.raw_state

        if changed:
            if previous_state == STATE_UNKNOWN:
                sample.last_event_label = last_event_label
                sample.event_highlight_until = event_highlight_until
                continue

            timestamp_sec = sample.frame_index / fps
            timestamp_hhmmss = format_timestamp(timestamp_sec)

            if confirmed_state == STATE_EMPTY:
                events.append(
                    {
                        "frame_index": sample.frame_index,
                        "timestamp_sec": timestamp_sec,
                        "timestamp_hhmmss": timestamp_hhmmss,
                        "event": EVENT_TABLE_EMPTY,
                        "state": confirmed_state,
                        "people_in_roi": sample.people_in_roi,
                        "signal_label": sample.signal_label,
                        "presence_score": sample.presence_score,
                        "active_tracks": sample.active_tracks,
                        "occupying_tracks": sample.occupying_tracks,
                    }
                )
                last_event_label = EVENT_TABLE_EMPTY
                seen_real_empty_event = True
            elif confirmed_state == STATE_OCCUPIED:
                events.append(
                    {
                        "frame_index": sample.frame_index,
                        "timestamp_sec": timestamp_sec,
                        "timestamp_hhmmss": timestamp_hhmmss,
                        "event": EVENT_TABLE_OCCUPIED,
                        "state": confirmed_state,
                        "people_in_roi": sample.people_in_roi,
                        "signal_label": sample.signal_label,
                        "presence_score": sample.presence_score,
                        "active_tracks": sample.active_tracks,
                        "occupying_tracks": sample.occupying_tracks,
                    }
                )
                last_event_label = EVENT_TABLE_OCCUPIED

                if previous_state == STATE_EMPTY and seen_real_empty_event:
                    events.append(
                        {
                            "frame_index": sample.frame_index,
                            "timestamp_sec": timestamp_sec,
                            "timestamp_hhmmss": timestamp_hhmmss,
                            "event": EVENT_APPROACH_AFTER_EMPTY,
                            "state": confirmed_state,
                            "people_in_roi": sample.people_in_roi,
                            "signal_label": sample.signal_label,
                            "presence_score": sample.presence_score,
                            "active_tracks": sample.active_tracks,
                            "occupying_tracks": sample.occupying_tracks,
                        }
                    )
                    last_event_label = EVENT_APPROACH_AFTER_EMPTY

            event_highlight_until = sample.frame_index + int(fps * 2)

        sample.last_event_label = last_event_label
        sample.event_highlight_until = event_highlight_until

    return events


def build_events_dataframe(events: List[Dict[str, Any]]) -> pd.DataFrame:
    if not events:
        return pd.DataFrame(
            columns=[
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
        )
    return pd.DataFrame(events)


def compute_delay_dataframe(events_df: pd.DataFrame) -> pd.DataFrame:
    pairs: List[Dict[str, Any]] = []
    last_empty_row = None

    for row in events_df.itertuples(index=False):
        if row.event == EVENT_TABLE_EMPTY:
            last_empty_row = row
        elif row.event == EVENT_APPROACH_AFTER_EMPTY and last_empty_row is not None:
            delay = float(row.timestamp_sec - last_empty_row.timestamp_sec)
            pairs.append(
                {
                    "empty_frame_index": int(last_empty_row.frame_index),
                    "empty_timestamp_sec": float(last_empty_row.timestamp_sec),
                    "empty_timestamp_hhmmss": last_empty_row.timestamp_hhmmss,
                    "approach_frame_index": int(row.frame_index),
                    "approach_timestamp_sec": float(row.timestamp_sec),
                    "approach_timestamp_hhmmss": row.timestamp_hhmmss,
                    "delay_sec": delay,
                }
            )
            last_empty_row = None

    if not pairs:
        return pd.DataFrame(
            columns=[
                "empty_frame_index",
                "empty_timestamp_sec",
                "empty_timestamp_hhmmss",
                "approach_frame_index",
                "approach_timestamp_sec",
                "approach_timestamp_hhmmss",
                "delay_sec",
            ]
        )
    return pd.DataFrame(pairs)
