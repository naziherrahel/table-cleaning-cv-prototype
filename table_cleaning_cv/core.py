from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

from .constants import (
    ANCHOR_Y_RATIO,
    STATE_UNKNOWN,
    STRONG_OVERLAP_RATIO,
    STRONG_TABLE_COVERAGE_RATIO,
    TRACK_DECAY,
    TRACK_MIN_STRONG_HITS,
    TRACK_MOTION_RATIO,
    TRACK_OCCUPANCY_MISS_TOLERANCE,
    TRACK_OCCUPANCY_SCORE,
    TRACK_SCORE_MAX,
    TRACK_STRONG_INCREMENT,
    TRACK_WEAK_INCREMENT,
    WEAK_TABLE_COVERAGE_RATIO,
)


@dataclass(frozen=True)
class Roi:
    x: int
    y: int
    w: int
    h: int

    @property
    def x2(self) -> int:
        return self.x + self.w

    @property
    def y2(self) -> int:
        return self.y + self.h

    @property
    def area(self) -> int:
        return max(self.w, 0) * max(self.h, 0)

    def as_xyxy(self) -> Tuple[int, int, int, int]:
        return self.x, self.y, self.x2, self.y2

    def expand(self, padding: int, frame_width: int, frame_height: int) -> "Roi":
        x1 = max(0, self.x - padding)
        y1 = max(0, self.y - padding)
        x2 = min(frame_width, self.x2 + padding)
        y2 = min(frame_height, self.y2 + padding)
        return Roi(x1, y1, x2 - x1, y2 - y1)

    def shrink(self, margin_ratio: float) -> "Roi":
        margin_x = int(self.w * margin_ratio)
        margin_y = int(self.h * margin_ratio)
        x1 = self.x + margin_x
        y1 = self.y + margin_y
        x2 = self.x2 - margin_x
        y2 = self.y2 - margin_y
        if x2 <= x1 or y2 <= y1:
            return self
        return Roi(x1, y1, x2 - x1, y2 - y1)

    def padded_for_center_check(self, margin_ratio: float, frame_width: int, frame_height: int) -> "Roi":
        margin_x = int(self.w * margin_ratio)
        margin_y = int(self.h * margin_ratio)
        return self.expand(max(margin_x, margin_y), frame_width, frame_height)

    def clamp(self, frame_width: int, frame_height: int) -> "Roi":
        x = min(max(self.x, 0), frame_width - 1)
        y = min(max(self.y, 0), frame_height - 1)
        x2 = min(max(self.x2, x + 1), frame_width)
        y2 = min(max(self.y2, y + 1), frame_height)
        return Roi(x, y, x2 - x, y2 - y)


@dataclass
class Detection:
    track_id: Optional[int]
    box: Tuple[float, float, float, float]
    anchor_point: Tuple[float, float]
    confidence: float
    overlap_ratio: float
    table_coverage_ratio: float
    core_overlap_ratio: float
    center_inside: bool
    center_inside_core: bool
    anchor_inside: bool
    anchor_inside_core: bool
    relevant: bool
    strong: bool


@dataclass
class SampleFrame:
    frame_index: int
    detections: List[Detection]
    people_in_roi: int
    strong_people: int
    weak_people: int
    active_tracks: int
    occupying_tracks: int
    occupying_track_ids: List[int]
    raw_state: str
    signal_label: str
    presence_score: int
    display_state: str = STATE_UNKNOWN
    last_event_label: str = "none"
    event_highlight_until: int = -1


@dataclass
class TrackState:
    track_id: int
    score: int = 0
    strong_hits: int = 0
    relevant_hits: int = 0
    consecutive_strong: int = 0
    anchor_hits: int = 0
    anchor_core_hits: int = 0
    consecutive_anchor_hits: int = 0
    consecutive_anchor_core_hits: int = 0
    last_seen_frame: int = -1
    last_anchor_point: Optional[Tuple[float, float]] = None
    average_motion: float = 0.0
    motion_updates: int = 0
    has_core_contact: bool = False
    missing_updates: int = 0

    def observe(
        self,
        detection: Detection,
        frame_index: int,
    ) -> None:
        if self.last_anchor_point is not None and self.last_seen_frame >= 0:
            frame_gap = max(1, frame_index - self.last_seen_frame)
            dx = detection.anchor_point[0] - self.last_anchor_point[0]
            dy = detection.anchor_point[1] - self.last_anchor_point[1]
            motion = ((dx * dx + dy * dy) ** 0.5) / float(frame_gap)
            if self.motion_updates == 0:
                self.average_motion = motion
            else:
                self.average_motion = 0.7 * self.average_motion + 0.3 * motion
            self.motion_updates += 1

        self.last_seen_frame = frame_index
        self.last_anchor_point = detection.anchor_point
        self.missing_updates = 0

        if detection.relevant:
            self.relevant_hits += 1

        if detection.anchor_inside:
            self.anchor_hits += 1
            self.consecutive_anchor_hits += 1
        else:
            self.consecutive_anchor_hits = 0

        if detection.anchor_inside_core:
            self.anchor_core_hits += 1
            self.consecutive_anchor_core_hits += 1
        else:
            self.consecutive_anchor_core_hits = 0

        if detection.strong:
            self.score = min(TRACK_SCORE_MAX, self.score + TRACK_STRONG_INCREMENT)
            self.strong_hits += 1
            self.consecutive_strong += 1
            self.has_core_contact = True
        elif detection.relevant:
            self.score = min(TRACK_SCORE_MAX, self.score + TRACK_WEAK_INCREMENT)
            self.consecutive_strong = 0
        else:
            self.score = max(0, self.score - TRACK_DECAY)
            self.consecutive_strong = 0

    def mark_missing(self) -> None:
        self.missing_updates += 1
        self.score = max(0, self.score - TRACK_DECAY)
        self.consecutive_strong = 0
        self.consecutive_anchor_hits = 0
        self.consecutive_anchor_core_hits = 0

    def is_recent(self, frame_index: int, stale_frames: int) -> bool:
        return self.last_seen_frame >= 0 and frame_index - self.last_seen_frame <= stale_frames

    def should_drop(self, frame_index: int, drop_frames: int) -> bool:
        return self.last_seen_frame >= 0 and frame_index - self.last_seen_frame > drop_frames and self.score == 0

    def is_occupying(self, roi: Roi, core_roi: Roi, min_core_hits: int) -> bool:
        motion_limit = max(20.0, min(roi.w, roi.h) * TRACK_MOTION_RATIO)
        stable_motion = self.motion_updates == 0 or self.average_motion <= motion_limit
        required_core_hits = max(TRACK_MIN_STRONG_HITS, min_core_hits)
        has_settled_anchor = self.consecutive_anchor_core_hits >= required_core_hits
        has_consistent_anchor = (
            self.anchor_core_hits >= required_core_hits
            and self.consecutive_anchor_hits >= required_core_hits
            and self.strong_hits >= TRACK_MIN_STRONG_HITS
        )
        recent_occlusion_hold = (
            self.has_core_contact
            and 0 < self.missing_updates <= TRACK_OCCUPANCY_MISS_TOLERANCE
            and self.last_anchor_point is not None
            and point_inside_roi(self.last_anchor_point, core_roi)
        )
        return (
            self.has_core_contact
            and stable_motion
            and (
                (self.score >= TRACK_OCCUPANCY_SCORE and (has_settled_anchor or has_consistent_anchor))
                or recent_occlusion_hold
            )
        )


class DebouncedStateTracker:
    def __init__(self, confirmation_steps: int) -> None:
        self.confirmation_steps = max(1, confirmation_steps)
        self.confirmed_state = STATE_UNKNOWN
        self.pending_state: Optional[str] = None
        self.pending_count = 0

    def update(self, raw_state: str) -> Tuple[bool, str, str]:
        previous_state = self.confirmed_state

        if self.confirmed_state == STATE_UNKNOWN:
            if self.pending_state == raw_state:
                self.pending_count += 1
            else:
                self.pending_state = raw_state
                self.pending_count = 1

            if self.pending_count >= self.confirmation_steps:
                self.confirmed_state = raw_state
                self.pending_state = None
                self.pending_count = 0
                return True, previous_state, self.confirmed_state

            return False, previous_state, self.confirmed_state

        if raw_state == self.confirmed_state:
            self.pending_state = None
            self.pending_count = 0
            return False, previous_state, self.confirmed_state

        if self.pending_state == raw_state:
            self.pending_count += 1
        else:
            self.pending_state = raw_state
            self.pending_count = 1

        if self.pending_count >= self.confirmation_steps:
            self.confirmed_state = raw_state
            self.pending_state = None
            self.pending_count = 0
            return True, previous_state, self.confirmed_state

        return False, previous_state, self.confirmed_state


def intersection_area(box_a: Tuple[float, float, float, float], box_b: Tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    return float((ix2 - ix1) * (iy2 - iy1))


def person_area(box: Tuple[float, float, float, float]) -> float:
    x1, y1, x2, y2 = box
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def box_center(box: Tuple[float, float, float, float]) -> Tuple[float, float]:
    x1, y1, x2, y2 = box
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0


def table_anchor(box: Tuple[float, float, float, float]) -> Tuple[float, float]:
    x1, y1, x2, y2 = box
    return (x1 + x2) / 2.0, y1 + (y2 - y1) * ANCHOR_Y_RATIO


def point_inside_roi(point: Tuple[float, float], roi: Roi) -> bool:
    x, y = point
    return roi.x <= x <= roi.x2 and roi.y <= y <= roi.y2


def detections_from_result(
    result,
    roi: Roi,
    context_roi: Roi,
    center_roi: Roi,
    core_roi: Roi,
    overlap_threshold: float,
) -> Tuple[List[Detection], int, int]:
    detections: List[Detection] = []
    strong_count = 0
    relevant_count = 0

    for box in result.boxes:
        x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
        track_id = int(box.id[0].item()) if box.id is not None else None
        full_box = (
            x1 + context_roi.x,
            y1 + context_roi.y,
            x2 + context_roi.x,
            y2 + context_roi.y,
        )
        anchor_point = table_anchor(full_box)
        overlap = intersection_area(full_box, roi.as_xyxy())
        core_overlap = intersection_area(full_box, core_roi.as_xyxy())
        ratio = overlap / max(person_area(full_box), 1.0)
        core_ratio = core_overlap / max(person_area(full_box), 1.0)
        table_coverage_ratio = overlap / max(float(roi.area), 1.0)
        center_inside = point_inside_roi(box_center(full_box), center_roi)
        center_inside_core = point_inside_roi(box_center(full_box), core_roi)
        anchor_inside = point_inside_roi(anchor_point, roi)
        anchor_inside_core = point_inside_roi(anchor_point, core_roi)
        strong = (
            anchor_inside_core
            or (anchor_inside and table_coverage_ratio >= STRONG_TABLE_COVERAGE_RATIO)
            or center_inside_core
            or core_ratio >= STRONG_OVERLAP_RATIO
        )
        relevant = anchor_inside or center_inside or ratio >= overlap_threshold or table_coverage_ratio >= WEAK_TABLE_COVERAGE_RATIO
        if relevant:
            relevant_count += 1
        if strong:
            strong_count += 1
        detections.append(
            Detection(
                track_id=track_id,
                box=full_box,
                anchor_point=anchor_point,
                confidence=float(box.conf[0].item()),
                overlap_ratio=ratio,
                table_coverage_ratio=table_coverage_ratio,
                core_overlap_ratio=core_ratio,
                center_inside=center_inside,
                center_inside_core=center_inside_core,
                anchor_inside=anchor_inside,
                anchor_inside_core=anchor_inside_core,
                relevant=relevant,
                strong=strong,
            )
        )

    return detections, relevant_count, strong_count
