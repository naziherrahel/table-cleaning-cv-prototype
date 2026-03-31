from __future__ import annotations

import math
from typing import Any, Dict, Optional

from ultralytics import YOLO

from .constants import CORE_SHRINK_RATIO, STATE_EMPTY, STATE_OCCUPIED, TRACK_DROP_MULTIPLIER, TRACK_STALE_MULTIPLIER
from .core import Roi, SampleFrame, TrackState, detections_from_result, intersection_area, point_inside_roi


class TableFrameAnalyzer:
    def __init__(
        self,
        *,
        roi: Roi,
        fps: float,
        frame_width: int,
        frame_height: int,
        frame_stride: int,
        context_padding: int,
        overlap_threshold: float,
        center_margin_ratio: float,
        min_occupancy_sec: float,
        occlusion_hold_sec: float,
    ) -> None:
        self.roi = roi
        self.fps = fps
        self.frame_stride = max(1, frame_stride)
        self.overlap_threshold = overlap_threshold
        self.context_roi = roi.expand(context_padding, frame_width, frame_height)
        self.center_roi = roi.padded_for_center_check(center_margin_ratio, frame_width, frame_height)
        self.core_roi = roi.shrink(CORE_SHRINK_RATIO)
        self.nearby_roi = roi.expand(160, frame_width, frame_height)
        self.stale_frames = max(1, self.frame_stride * TRACK_STALE_MULTIPLIER)
        self.drop_frames = max(1, self.frame_stride * TRACK_DROP_MULTIPLIER)
        self.min_occupancy_hits = max(1, int(math.ceil(min_occupancy_sec * fps / self.frame_stride)))
        self.occlusion_hold_frames = max(1, int(math.ceil(occlusion_hold_sec * fps)))
        self.track_states: Dict[int, TrackState] = {}
        self.last_occupied_evidence_frame = -10**9
        self.best_problem_frame: Optional[Any] = None
        self.best_problem_score = -1.0

    def reset_tracking(self) -> None:
        self.track_states = {}
        self.last_occupied_evidence_frame = -10**9

    def process_frame(
        self,
        *,
        frame,
        frame_index: int,
        model: YOLO,
        conf_threshold: float,
        imgsz: int,
        device: str,
        tracker_config: str,
    ) -> Optional[SampleFrame]:
        if frame_index % self.frame_stride != 0:
            return None

        crop = frame[self.context_roi.y : self.context_roi.y2, self.context_roi.x : self.context_roi.x2]
        result = model.track(
            crop,
            persist=True,
            tracker=tracker_config,
            classes=[0],
            conf=conf_threshold,
            imgsz=imgsz,
            device=device,
            verbose=False,
        )[0]
        detections, relevant_count, strong_count = detections_from_result(
            result=result,
            roi=self.roi,
            context_roi=self.context_roi,
            center_roi=self.center_roi,
            core_roi=self.core_roi,
            overlap_threshold=self.overlap_threshold,
        )
        weak_count = max(0, relevant_count - strong_count)
        seen_track_ids = set()

        for detection in detections:
            if detection.track_id is None:
                continue
            seen_track_ids.add(detection.track_id)
            state = self.track_states.get(detection.track_id)
            if state is None:
                state = TrackState(track_id=detection.track_id)
                self.track_states[detection.track_id] = state
            state.observe(detection, frame_index)

        for track_id in list(self.track_states.keys()):
            if track_id not in seen_track_ids:
                self.track_states[track_id].mark_missing()
            if self.track_states[track_id].should_drop(frame_index, self.drop_frames):
                del self.track_states[track_id]

        active_track_states = [
            state for state in self.track_states.values() if state.is_recent(frame_index, self.stale_frames) and state.score > 0
        ]
        occupying_track_states = [
            state for state in active_track_states if state.is_occupying(self.roi, self.core_roi, self.min_occupancy_hits)
        ]
        soft_occupancy_states = [
            state
            for state in active_track_states
            if state.has_core_contact and state.last_anchor_point is not None and point_inside_roi(state.last_anchor_point, self.roi)
        ]
        occupying_track_ids = sorted(state.track_id for state in occupying_track_states)
        hold_due_to_occlusion = False
        hold_due_to_soft_track = False
        if occupying_track_states:
            self.last_occupied_evidence_frame = frame_index
            raw_state = STATE_OCCUPIED
        elif soft_occupancy_states:
            hold_due_to_soft_track = True
            self.last_occupied_evidence_frame = frame_index
            raw_state = STATE_OCCUPIED
        elif frame_index - self.last_occupied_evidence_frame <= self.occlusion_hold_frames:
            hold_due_to_occlusion = True
            raw_state = STATE_OCCUPIED
        else:
            raw_state = STATE_EMPTY
        presence_score = max([state.score for state in active_track_states], default=0)

        if occupying_track_states:
            signal_label = "tracked_presence"
        elif hold_due_to_soft_track:
            signal_label = "soft_track_hold"
        elif hold_due_to_occlusion:
            signal_label = "occlusion_hold"
        elif active_track_states:
            signal_label = "candidate_track"
        elif weak_count > 0:
            signal_label = "edge_touch"
        else:
            signal_label = "none"

        sample = SampleFrame(
            frame_index=frame_index,
            detections=detections,
            people_in_roi=relevant_count,
            strong_people=strong_count,
            weak_people=weak_count,
            active_tracks=len(active_track_states),
            occupying_tracks=len(occupying_track_states),
            occupying_track_ids=occupying_track_ids,
            raw_state=raw_state,
            signal_label=signal_label,
            presence_score=presence_score,
        )

        nearby_people = sum(1 for detection in detections if intersection_area(detection.box, self.nearby_roi.as_xyxy()) > 0)
        problem_score = nearby_people * 10 + sum(detection.relevant for detection in detections)
        if problem_score > self.best_problem_score:
            self.best_problem_score = float(problem_score)
            self.best_problem_frame = frame.copy()

        return sample
