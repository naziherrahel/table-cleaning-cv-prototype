from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2

from .constants import DEFAULT_VIDEO_ROIS, ROI_SELECTOR_MAX_HEIGHT, ROI_SELECTOR_MAX_WIDTH, ROI_SELECTOR_WINDOW
from .core import Roi


def parse_roi(raw_value: str) -> Roi:
    parts = [part.strip() for part in raw_value.split(",")]
    if len(parts) != 4:
        raise ValueError("ROI must be provided as x,y,w,h.")
    x, y, w, h = map(int, parts)
    if w <= 0 or h <= 0:
        raise ValueError("ROI width and height must be positive.")
    return Roi(x, y, w, h)


def select_roi_with_scaling(first_frame, frame_width: int, frame_height: int) -> Optional[Roi]:
    selection_scale = min(
        ROI_SELECTOR_MAX_WIDTH / max(1, frame_width),
        ROI_SELECTOR_MAX_HEIGHT / max(1, frame_height),
        1.0,
    )
    if selection_scale < 1.0:
        preview = cv2.resize(
            first_frame,
            (
                max(1, int(round(frame_width * selection_scale))),
                max(1, int(round(frame_height * selection_scale))),
            ),
            interpolation=cv2.INTER_AREA,
        )
    else:
        preview = first_frame.copy()

    cv2.namedWindow(ROI_SELECTOR_WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(ROI_SELECTOR_WINDOW, preview.shape[1], preview.shape[0])
    selected = cv2.selectROI(ROI_SELECTOR_WINDOW, preview, fromCenter=False, showCrosshair=True)
    cv2.destroyWindow(ROI_SELECTOR_WINDOW)
    if selected[2] <= 0 or selected[3] <= 0:
        return None

    x, y, w, h = selected
    if selection_scale < 1.0:
        x = int(round(x / selection_scale))
        y = int(round(y / selection_scale))
        w = int(round(w / selection_scale))
        h = int(round(h / selection_scale))
    return Roi(int(x), int(y), int(w), int(h)).clamp(frame_width, frame_height)


def resolve_roi(
    first_frame,
    frame_width: int,
    frame_height: int,
    video_path: Path,
    roi_text: Optional[str],
    select_roi: bool,
    default_roi: Optional[Roi] = None,
) -> Roi:
    if roi_text:
        return parse_roi(roi_text).clamp(frame_width, frame_height)

    if select_roi:
        selected = select_roi_with_scaling(first_frame, frame_width, frame_height)
        if selected is not None:
            return selected

    if default_roi is not None:
        return default_roi.clamp(frame_width, frame_height)

    default = DEFAULT_VIDEO_ROIS.get(video_path.name)
    if default:
        return Roi(*default).clamp(frame_width, frame_height)

    raise ValueError(
        "No ROI was provided. Use --roi x,y,w,h or --select-roi. "
        f"No default ROI is configured for {video_path.name}."
    )
