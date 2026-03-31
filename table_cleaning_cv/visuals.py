from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .constants import FONT_CANDIDATES, STATE_EMPTY, STATE_OCCUPIED
from .core import Detection, Roi
from .utils import ensure_parent, table_label


@lru_cache(maxsize=16)
def load_font(font_size: int) -> ImageFont.FreeTypeFont:
    for font_path in FONT_CANDIDATES:
        if Path(font_path).exists():
            return ImageFont.truetype(font_path, font_size)
    return ImageFont.load_default()


def bgr_to_rgb(color: Tuple[int, int, int]) -> Tuple[int, int, int]:
    return color[2], color[1], color[0]


def pil_text_size(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont) -> Tuple[int, int]:
    left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
    return right - left, bottom - top


def draw_text_items(
    frame,
    text_items: List[Dict[str, Any]],
) -> None:
    if not text_items:
        return

    pil_image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_image)

    for item in text_items:
        font = load_font(int(item.get("font_size", 28)))
        text = str(item["text"])
        x, y = item["origin"]
        fill = item.get("fill", (255, 255, 255))
        background = item.get("background")
        padding_x = int(item.get("padding_x", 8))
        padding_y = int(item.get("padding_y", 5))
        text_width, text_height = pil_text_size(draw, text, font)

        if background is not None:
            draw.rounded_rectangle(
                (
                    x,
                    y,
                    x + text_width + padding_x * 2,
                    y + text_height + padding_y * 2,
                ),
                radius=8,
                fill=background,
            )

        draw.text((x + padding_x, y + padding_y), text, font=font, fill=fill)

    frame[:] = cv2.cvtColor(np.asarray(pil_image), cv2.COLOR_RGB2BGR)


def state_color(state: str) -> Tuple[int, int, int]:
    if state == STATE_OCCUPIED:
        return 0, 0, 255
    if state == STATE_EMPTY:
        return 0, 190, 0
    return 0, 215, 255


def draw_detections(
    frame,
    detections: Iterable[Detection],
    scale: float = 1.0,
    occupying_track_ids: Optional[Iterable[int]] = None,
    show_candidate_boxes: bool = False,
) -> None:
    occupying_ids = set(occupying_track_ids or [])
    for detection in detections:
        if not detection.relevant:
            continue
        is_occupying_detection = detection.track_id is not None and detection.track_id in occupying_ids
        if not is_occupying_detection and not show_candidate_boxes:
            continue
        x1, y1, x2, y2 = [int(round(value * scale)) for value in detection.box]
        color = (255, 120, 0) if is_occupying_detection else (0, 215, 255)
        track_label = "id {0}".format(detection.track_id) if detection.track_id is not None else "id ?"
        label = "{0}".format(track_label) if is_occupying_detection else "{0} канд.".format(track_label)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, label, (x1, max(24, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
        anchor_x = int(round(detection.anchor_point[0] * scale))
        anchor_y = int(round(detection.anchor_point[1] * scale))
        cv2.circle(frame, (anchor_x, anchor_y), 5, color, -1)


def put_text_block(frame, lines: List[str], origin: Tuple[int, int]) -> None:
    x, y = origin
    font_size = 20
    font = load_font(font_size)
    pil_image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_image)
    text_sizes = [pil_text_size(draw, line, font) for line in lines]
    line_height = max(height for _, height in text_sizes) + 8
    box_width = max(300, max(width for width, _ in text_sizes) + 22)
    box_height = line_height * len(lines) + 14
    overlay = frame.copy()
    cv2.rectangle(overlay, (x, y - 16), (x + box_width, y - 16 + box_height), (10, 10, 10), -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)
    draw_text_items(
        frame,
        [
            {
                "text": line,
                "origin": (x + 6, y - 14 + idx * line_height),
                "font_size": font_size,
                "fill": (255, 255, 255),
                "padding_x": 0,
                "padding_y": 0,
            }
            for idx, line in enumerate(lines)
        ],
    )


def draw_roi_label(
    frame,
    text: str,
    roi: Roi,
    color: Tuple[int, int, int],
    scale: float = 1.0,
) -> None:
    x = int(round(roi.x * scale))
    y = int(round(roi.y * scale))
    draw_text_items(
        frame,
        [
            {
                "text": text,
                "origin": (x + 8, max(8, y - 48)),
                "font_size": 28,
                "fill": (255, 255, 255),
                "background": bgr_to_rgb(color),
                "padding_x": 10,
                "padding_y": 5,
            }
        ],
    )


def save_selected_roi_preview(image_path: Path, frame, roi: Roi, table_id: str) -> None:
    ensure_parent(image_path)
    preview = frame.copy()
    color = state_color(STATE_EMPTY)
    cv2.rectangle(preview, (roi.x, roi.y), (roi.x2, roi.y2), color, 4)
    draw_roi_label(preview, table_label(table_id), roi, color)
    if not cv2.imwrite(str(image_path), preview):
        raise RuntimeError(f"Failed to save selected ROI preview: {image_path}")
