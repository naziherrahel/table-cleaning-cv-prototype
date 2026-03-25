from __future__ import annotations

"""Прототип детекции состояний одного столика по видео.

Пайплайн такой:
1. Выбрать ROI столика.
2. Запускать YOLO только вокруг этого ROI.
3. Переводить детекции людей в более устойчивые track-based сигналы.
4. Сглаживать occupied/empty через простую state machine.
5. Сохранять видео, события и базовую аналитику по задержкам.
"""

import argparse
import math
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO


STATE_UNKNOWN = "unknown"
STATE_EMPTY = "empty"
STATE_OCCUPIED = "occupied"

EVENT_TABLE_EMPTY = "table_empty"
EVENT_TABLE_OCCUPIED = "table_occupied"
EVENT_APPROACH_AFTER_EMPTY = "approach_after_empty"

DEFAULT_VIDEO_ROIS: Dict[str, Tuple[int, int, int, int]] = {
    "video_1.mp4": (840, 600, 500, 790),
    "video_2.mp4": (291, 292, 929, 788),
}

# Ниже собраны эвристики, подобранные под задачу "один столик на одном видео":
# они отделяют реального гостя у столика от проходящих рядом людей.
CORE_SHRINK_RATIO = 0.18
STRONG_OVERLAP_RATIO = 0.08
STRONG_TABLE_COVERAGE_RATIO = 0.12
WEAK_TABLE_COVERAGE_RATIO = 0.03
ANCHOR_Y_RATIO = 0.72
TRACK_SCORE_MAX = 10
TRACK_STRONG_INCREMENT = 3
TRACK_WEAK_INCREMENT = 1
TRACK_DECAY = 2
TRACK_OCCUPANCY_SCORE = 6
TRACK_MIN_STRONG_HITS = 2
TRACK_STALE_MULTIPLIER = 2
TRACK_DROP_MULTIPLIER = 4
TRACK_MOTION_RATIO = 0.18
TRACK_OCCUPANCY_MISS_TOLERANCE = 3
INNER_ZONE_COLOR = (210, 210, 210)
FONT_CANDIDATES = (
    "C:/Windows/Fonts/segoeui.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
)
ROI_SELECTOR_MAX_WIDTH = 1440
ROI_SELECTOR_MAX_HEIGHT = 900
ROI_SELECTOR_WINDOW = "Select table ROI"


@dataclass(frozen=True)
class Roi:
    # Roi хранит один и тот же прямоугольник в нескольких удобных представлениях:
    # это упрощает и детекцию, и визуализацию, и обновление README.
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
    # TrackState накапливает признаки "это действительно гость у выбранного стола",
    # а не одиночная детекция на одном кадре.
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
        # Якорная точка у нижней части bbox лучше переживает частичные перекрытия,
        # чем проверка всей рамки человека целиком.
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
        # Возвращаем occupied не только по "идеальному" текущему треку,
        # но и по короткой инерции, если человек был у стола и временно пропал под лампой.
        return (
            self.has_core_contact
            and stable_motion
            and (
                (self.score >= TRACK_OCCUPANCY_SCORE and (has_settled_anchor or has_consistent_anchor))
                or recent_occlusion_hold
            )
        )


class DebouncedStateTracker:
    # Отдельный дебаунс защищает уже бизнес-события от дребезга детектора/трекера.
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prototype table cleaning event detector for one table ROI.")
    parser.add_argument("--video", required=True, help="Path to input MP4 video.")
    parser.add_argument("--output", default="artifacts/output.mp4", help="Path to annotated output video.")
    parser.add_argument("--events-csv", default="artifacts/events.csv", help="Path to event log CSV.")
    parser.add_argument("--delays-csv", default="artifacts/delays.csv", help="Path to paired delay CSV.")
    parser.add_argument("--summary", default="artifacts/summary.txt", help="Path to text summary.")
    parser.add_argument(
        "--problem-frame",
        default="artifacts/problem_frame.jpg",
        help="Path to a saved frame with nearby-people ambiguity around the monitored table.",
    )
    parser.add_argument("--roi", help="Manual ROI as x,y,w,h in original frame coordinates.")
    parser.add_argument(
        "--select-roi",
        action="store_true",
        help="Open an interactive ROI selector on the first frame if the environment supports OpenCV windows.",
    )
    parser.add_argument("--model", default="yolov8n.pt", help="Ultralytics model weights.")
    parser.add_argument("--conf-threshold", type=float, default=0.40, help="Minimum confidence for person detections.")
    parser.add_argument(
        "--overlap-threshold",
        type=float,
        default=0.03,
        help="Minimum intersection/person-area ratio to count a person as inside the table zone.",
    )
    parser.add_argument(
        "--center-margin-ratio",
        type=float,
        default=0.08,
        help="Extra ROI margin used when testing whether the person box center belongs to the table zone.",
    )
    parser.add_argument(
        "--context-padding",
        type=int,
        default=220,
        help="Extra pixels added around the ROI for cropped inference.",
    )
    parser.add_argument(
        "--frame-stride",
        type=int,
        default=10,
        help="Run YOLO every Nth frame and reuse the last state on the skipped frames.",
    )
    parser.add_argument(
        "--confirmation-steps",
        type=int,
        default=3,
        help="How many processed inference steps are required before a state change is accepted.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        help="Optional cap on processed frames for quick debugging runs.",
    )
    parser.add_argument("--imgsz", type=int, default=640, help="YOLO inference size.")
    parser.add_argument("--device", default="cpu", help="Ultralytics device string, for example cpu or 0.")
    parser.add_argument("--tracker", default="bytetrack.yaml", help="Ultralytics tracker config.")
    parser.add_argument(
        "--min-occupancy-sec",
        type=float,
        default=2.0,
        help="Minimum continuous tracked presence inside the inner table zone before the table becomes occupied.",
    )
    parser.add_argument("--table-id", default="1", help="Label or number of the monitored table for overlays.")
    parser.add_argument(
        "--occlusion-hold-sec",
        type=float,
        default=2.0,
        help="How long to keep the table occupied after the last confirmed seated track disappears briefly.",
    )
    parser.add_argument(
        "--show-candidate-boxes",
        action="store_true",
        help="Draw candidate boxes near the table for debugging. By default only confirmed table occupants are drawn.",
    )
    parser.add_argument(
        "--output-scale",
        type=float,
        default=0.5,
        help="Output video scale relative to the source frame size. Use 1.0 to keep original resolution.",
    )
    parser.add_argument(
        "--output-frame-step",
        type=int,
        default=2,
        help="Write every Nth input frame to the output video. 2 means a 20 FPS source becomes 10 FPS output.",
    )
    parser.add_argument("--show", action="store_true", help="Show a live preview window while processing.")
    parser.add_argument("--preview-scale", type=float, default=0.6, help="Scale factor for the live preview window.")
    parser.add_argument(
        "--progress-every",
        type=int,
        default=500,
        help="Print progress every N source frames during scan/render stages.",
    )
    return parser.parse_args()


def parse_roi(raw_value: str) -> Roi:
    parts = [part.strip() for part in raw_value.split(",")]
    if len(parts) != 4:
        raise ValueError("ROI must be provided as x,y,w,h.")
    x, y, w, h = map(int, parts)
    if w <= 0 or h <= 0:
        raise ValueError("ROI width and height must be positive.")
    return Roi(x, y, w, h)


def select_roi_with_scaling(first_frame, frame_width: int, frame_height: int) -> Optional[Roi]:
    # На больших кадрах OpenCV может открыть ROI-selector "слишком большим".
    # Поэтому сначала подгоняем изображение под экран, а потом переводим координаты обратно.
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
) -> Roi:
    if roi_text:
        return parse_roi(roi_text).clamp(frame_width, frame_height)

    if select_roi:
        selected = select_roi_with_scaling(first_frame, frame_width, frame_height)
        if selected is not None:
            return selected

    default = DEFAULT_VIDEO_ROIS.get(video_path.name)
    if default:
        return Roi(*default).clamp(frame_width, frame_height)

    raise ValueError(
        "No ROI was provided. Use --roi x,y,w,h or --select-roi. "
        f"No default ROI is configured for {video_path.name}."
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


def save_selected_roi_preview(image_path: Path, frame, roi: Roi, table_id: str) -> None:
    ensure_parent(image_path)
    preview = frame.copy()
    color = state_color(STATE_EMPTY)
    # В preview оставляем только основной ROI, чтобы артефакт для README был максимально простым.
    cv2.rectangle(preview, (roi.x, roi.y), (roi.x2, roi.y2), color, 4)
    draw_roi_label(preview, table_label(table_id), roi, color)
    if not cv2.imwrite(str(image_path), preview):
        raise RuntimeError(f"Failed to save selected ROI preview: {image_path}")


def update_readme_selection(readme_path: Path, video_path: Path, roi: Roi, table_id: str) -> None:
    if not readme_path.exists():
        return

    # README обновляется автоматически, чтобы описание выбранного стола не расходилось с реальным прогоном.
    start_marker = "<!-- AUTO_SELECTION_START -->"
    end_marker = "<!-- AUTO_SELECTION_END -->"
    content = readme_path.read_text(encoding="utf-8")
    if start_marker not in content or end_marker not in content:
        return

    block = "\n".join(
        [
            start_marker,
            "Этот блок обновляется автоматически после запуска `main.py`.",
            "",
            "Для текущего прогона выбрано `{0}`.".format(video_path.name),
            "",
            "Выбранный столик помечен как `{0}`.".format(table_label(table_id)),
            "",
            "ROI, зафиксированный после выбора мышью через `cv2.selectROI` или через `--roi`:",
            "",
            "- `x={0}`".format(roi.x),
            "- `y={0}`".format(roi.y),
            "- `w={0}`".format(roi.w),
            "- `h={0}`".format(roi.h),
            "",
            "Кадр с выбранным ROI также обновляется автоматически:",
            "",
            "![Selected ROI](artifacts/selected_table_roi.jpg)",
            end_marker,
        ]
    )
    prefix, suffix = content.split(start_marker, 1)
    _, tail = suffix.split(end_marker, 1)
    readme_path.write_text(prefix + block + tail, encoding="utf-8")


def update_readme_results(
    readme_path: Path,
    video_path: Path,
    roi: Roi,
    processed_frames: int,
    events_df: pd.DataFrame,
    delays_df: pd.DataFrame,
    output_width: int,
    output_height: int,
    output_fps: float,
) -> None:
    if not readme_path.exists():
        return

    # Блок результата синхронизируется с CSV/summary после каждого полного запуска.
    start_marker = "<!-- AUTO_RESULTS_START -->"
    end_marker = "<!-- AUTO_RESULTS_END -->"
    content = readme_path.read_text(encoding="utf-8")
    if start_marker not in content or end_marker not in content:
        return

    if delays_df.empty:
        mean_delay_text = "N/A"
        delay_lines = ["- валидных пар `empty -> next approach` не найдено"]
    else:
        mean_delay_text = "{0:.2f} сек".format(float(delays_df["delay_sec"].mean()))
        delay_lines = ["- `{0:.1f} сек`".format(delay) for delay in delays_df["delay_sec"].tolist()]

    block = "\n".join(
        [
            start_marker,
            "Этот блок обновляется автоматически после завершения `main.py`.",
            "",
            "Результат относится к видео `{0}` и ROI `x={1}, y={2}, w={3}, h={4}`.".format(
                video_path.name, roi.x, roi.y, roi.w, roi.h
            ),
            "",
            "- обработано кадров: `{0}`".format(processed_frames),
            "- событий в журнале: `{0}`".format(len(events_df)),
            "- валидных пар `empty -> next approach`: `{0}`".format(len(delays_df)),
            "- средняя задержка: `{0}`".format(mean_delay_text),
            "- итоговое видео: `{0}x{1}`, `{2:.1f} FPS`".format(output_width, output_height, output_fps),
            "",
            "Наблюдаемые задержки:",
            "",
            *delay_lines,
            "",
            "Скриншот проблемного кадра (`artifacts/problem_frame.jpg`) обновляется автоматически по самому неоднозначному моменту рядом с ROI.",
            end_marker,
        ]
    )
    prefix, suffix = content.split(start_marker, 1)
    _, tail = suffix.split(end_marker, 1)
    readme_path.write_text(prefix + block + tail, encoding="utf-8")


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
    # Здесь переводим сырые YOLO-boxes в признаки именно "человека у этого столика".
    # Используем несколько проверок сразу: anchor point, центр bbox и перекрытие с ROI.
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
        # Один edge-touch на краю ROI ещё не делает человека "гостем за столом".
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


def collect_sample_frames(
    cap: cv2.VideoCapture,
    model: YOLO,
    roi: Roi,
    fps: float,
    frame_width: int,
    frame_height: int,
    frame_stride: int,
    context_padding: int,
    conf_threshold: float,
    overlap_threshold: float,
    center_margin_ratio: float,
    imgsz: int,
    device: str,
    tracker_config: str,
    min_occupancy_sec: float,
    occlusion_hold_sec: float,
    table_id: str,
    show_candidate_boxes: bool,
    max_frames: Optional[int],
    show: bool,
    preview_scale: float,
    progress_every: int,
    total_frames: int,
) -> Tuple[List[SampleFrame], int, Optional[Any]]:
    # Сканируем всё видео один раз и сохраняем устойчивые sample-состояния.
    # Потом отдельно строим события и отдельно рендерим итоговое видео.
    context_roi = roi.expand(context_padding, frame_width, frame_height)
    center_roi = roi.padded_for_center_check(center_margin_ratio, frame_width, frame_height)
    core_roi = roi.shrink(CORE_SHRINK_RATIO)
    nearby_roi = roi.expand(160, frame_width, frame_height)
    monitored_table_label = table_label(table_id)

    samples: List[SampleFrame] = []
    best_problem_frame = None
    best_problem_score = -1.0
    track_states: Dict[int, TrackState] = {}

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    processed_frames = 0
    stale_frames = max(1, frame_stride * TRACK_STALE_MULTIPLIER)
    drop_frames = max(1, frame_stride * TRACK_DROP_MULTIPLIER)
    min_occupancy_hits = max(1, int(math.ceil(min_occupancy_sec * fps / max(1, frame_stride))))
    occlusion_hold_frames = max(1, int(math.ceil(occlusion_hold_sec * fps)))
    last_occupied_evidence_frame = -10**9

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if max_frames is not None and processed_frames >= max_frames:
            break

        if processed_frames % max(1, frame_stride) == 0:
            # Детектор запускаем только на расширенном crop вокруг стола:
            # это быстрее на CPU и уменьшает шум от дальних людей в зале.
            crop = frame[context_roi.y : context_roi.y2, context_roi.x : context_roi.x2]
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
                roi=roi,
                context_roi=context_roi,
                center_roi=center_roi,
                core_roi=core_roi,
                overlap_threshold=overlap_threshold,
            )
            weak_count = max(0, relevant_count - strong_count)
            seen_track_ids = set()

            for detection in detections:
                if detection.track_id is None:
                    continue
                seen_track_ids.add(detection.track_id)
                state = track_states.get(detection.track_id)
                if state is None:
                    state = TrackState(track_id=detection.track_id)
                    track_states[detection.track_id] = state
                state.observe(detection, processed_frames)

            for track_id in list(track_states.keys()):
                if track_id not in seen_track_ids:
                    track_states[track_id].mark_missing()
                if track_states[track_id].should_drop(processed_frames, drop_frames):
                    del track_states[track_id]

            active_track_states = [
                state
                for state in track_states.values()
                if state.is_recent(processed_frames, stale_frames) and state.score > 0
            ]
            occupying_track_states = [
                state for state in active_track_states if state.is_occupying(roi, core_roi, min_occupancy_hits)
            ]
            soft_occupancy_states = [
                state
                for state in active_track_states
                if state.has_core_contact
                and state.last_anchor_point is not None
                and point_inside_roi(state.last_anchor_point, roi)
            ]
            occupying_track_ids = sorted(state.track_id for state in occupying_track_states)
            hold_due_to_occlusion = False
            hold_due_to_soft_track = False
            if occupying_track_states:
                last_occupied_evidence_frame = processed_frames
                raw_state = STATE_OCCUPIED
            elif soft_occupancy_states:
                # Если "сильный" сигнал временно пропал, но у стола всё ещё живёт знакомый трек,
                # не считаем это мгновенным освобождением стола.
                hold_due_to_soft_track = True
                last_occupied_evidence_frame = processed_frames
                raw_state = STATE_OCCUPIED
            elif processed_frames - last_occupied_evidence_frame <= occlusion_hold_frames:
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

            samples.append(
                SampleFrame(
                    frame_index=processed_frames,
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
            )

            nearby_people = sum(1 for detection in detections if intersection_area(detection.box, nearby_roi.as_xyxy()) > 0)
            problem_score = nearby_people * 10 + sum(detection.relevant for detection in detections)
            if problem_score > best_problem_score:
                # Для README сохраняем не случайный кадр, а самый "спорный" по локальной плотности людей.
                best_problem_score = float(problem_score)
                best_problem_frame = frame.copy()

            if show:
                preview_frame = frame.copy()
                color = state_color(raw_state)
                cv2.rectangle(preview_frame, (roi.x, roi.y), (roi.x2, roi.y2), color, 4)
                draw_detections(
                    preview_frame,
                    detections,
                    occupying_track_ids=occupying_track_ids,
                    show_candidate_boxes=show_candidate_boxes,
                )
                draw_roi_label(preview_frame, monitored_table_label, roi, color)
                put_text_block(
                    preview_frame,
                    [
                        "Режим: анализ",
                        "{0}: {1}".format(monitored_table_label, state_label_ru(raw_state)),
                        "Сигнал: {0}".format(signal_label_ru(signal_label)),
                        "Треки: {0} / {1}".format(len(active_track_states), len(occupying_track_states)),
                        "Время: {0}".format(format_timestamp(processed_frames / fps if processed_frames else 0.0)),
                    ],
                    origin=(18, 58),
                )
                if preview_scale != 1.0:
                    preview_frame = cv2.resize(
                        preview_frame,
                        (
                            max(1, int(round(preview_frame.shape[1] * preview_scale))),
                            max(1, int(round(preview_frame.shape[0] * preview_scale))),
                        ),
                        interpolation=cv2.INTER_AREA,
                    )
                cv2.imshow("Processing Preview", preview_frame)
                cv2.waitKey(1)

        if processed_frames and processed_frames % max(1, progress_every) == 0:
            progress = min(100.0, processed_frames * 100.0 / max(1, total_frames))
            print("[анализ] {0}/{1} кадров ({2:.1f}%)".format(processed_frames, total_frames, progress))

        processed_frames += 1

    samples.sort(key=lambda sample: sample.frame_index)
    return samples, processed_frames, best_problem_frame


def build_event_timeline(
    samples: List[SampleFrame],
    confirmation_steps: int,
    fps: float,
) -> List[Dict[str, Any]]:
    # На этом этапе noisy sample-сигналы превращаются в редкие бизнес-события:
    # стол пуст, стол занят, подход после пустоты.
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
                        }
                    )
                    last_event_label = EVENT_APPROACH_AFTER_EMPTY

            event_highlight_until = sample.frame_index + int(fps * 2)

        sample.last_event_label = last_event_label
        sample.event_highlight_until = event_highlight_until

    return events


def annotate_video(
    cap: cv2.VideoCapture,
    writer: cv2.VideoWriter,
    samples: List[SampleFrame],
    roi: Roi,
    fps: float,
    output_scale: float,
    output_height: int,
    table_id: str,
    show_candidate_boxes: bool,
    output_frame_step: int,
    max_frames: Optional[int],
    show: bool,
    preview_scale: float,
    progress_every: int,
    total_frames: int,
) -> None:
    if not samples:
        return

    # Второй проход по видео нужен только для чистого итогового рендера.
    # Это делает код проще: сначала логика и CSV, потом только визуализация.
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    sample_pointer = 0
    current_sample = samples[0]
    frame_index = 0
    monitored_table_label = table_label(table_id)

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if max_frames is not None and frame_index >= max_frames:
            break

        while sample_pointer + 1 < len(samples) and frame_index >= samples[sample_pointer + 1].frame_index:
            sample_pointer += 1
            current_sample = samples[sample_pointer]

        if frame_index % max(1, output_frame_step) != 0:
            frame_index += 1
            continue

        if output_scale != 1.0:
            display_frame = cv2.resize(
                frame,
                (
                    max(1, int(round(frame.shape[1] * output_scale))),
                    max(1, int(round(frame.shape[0] * output_scale))),
                ),
                interpolation=cv2.INTER_AREA,
            )
        else:
            display_frame = frame

        color = state_color(current_sample.display_state)
        cv2.rectangle(
            display_frame,
            (int(round(roi.x * output_scale)), int(round(roi.y * output_scale))),
            (int(round(roi.x2 * output_scale)), int(round(roi.y2 * output_scale))),
            color,
            4,
        )
        draw_detections(
            display_frame,
            current_sample.detections,
            scale=output_scale,
            occupying_track_ids=current_sample.occupying_track_ids,
            show_candidate_boxes=show_candidate_boxes,
        )
        draw_roi_label(display_frame, monitored_table_label, roi, color, scale=output_scale)

        lines = [
            "{0}: {1}".format(monitored_table_label, state_label_ru(current_sample.display_state)),
            "Сигнал: {0}".format(signal_label_ru(current_sample.signal_label)),
            "Треки: {0} / {1}".format(current_sample.active_tracks, current_sample.occupying_tracks),
            "Время: {0}".format(format_timestamp(frame_index / fps)),
            "Последнее событие: {0}".format(event_label_ru(current_sample.last_event_label)),
        ]
        put_text_block(display_frame, lines, origin=(18, 58))

        if frame_index <= current_sample.event_highlight_until:
            draw_text_items(
                display_frame,
                [
                    {
                        "text": "Событие: {0}".format(event_label_ru(current_sample.last_event_label)),
                        "origin": (18, max(12, output_height - 58)),
                        "font_size": 24,
                        "fill": (255, 255, 255),
                        "background": bgr_to_rgb(color),
                        "padding_x": 10,
                        "padding_y": 6,
                    }
                ],
            )

        writer.write(display_frame)

        if show:
            preview_frame = display_frame
            if preview_scale != 1.0:
                preview_frame = cv2.resize(
                    display_frame,
                    (
                        max(1, int(round(display_frame.shape[1] * preview_scale))),
                        max(1, int(round(display_frame.shape[0] * preview_scale))),
                    ),
                    interpolation=cv2.INTER_AREA,
                )
            cv2.imshow("Processing Preview", preview_frame)
            cv2.waitKey(1)

        if frame_index and frame_index % max(1, progress_every) == 0:
            progress = min(100.0, frame_index * 100.0 / max(1, total_frames))
            print("[рендер] {0}/{1} кадров ({2:.1f}%)".format(frame_index, total_frames, progress))

        frame_index += 1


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
            # Базовая метрика из ТЗ: сколько прошло между освобождением стола и следующим подходом.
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
    # Компактный полупрозрачный блок, чтобы служебный оверлей не съедал половину кадра.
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


def save_summary(
    summary_path: Path,
    video_path: Path,
    roi: Roi,
    fps: float,
    processed_frames: int,
    events_df: pd.DataFrame,
    delays_df: pd.DataFrame,
) -> None:
    ensure_parent(summary_path)
    if delays_df.empty:
        mean_delay = None
    else:
        mean_delay = float(delays_df["delay_sec"].mean())

    summary_lines = [
        f"video={video_path}",
        f"roi={roi.x},{roi.y},{roi.w},{roi.h}",
        f"fps={fps}",
        f"processed_frames={processed_frames}",
        f"events_count={len(events_df)}",
        f"delay_pairs={len(delays_df)}",
        f"mean_delay_sec={mean_delay if mean_delay is not None else 'N/A'}",
    ]
    summary_path.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")


def main() -> None:
    # main связывает все этапы в один reproducible CLI pipeline:
    # входное видео -> ROI -> sample-сигналы -> события/аналитика -> рендер артефактов.
    start_time = time.time()
    args = parse_args()

    video_path = Path(args.video)
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    output_path = Path(args.output)
    events_csv_path = Path(args.events_csv)
    delays_csv_path = Path(args.delays_csv)
    summary_path = Path(args.summary)
    problem_frame_path = Path(args.problem_frame)
    selected_roi_path = Path("artifacts/selected_table_roi.jpg")
    readme_path = Path("README.md")

    for path in [output_path, events_csv_path, delays_csv_path, summary_path, problem_frame_path, selected_roi_path]:
        ensure_parent(path)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

    ok, first_frame = cap.read()
    if not ok:
        raise RuntimeError(f"Could not read the first frame of {video_path}")

    roi = resolve_roi(first_frame, frame_width, frame_height, video_path, args.roi, args.select_roi)
    save_selected_roi_preview(selected_roi_path, first_frame, roi, args.table_id)
    update_readme_selection(readme_path, video_path, roi, args.table_id)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    output_scale = args.output_scale
    output_width = max(1, int(round(frame_width * output_scale)))
    output_height = max(1, int(round(frame_height * output_scale)))
    output_fps = max(1.0, fps / max(1, args.output_frame_step))

    model = YOLO(args.model)
    # Детектор работает только рядом с выбранным столом, чтобы прототип оставался практичным на CPU.
    samples, processed_frames, best_problem_frame = collect_sample_frames(
        cap=cap,
        model=model,
        roi=roi,
        fps=fps,
        frame_width=frame_width,
        frame_height=frame_height,
        frame_stride=args.frame_stride,
        context_padding=args.context_padding,
        conf_threshold=args.conf_threshold,
        overlap_threshold=args.overlap_threshold,
        center_margin_ratio=args.center_margin_ratio,
        imgsz=args.imgsz,
        device=args.device,
        tracker_config=args.tracker,
        min_occupancy_sec=args.min_occupancy_sec,
        occlusion_hold_sec=args.occlusion_hold_sec,
        table_id=args.table_id,
        show_candidate_boxes=args.show_candidate_boxes,
        max_frames=args.max_frames,
        show=args.show,
        preview_scale=args.preview_scale,
        progress_every=args.progress_every,
        total_frames=total_frames,
    )
    # Из промежуточных sample-сигналов строим финальные события и метрику задержки.
    events = build_event_timeline(samples, args.confirmation_steps, fps)
    events_df = build_events_dataframe(events)
    delays_df = compute_delay_dataframe(events_df)
    if best_problem_frame is not None and not cv2.imwrite(str(problem_frame_path), best_problem_frame):
        raise RuntimeError(f"Failed to save problem frame: {problem_frame_path}")
    events_df.to_csv(events_csv_path, index=False)
    delays_df.to_csv(delays_csv_path, index=False)
    save_summary(summary_path, video_path, roi, fps, processed_frames, events_df, delays_df)
    update_readme_results(
        readme_path=readme_path,
        video_path=video_path,
        roi=roi,
        processed_frames=processed_frames,
        events_df=events_df,
        delays_df=delays_df,
        output_width=output_width,
        output_height=output_height,
        output_fps=output_fps,
    )

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, output_fps, (output_width, output_height))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to create output video writer for {output_path}")
    # Итоговый видеоролик рендерим после аналитики, чтобы визуализация уже опиралась на готовые состояния.
    annotate_video(
        cap=cap,
        writer=writer,
        samples=samples,
        roi=roi,
        fps=fps,
        output_scale=output_scale,
        output_height=output_height,
        table_id=args.table_id,
        show_candidate_boxes=args.show_candidate_boxes,
        output_frame_step=args.output_frame_step,
        max_frames=args.max_frames,
        show=args.show,
        preview_scale=args.preview_scale,
        progress_every=args.progress_every,
        total_frames=total_frames,
    )

    cap.release()
    writer.release()
    if args.show:
        cv2.destroyAllWindows()
    processing_duration_sec = time.time() - start_time
    print("Общее время обработки: {0:.1f} сек".format(processing_duration_sec))

    if delays_df.empty:
        print("Завершенных пар \"освобождение -> следующий подход\" не найдено.")
        print(f"Видео сохранено: {output_path}")
        print(f"Журнал событий сохранен: {events_csv_path}")
        print(f"Проблемный кадр сохранен: {problem_frame_path}")
        return

    mean_delay = float(delays_df["delay_sec"].mean())
    print("Средняя задержка между освобождением столика и следующим подходом: {0:.2f} сек".format(mean_delay))
    print("Найдено пар \"освобождение -> следующий подход\": {0}".format(len(delays_df)))
    print(f"Видео сохранено: {output_path}")
    print(f"Журнал событий сохранен: {events_csv_path}")
    print(f"Таблица задержек сохранена: {delays_csv_path}")
    print(f"Проблемный кадр сохранен: {problem_frame_path}")


if __name__ == "__main__":
    main()
