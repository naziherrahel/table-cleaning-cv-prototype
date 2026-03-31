from __future__ import annotations

from typing import Dict, Tuple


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

# Heuristics tuned for the "one selected table on restaurant footage" task.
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
