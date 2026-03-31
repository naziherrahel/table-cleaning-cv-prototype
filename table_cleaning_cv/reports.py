from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import pandas as pd

from .core import Roi
from .utils import ensure_parent, table_label


def update_readme_selection(readme_path: Path, video_path: Path, roi: Roi, table_id: str) -> None:
    if not readme_path.exists():
        return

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


def save_summary(
    summary_path: Path,
    source_ref: str,
    roi: Roi,
    fps: float,
    processed_frames: int,
    events_df: pd.DataFrame,
    delays_df: pd.DataFrame,
    metadata: Optional[Dict[str, str]] = None,
) -> None:
    ensure_parent(summary_path)
    if delays_df.empty:
        mean_delay = None
    else:
        mean_delay = float(delays_df["delay_sec"].mean())

    summary_lines = [
        f"source={source_ref}",
        f"roi={roi.x},{roi.y},{roi.w},{roi.h}",
        f"fps={fps}",
        f"processed_frames={processed_frames}",
        f"events_count={len(events_df)}",
        f"delay_pairs={len(delays_df)}",
        f"mean_delay_sec={mean_delay if mean_delay is not None else 'N/A'}",
    ]
    if metadata:
        for key, value in metadata.items():
            if value:
                summary_lines.append(f"{key}={value}")
    summary_path.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
