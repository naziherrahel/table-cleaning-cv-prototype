from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import cv2
from ultralytics import YOLO

from .core import Roi, SampleFrame
from .monitor import TableFrameAnalyzer
from .utils import event_label_ru, format_timestamp, signal_label_ru, state_label_ru, table_label
from .visuals import bgr_to_rgb, draw_detections, draw_roi_label, draw_text_items, put_text_block, state_color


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
    start_frame: int = 0,
    seekable: bool = True,
    prefetched_frame: Optional[Any] = None,
) -> Tuple[List[SampleFrame], int, Optional[Any]]:
    monitored_table_label = table_label(table_id)
    analyzer = TableFrameAnalyzer(
        roi=roi,
        fps=fps,
        frame_width=frame_width,
        frame_height=frame_height,
        frame_stride=frame_stride,
        context_padding=context_padding,
        overlap_threshold=overlap_threshold,
        center_margin_ratio=center_margin_ratio,
        min_occupancy_sec=min_occupancy_sec,
        occlusion_hold_sec=occlusion_hold_sec,
    )

    samples: List[SampleFrame] = []

    if seekable:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    current_frame_index = start_frame
    processed_frames = 0
    pending_frame = prefetched_frame

    while True:
        if max_frames is not None and processed_frames >= max_frames:
            break
        if pending_frame is not None:
            frame = pending_frame
            pending_frame = None
            ok = True
        else:
            ok, frame = cap.read()
        if not ok:
            break

        sample = analyzer.process_frame(
            frame=frame,
            frame_index=current_frame_index,
            model=model,
            conf_threshold=conf_threshold,
            imgsz=imgsz,
            device=device,
            tracker_config=tracker_config,
        )

        if sample is not None:
            samples.append(sample)

            if show:
                preview_frame = frame.copy()
                color = state_color(sample.raw_state)
                cv2.rectangle(preview_frame, (roi.x, roi.y), (roi.x2, roi.y2), color, 4)
                draw_detections(
                    preview_frame,
                    sample.detections,
                    occupying_track_ids=sample.occupying_track_ids,
                    show_candidate_boxes=show_candidate_boxes,
                )
                draw_roi_label(preview_frame, monitored_table_label, roi, color)
                put_text_block(
                    preview_frame,
                    [
                        "Режим: анализ",
                        "{0}: {1}".format(monitored_table_label, state_label_ru(sample.raw_state)),
                        "Сигнал: {0}".format(signal_label_ru(sample.signal_label)),
                        "Треки: {0} / {1}".format(sample.active_tracks, sample.occupying_tracks),
                        "Время: {0}".format(format_timestamp(current_frame_index / fps if current_frame_index else 0.0)),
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

        if current_frame_index and current_frame_index % max(1, progress_every) == 0:
            progress = min(100.0, current_frame_index * 100.0 / max(1, total_frames))
            print("[анализ] {0}/{1} кадров ({2:.1f}%)".format(current_frame_index, total_frames, progress))

        current_frame_index += 1
        processed_frames += 1

    samples.sort(key=lambda sample: sample.frame_index)
    return samples, processed_frames, analyzer.best_problem_frame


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
    start_frame: int = 0,
) -> None:
    if not samples:
        return

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    sample_pointer = 0
    current_sample = samples[0]
    frame_index = start_frame
    segment_frame_index = 0
    monitored_table_label = table_label(table_id)

    while True:
        if max_frames is not None and segment_frame_index >= max_frames:
            break
        ok, frame = cap.read()
        if not ok:
            break

        while sample_pointer + 1 < len(samples) and frame_index >= samples[sample_pointer + 1].frame_index:
            sample_pointer += 1
            current_sample = samples[sample_pointer]

        if segment_frame_index % max(1, output_frame_step) != 0:
            frame_index += 1
            segment_frame_index += 1
            continue

        if frame_index < samples[0].frame_index:
            frame_index += 1
            segment_frame_index += 1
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
        segment_frame_index += 1
