from __future__ import annotations

import time
from pathlib import Path

import cv2
from ultralytics import YOLO

from .analytics import build_event_timeline, build_events_dataframe, compute_delay_dataframe
from .cli import parse_args
from .config import resolve_runtime_config
from .contracts import build_normalized_events, build_run_context, write_normalized_events_jsonl
from .event_artifacts import attach_event_snapshot_refs, export_event_snapshots_from_video
from .integrations.pyrus import sync_events_if_enabled
from .pipeline import annotate_video, collect_sample_frames
from .reports import save_summary, update_readme_results, update_readme_selection
from .roi import resolve_roi
from .source import resolve_capture_source
from .storage import initialize_event_store, record_pyrus_sync_results, upsert_normalized_events, upsert_run_artifacts
from .utils import ensure_parent
from .visuals import save_selected_roi_preview


def main() -> None:
    start_time = time.time()
    args = parse_args()
    runtime = resolve_runtime_config(args)
    capture_source = resolve_capture_source(args, runtime)
    source_path = Path(args.video) if getattr(args, "video", None) else Path(capture_source.display_name)
    skip_readme_updates = args.skip_readme_update or capture_source.is_stream

    output_path = Path(args.output)
    events_csv_path = Path(args.events_csv)
    normalized_events_path = Path(args.normalized_events)
    event_snapshots_dir = Path(args.event_snapshots_dir)
    event_db_path = Path(args.event_db)
    delays_csv_path = Path(args.delays_csv)
    summary_path = Path(args.summary)
    problem_frame_path = Path(args.problem_frame)
    selected_roi_path = Path(args.selected_roi_output)
    readme_path = Path("README.md")

    for path in [
        output_path,
        events_csv_path,
        normalized_events_path,
        event_db_path,
        delays_csv_path,
        summary_path,
        problem_frame_path,
        selected_roi_path,
        event_snapshots_dir / ".keep",
    ]:
        ensure_parent(path)
    event_snapshots_dir.mkdir(parents=True, exist_ok=True)
    initialize_event_store(event_db_path)

    cap = cv2.VideoCapture(capture_source.open_target)
    if not cap.isOpened():
        raise RuntimeError("Failed to open {0}: {1}".format(capture_source.kind, capture_source.reference))

    writer = None
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or capture_source.fps_hint or 20.0
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        if args.start_frame is not None and args.start_sec is not None:
            raise ValueError("Use only one of --start-frame or --start-sec.")
        if capture_source.is_seekable and args.start_sec is not None:
            start_frame = max(0, int(round(args.start_sec * fps)))
        elif capture_source.is_seekable:
            start_frame = max(0, int(args.start_frame or 0))
        else:
            if args.start_frame is not None or args.start_sec is not None:
                raise ValueError("Start offsets are supported only for seekable file sources.")
            start_frame = 0
            if not args.scan_only:
                print("Источник камеры неперематываемый: автоматически включен режим scan-only.")
                args.scan_only = True
        if capture_source.is_seekable and total_frames and start_frame >= total_frames:
            raise ValueError("Start frame {0} is beyond the video length ({1} frames).".format(start_frame, total_frames))

        ok, first_frame = cap.read()
        if not ok:
            raise RuntimeError("Could not read the first frame of {0}".format(capture_source.reference))

        roi = resolve_roi(
            first_frame,
            frame_width,
            frame_height,
            source_path,
            args.roi,
            bool(args.select_roi),
            default_roi=runtime.default_roi,
        )
        if runtime.deployment_id:
            deployment_summary = [
                f"deployment={runtime.deployment_id}",
                f"restaurant={runtime.restaurant_name or runtime.restaurant_id or 'unknown'}",
                f"camera={runtime.camera_id or 'unknown'}",
                f"timezone={runtime.timezone or 'unknown'}",
                f"source={capture_source.display_name}",
            ]
            print("Активный deployment: {0}".format(", ".join(deployment_summary)))
        save_selected_roi_preview(selected_roi_path, first_frame, roi, runtime.table_id)
        if not skip_readme_updates:
            update_readme_selection(readme_path, source_path, roi, runtime.table_id)
        prefetched_frame = None
        if capture_source.is_seekable:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        else:
            prefetched_frame = first_frame

        output_scale = runtime.output_scale
        output_width = max(1, int(round(frame_width * output_scale)))
        output_height = max(1, int(round(frame_height * output_scale)))
        output_fps = max(1.0, fps / max(1, runtime.output_frame_step))

        model = YOLO(runtime.model)
        samples, processed_frames, best_problem_frame = collect_sample_frames(
            cap=cap,
            model=model,
            roi=roi,
            fps=fps,
            frame_width=frame_width,
            frame_height=frame_height,
            frame_stride=runtime.frame_stride,
            context_padding=runtime.context_padding,
            conf_threshold=runtime.conf_threshold,
            overlap_threshold=runtime.overlap_threshold,
            center_margin_ratio=runtime.center_margin_ratio,
            imgsz=runtime.imgsz,
            device=runtime.device,
            tracker_config=runtime.tracker,
            min_occupancy_sec=runtime.min_occupancy_sec,
            occlusion_hold_sec=runtime.occlusion_hold_sec,
            table_id=runtime.table_id,
            show_candidate_boxes=runtime.show_candidate_boxes,
            max_frames=runtime.max_frames,
            show=runtime.show,
            preview_scale=runtime.preview_scale,
            progress_every=runtime.progress_every,
            total_frames=total_frames,
            start_frame=start_frame,
            seekable=capture_source.is_seekable,
            prefetched_frame=prefetched_frame,
        )
        events = build_event_timeline(samples, runtime.confirmation_steps, fps)
        events_df = build_events_dataframe(events)
        delays_df = compute_delay_dataframe(events_df)
        run_context = build_run_context(
            capture_source.reference,
            capture_source.display_name,
            capture_source.kind,
            roi,
            runtime,
            fps,
            processed_frames,
        )
        normalized_events = build_normalized_events(events, run_context)
        artifact_paths_by_event_id = {}
        if capture_source.is_seekable and normalized_events:
            sample_lookup = {sample.frame_index: sample for sample in samples}
            snapshot_paths = export_event_snapshots_from_video(
                video_source=capture_source.open_target,
                normalized_events=normalized_events,
                roi=roi,
                table_id=runtime.table_id,
                output_dir=event_snapshots_dir,
                sample_lookup=sample_lookup,
                show_candidate_boxes=runtime.show_candidate_boxes,
            )
            artifact_paths_by_event_id = attach_event_snapshot_refs(normalized_events, snapshot_paths)
        if best_problem_frame is not None and not cv2.imwrite(str(problem_frame_path), best_problem_frame):
            raise RuntimeError(f"Failed to save problem frame: {problem_frame_path}")
        events_df.to_csv(events_csv_path, index=False)
        write_normalized_events_jsonl(normalized_events_path, normalized_events)
        upsert_normalized_events(event_db_path, normalized_events)
        delays_df.to_csv(delays_csv_path, index=False)
        save_summary(
            summary_path,
            capture_source.reference,
            roi,
            fps,
            processed_frames,
            events_df,
            delays_df,
            metadata={
                "deployment_id": runtime.deployment_id or "",
                "restaurant_id": runtime.restaurant_id or "",
                "restaurant_name": runtime.restaurant_name or "",
                "city": runtime.city or "",
                "timezone": runtime.timezone or "",
                "camera_id": runtime.camera_id or "",
                "pyrus_enabled": str(runtime.pyrus.enabled),
                "source_kind": capture_source.kind,
                "source_name": capture_source.display_name,
                "start_frame": str(start_frame),
                "start_sec": "{0:.3f}".format(start_frame / fps if fps else 0.0),
            },
        )
        if not skip_readme_updates:
            update_readme_results(
                readme_path=readme_path,
                video_path=source_path,
                roi=roi,
                processed_frames=processed_frames,
                events_df=events_df,
                delays_df=delays_df,
                output_width=output_width,
                output_height=output_height,
                output_fps=output_fps,
            )
        if not args.scan_only:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(output_path), fourcc, output_fps, (output_width, output_height))
            if not writer.isOpened():
                raise RuntimeError(f"Failed to create output video writer for {output_path}")
            annotate_video(
                cap=cap,
                writer=writer,
                samples=samples,
                roi=roi,
                fps=fps,
                output_scale=output_scale,
                output_height=output_height,
                table_id=runtime.table_id,
                show_candidate_boxes=runtime.show_candidate_boxes,
                output_frame_step=runtime.output_frame_step,
                max_frames=runtime.max_frames,
                show=runtime.show,
                preview_scale=runtime.preview_scale,
                progress_every=runtime.progress_every,
                total_frames=total_frames,
                start_frame=start_frame,
            )
            writer.release()
            writer = None
        upsert_run_artifacts(
            event_db_path,
            run_context.source_run_id,
            artifact_paths={
                "output_video": output_path,
                "events_csv": events_csv_path,
                "normalized_events": normalized_events_path,
                "delays_csv": delays_csv_path,
                "summary": summary_path,
                "problem_frame": problem_frame_path,
                "selected_roi": selected_roi_path,
                "event_snapshots_dir": event_snapshots_dir,
            },
        )

        sync_results = sync_events_if_enabled(
            runtime.pyrus,
            normalized_events,
            artifact_paths={
                "output_video": output_path,
                "events_csv": events_csv_path,
                "normalized_events": normalized_events_path,
                "delays_csv": delays_csv_path,
                "summary": summary_path,
                "problem_frame": problem_frame_path,
                "selected_roi": selected_roi_path,
            },
            artifact_paths_by_event_id=artifact_paths_by_event_id,
        )
        if sync_results:
            record_pyrus_sync_results(event_db_path, sync_results)

        processing_duration_sec = time.time() - start_time
        print("Общее время обработки: {0:.1f} сек".format(processing_duration_sec))
        print("Обработанный сегмент: start_frame={0}, processed_frames={1}".format(start_frame, processed_frames))

        if delays_df.empty:
            print('Завершенных пар "освобождение -> следующий подход" не найдено.')
            if args.scan_only:
                print("Режим scan-only: рендер итогового видео пропущен.")
            else:
                print(f"Видео сохранено: {output_path}")
            print(f"Журнал событий сохранен: {events_csv_path}")
            print(f"Нормализованные события сохранены: {normalized_events_path}")
            print(f"Event store обновлен: {event_db_path}")
            if runtime.pyrus.enabled:
                print("Pyrus sync: {0} task(s) created".format(sum(1 for item in sync_results if item.synced)))
            print(f"Проблемный кадр сохранен: {problem_frame_path}")
            return

        mean_delay = float(delays_df["delay_sec"].mean())
        print("Средняя задержка между освобождением столика и следующим подходом: {0:.2f} сек".format(mean_delay))
        print('Найдено пар "освобождение -> следующий подход": {0}'.format(len(delays_df)))
        if args.scan_only:
            print("Режим scan-only: рендер итогового видео пропущен.")
        else:
            print(f"Видео сохранено: {output_path}")
        print(f"Журнал событий сохранен: {events_csv_path}")
        print(f"Нормализованные события сохранены: {normalized_events_path}")
        print(f"Event store обновлен: {event_db_path}")
        if runtime.pyrus.enabled:
            print("Pyrus sync: {0} task(s) created".format(sum(1 for item in sync_results if item.synced)))
        print(f"Таблица задержек сохранена: {delays_csv_path}")
        print(f"Проблемный кадр сохранен: {problem_frame_path}")
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if runtime.show:
            cv2.destroyAllWindows()
