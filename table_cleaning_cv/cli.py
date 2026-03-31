from __future__ import annotations

import argparse


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prototype table cleaning event detector for one table ROI.")
    parser.add_argument("--video", help="Path to input MP4 video.")
    parser.add_argument("--source-uri", help="Camera stream URI, for example RTSP/HTTP, for production-style runs.")
    parser.add_argument("--source-uri-env", help="Environment variable name that stores the camera stream URI.")
    parser.add_argument("--config", help="Optional TOML runtime config with per-camera calibration and defaults.")
    parser.add_argument("--deployment-id", help="Optional deployment id from the TOML config.")
    parser.add_argument("--output", default="artifacts/output.mp4", help="Path to annotated output video.")
    parser.add_argument(
        "--selected-roi-output",
        default="artifacts/selected_table_roi.jpg",
        help="Path to the saved preview image with the selected table ROI.",
    )
    parser.add_argument("--events-csv", default="artifacts/events.csv", help="Path to event log CSV.")
    parser.add_argument(
        "--normalized-events",
        default="artifacts/events.normalized.jsonl",
        help="Path to normalized production event export in JSONL format.",
    )
    parser.add_argument(
        "--event-snapshots-dir",
        default="artifacts/event_snapshots",
        help="Directory for per-event screenshot evidence.",
    )
    parser.add_argument(
        "--event-db",
        default="artifacts/event_store.sqlite",
        help="Path to the SQLite event store used for durable normalized event persistence.",
    )
    parser.add_argument("--delays-csv", default="artifacts/delays.csv", help="Path to paired delay CSV.")
    parser.add_argument("--summary", default="artifacts/summary.txt", help="Path to text summary.")
    parser.add_argument(
        "--problem-frame",
        default="artifacts/problem_frame.jpg",
        help="Path to a saved frame with nearby-people ambiguity around the monitored table.",
    )
    parser.add_argument("--start-frame", type=int, help="Optional absolute source frame to start processing from.")
    parser.add_argument("--start-sec", type=float, help="Optional source timestamp in seconds to start processing from.")
    parser.add_argument("--roi", help="Manual ROI as x,y,w,h in original frame coordinates.")
    parser.add_argument(
        "--select-roi",
        action="store_true",
        default=None,
        help="Open an interactive ROI selector on the first frame if the environment supports OpenCV windows.",
    )
    parser.add_argument("--model", help="Ultralytics model weights.")
    parser.add_argument("--conf-threshold", type=float, help="Minimum confidence for person detections.")
    parser.add_argument(
        "--overlap-threshold",
        type=float,
        help="Minimum intersection/person-area ratio to count a person as inside the table zone.",
    )
    parser.add_argument(
        "--center-margin-ratio",
        type=float,
        help="Extra ROI margin used when testing whether the person box center belongs to the table zone.",
    )
    parser.add_argument(
        "--context-padding",
        type=int,
        help="Extra pixels added around the ROI for cropped inference.",
    )
    parser.add_argument(
        "--frame-stride",
        type=int,
        help="Run YOLO every Nth frame and reuse the last state on the skipped frames.",
    )
    parser.add_argument(
        "--confirmation-steps",
        type=int,
        help="How many processed inference steps are required before a state change is accepted.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        help="Optional cap on processed frames for quick debugging runs.",
    )
    parser.add_argument("--imgsz", type=int, help="YOLO inference size.")
    parser.add_argument("--device", help="Ultralytics device string, for example cpu or 0.")
    parser.add_argument("--tracker", help="Ultralytics tracker config.")
    parser.add_argument(
        "--min-occupancy-sec",
        type=float,
        help="Minimum continuous tracked presence inside the inner table zone before the table becomes occupied.",
    )
    parser.add_argument("--table-id", help="Label or number of the monitored table for overlays.")
    parser.add_argument(
        "--occlusion-hold-sec",
        type=float,
        help="How long to keep the table occupied after the last confirmed seated track disappears briefly.",
    )
    parser.add_argument(
        "--show-candidate-boxes",
        action="store_true",
        default=None,
        help="Draw candidate boxes near the table for debugging. By default only confirmed table occupants are drawn.",
    )
    parser.add_argument(
        "--output-scale",
        type=float,
        help="Output video scale relative to the source frame size. Use 1.0 to keep original resolution.",
    )
    parser.add_argument(
        "--output-frame-step",
        type=int,
        help="Write every Nth input frame to the output video. 2 means a 20 FPS source becomes 10 FPS output.",
    )
    parser.add_argument("--show", action="store_true", default=None, help="Show a live preview window while processing.")
    parser.add_argument("--preview-scale", type=float, help="Scale factor for the live preview window.")
    parser.add_argument(
        "--scan-only",
        action="store_true",
        help="Run analysis and save structured outputs without rendering the annotated output video.",
    )
    parser.add_argument(
        "--skip-readme-update",
        action="store_true",
        help="Do not update the README auto-generated result blocks during this run.",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        help="Print progress every N source frames during scan/render stages.",
    )
    return parser.parse_args()
