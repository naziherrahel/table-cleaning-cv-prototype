from __future__ import annotations

from dataclasses import dataclass, field
from fnmatch import fnmatch
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - exercised only on Python < 3.11
    import tomli as tomllib

from .core import Roi


@dataclass(frozen=True)
class ProcessingDefaults:
    model: str = "yolov8n.pt"
    conf_threshold: float = 0.40
    overlap_threshold: float = 0.03
    center_margin_ratio: float = 0.08
    context_padding: int = 220
    frame_stride: int = 10
    confirmation_steps: int = 3
    max_frames: Optional[int] = None
    imgsz: int = 640
    device: str = "cpu"
    tracker: str = "bytetrack.yaml"
    min_occupancy_sec: float = 2.0
    table_id: str = "1"
    occlusion_hold_sec: float = 2.0
    show_candidate_boxes: bool = False
    output_scale: float = 0.5
    output_frame_step: int = 2
    show: bool = False
    preview_scale: float = 0.6
    progress_every: int = 500


@dataclass(frozen=True)
class PyrusConfig:
    enabled: bool = False
    base_url: Optional[str] = None
    form_id: Optional[int] = None
    bot_login_env: Optional[str] = None
    bot_key_env: Optional[str] = None
    max_retries: int = 3
    event_types: Tuple[str, ...] = ()
    field_map: Dict[str, str] = field(default_factory=dict)
    attachment_artifacts: Tuple[str, ...] = ()
    comment_template: Optional[str] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "field_map", dict(self.field_map))


@dataclass(frozen=True)
class DeploymentConfig:
    id: str
    restaurant_id: Optional[str] = None
    restaurant_name: Optional[str] = None
    city: Optional[str] = None
    timezone: Optional[str] = None
    camera_id: Optional[str] = None
    table_id: Optional[str] = None
    roi: Optional[Roi] = None
    source_kind: str = "file"
    source_label: Optional[str] = None
    stream_uri: Optional[str] = None
    stream_uri_env: Optional[str] = None
    fps_hint: Optional[float] = None
    video_patterns: Tuple[str, ...] = ()
    conf_threshold: Optional[float] = None
    context_padding: Optional[int] = None
    frame_stride: Optional[int] = None
    min_occupancy_sec: Optional[float] = None
    occlusion_hold_sec: Optional[float] = None


@dataclass(frozen=True)
class AppConfig:
    path: Path
    defaults: ProcessingDefaults
    pyrus: PyrusConfig
    deployments: Tuple[DeploymentConfig, ...]


@dataclass(frozen=True)
class ResolvedRuntimeConfig:
    config_path: Optional[Path]
    deployment_id: Optional[str]
    restaurant_id: Optional[str]
    restaurant_name: Optional[str]
    city: Optional[str]
    timezone: Optional[str]
    camera_id: Optional[str]
    default_roi: Optional[Roi]
    source_kind: str
    source_label: Optional[str]
    stream_uri: Optional[str]
    stream_uri_env: Optional[str]
    fps_hint: Optional[float]
    pyrus: PyrusConfig
    model: str
    conf_threshold: float
    overlap_threshold: float
    center_margin_ratio: float
    context_padding: int
    frame_stride: int
    confirmation_steps: int
    max_frames: Optional[int]
    imgsz: int
    device: str
    tracker: str
    min_occupancy_sec: float
    table_id: str
    occlusion_hold_sec: float
    show_candidate_boxes: bool
    output_scale: float
    output_frame_step: int
    show: bool
    preview_scale: float
    progress_every: int


def _coalesce(*values):
    for value in values:
        if value is not None:
            return value
    return None


def _parse_roi(raw_value: Any) -> Optional[Roi]:
    if raw_value is None:
        return None
    if not isinstance(raw_value, Sequence) or len(raw_value) != 4:
        raise ValueError("Deployment ROI must be an array with four integers: [x, y, w, h].")
    x, y, w, h = [int(value) for value in raw_value]
    if w <= 0 or h <= 0:
        raise ValueError("Deployment ROI width and height must be positive.")
    return Roi(x, y, w, h)


def _parse_source_kind(raw_value: Any) -> str:
    if raw_value is None:
        return "file"
    value = str(raw_value).strip().lower()
    if value not in {"file", "stream"}:
        raise ValueError("Deployment source_kind must be either 'file' or 'stream'.")
    return value


def _build_processing_defaults(data: Dict[str, Any]) -> ProcessingDefaults:
    defaults = ProcessingDefaults()
    return ProcessingDefaults(
        model=str(data.get("model", defaults.model)),
        conf_threshold=float(data.get("conf_threshold", defaults.conf_threshold)),
        overlap_threshold=float(data.get("overlap_threshold", defaults.overlap_threshold)),
        center_margin_ratio=float(data.get("center_margin_ratio", defaults.center_margin_ratio)),
        context_padding=int(data.get("context_padding", defaults.context_padding)),
        frame_stride=int(data.get("frame_stride", defaults.frame_stride)),
        confirmation_steps=int(data.get("confirmation_steps", defaults.confirmation_steps)),
        max_frames=int(data["max_frames"]) if data.get("max_frames") is not None else defaults.max_frames,
        imgsz=int(data.get("imgsz", defaults.imgsz)),
        device=str(data.get("device", defaults.device)),
        tracker=str(data.get("tracker", defaults.tracker)),
        min_occupancy_sec=float(data.get("min_occupancy_sec", defaults.min_occupancy_sec)),
        table_id=str(data.get("table_id", defaults.table_id)),
        occlusion_hold_sec=float(data.get("occlusion_hold_sec", defaults.occlusion_hold_sec)),
        show_candidate_boxes=bool(data.get("show_candidate_boxes", defaults.show_candidate_boxes)),
        output_scale=float(data.get("output_scale", defaults.output_scale)),
        output_frame_step=int(data.get("output_frame_step", defaults.output_frame_step)),
        show=bool(data.get("show", defaults.show)),
        preview_scale=float(data.get("preview_scale", defaults.preview_scale)),
        progress_every=int(data.get("progress_every", defaults.progress_every)),
    )


def _build_pyrus_config(data: Dict[str, Any]) -> PyrusConfig:
    raw_field_map = data.get("field_map", {})
    if not isinstance(raw_field_map, dict):
        raise ValueError("[pyrus.field_map] must be a table of pyrus_field_code = event_property_name.")
    return PyrusConfig(
        enabled=bool(data.get("enabled", False)),
        base_url=str(data["base_url"]) if data.get("base_url") else None,
        form_id=int(data["form_id"]) if data.get("form_id") is not None else None,
        bot_login_env=str(data["bot_login_env"]) if data.get("bot_login_env") else None,
        bot_key_env=str(data["bot_key_env"]) if data.get("bot_key_env") else None,
        max_retries=int(data.get("max_retries", 3)),
        event_types=tuple(str(item) for item in data.get("event_types", [])),
        field_map={str(field_code): str(source_key) for field_code, source_key in raw_field_map.items()},
        attachment_artifacts=tuple(str(item) for item in data.get("attachment_artifacts", [])),
        comment_template=str(data["comment_template"]) if data.get("comment_template") else None,
    )


def _build_deployment_config(item: Dict[str, Any]) -> DeploymentConfig:
    deployment_id = str(item.get("id", "")).strip()
    if not deployment_id:
        raise ValueError("Each deployment in the config must have a non-empty id.")

    source_kind = _parse_source_kind(item.get("source_kind"))
    patterns = tuple(str(pattern) for pattern in item.get("video_patterns", []))
    stream_uri = str(item["stream_uri"]) if item.get("stream_uri") else None
    stream_uri_env = str(item["stream_uri_env"]) if item.get("stream_uri_env") else None
    if source_kind == "stream" and not stream_uri and not stream_uri_env:
        raise ValueError(
            "Deployment '{0}' uses source_kind='stream' but does not define stream_uri or stream_uri_env.".format(
                deployment_id
            )
        )
    return DeploymentConfig(
        id=deployment_id,
        restaurant_id=str(item["restaurant_id"]) if item.get("restaurant_id") else None,
        restaurant_name=str(item["restaurant_name"]) if item.get("restaurant_name") else None,
        city=str(item["city"]) if item.get("city") else None,
        timezone=str(item["timezone"]) if item.get("timezone") else None,
        camera_id=str(item["camera_id"]) if item.get("camera_id") else None,
        table_id=str(item["table_id"]) if item.get("table_id") is not None else None,
        roi=_parse_roi(item.get("roi")),
        source_kind=source_kind,
        source_label=str(item["source_label"]) if item.get("source_label") else None,
        stream_uri=stream_uri,
        stream_uri_env=stream_uri_env,
        fps_hint=float(item["fps_hint"]) if item.get("fps_hint") is not None else None,
        video_patterns=patterns,
        conf_threshold=float(item["conf_threshold"]) if item.get("conf_threshold") is not None else None,
        context_padding=int(item["context_padding"]) if item.get("context_padding") is not None else None,
        frame_stride=int(item["frame_stride"]) if item.get("frame_stride") is not None else None,
        min_occupancy_sec=float(item["min_occupancy_sec"]) if item.get("min_occupancy_sec") is not None else None,
        occlusion_hold_sec=float(item["occlusion_hold_sec"]) if item.get("occlusion_hold_sec") is not None else None,
    )


def load_app_config(config_path: Optional[str]) -> Optional[AppConfig]:
    if not config_path:
        return None

    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    raw_data = tomllib.loads(path.read_text(encoding="utf-8"))
    defaults = _build_processing_defaults(raw_data.get("defaults", {}))
    pyrus = _build_pyrus_config(raw_data.get("pyrus", {}))
    deployments = tuple(_build_deployment_config(item) for item in raw_data.get("deployments", []))
    return AppConfig(path=path, defaults=defaults, pyrus=pyrus, deployments=deployments)


def select_deployment(
    config: Optional[AppConfig],
    video_path: Optional[Path],
    deployment_id: Optional[str],
) -> Optional[DeploymentConfig]:
    if config is None:
        return None

    if deployment_id:
        for deployment in config.deployments:
            if deployment.id == deployment_id:
                return deployment
        raise ValueError(f"Deployment '{deployment_id}' was not found in {config.path}.")

    if video_path is None:
        return None

    video_name = video_path.name
    for deployment in config.deployments:
        if any(fnmatch(video_name, pattern) for pattern in deployment.video_patterns):
            return deployment
    return None


def resolve_runtime_config(args) -> ResolvedRuntimeConfig:
    get_arg = lambda name: getattr(args, name, None)
    config = load_app_config(getattr(args, "config", None))
    video_arg = get_arg("video")
    video_path = Path(video_arg) if video_arg else None
    deployment = select_deployment(config, video_path, getattr(args, "deployment_id", None))
    defaults = config.defaults if config is not None else ProcessingDefaults()

    return ResolvedRuntimeConfig(
        config_path=config.path if config is not None else None,
        deployment_id=deployment.id if deployment is not None else None,
        restaurant_id=deployment.restaurant_id if deployment is not None else None,
        restaurant_name=deployment.restaurant_name if deployment is not None else None,
        city=deployment.city if deployment is not None else None,
        timezone=deployment.timezone if deployment is not None else None,
        camera_id=deployment.camera_id if deployment is not None else None,
        default_roi=deployment.roi if deployment is not None else None,
        source_kind=getattr(deployment, "source_kind", "file") if deployment is not None else "file",
        source_label=deployment.source_label if deployment is not None else None,
        stream_uri=deployment.stream_uri if deployment is not None else None,
        stream_uri_env=deployment.stream_uri_env if deployment is not None else None,
        fps_hint=deployment.fps_hint if deployment is not None else None,
        pyrus=config.pyrus if config is not None else PyrusConfig(),
        model=str(_coalesce(get_arg("model"), defaults.model)),
        conf_threshold=float(_coalesce(get_arg("conf_threshold"), getattr(deployment, "conf_threshold", None), defaults.conf_threshold)),
        overlap_threshold=float(_coalesce(get_arg("overlap_threshold"), defaults.overlap_threshold)),
        center_margin_ratio=float(_coalesce(get_arg("center_margin_ratio"), defaults.center_margin_ratio)),
        context_padding=int(_coalesce(get_arg("context_padding"), getattr(deployment, "context_padding", None), defaults.context_padding)),
        frame_stride=int(_coalesce(get_arg("frame_stride"), getattr(deployment, "frame_stride", None), defaults.frame_stride)),
        confirmation_steps=int(_coalesce(get_arg("confirmation_steps"), defaults.confirmation_steps)),
        max_frames=_coalesce(get_arg("max_frames"), defaults.max_frames),
        imgsz=int(_coalesce(get_arg("imgsz"), defaults.imgsz)),
        device=str(_coalesce(get_arg("device"), defaults.device)),
        tracker=str(_coalesce(get_arg("tracker"), defaults.tracker)),
        min_occupancy_sec=float(
            _coalesce(get_arg("min_occupancy_sec"), getattr(deployment, "min_occupancy_sec", None), defaults.min_occupancy_sec)
        ),
        table_id=str(_coalesce(get_arg("table_id"), getattr(deployment, "table_id", None), defaults.table_id)),
        occlusion_hold_sec=float(
            _coalesce(get_arg("occlusion_hold_sec"), getattr(deployment, "occlusion_hold_sec", None), defaults.occlusion_hold_sec)
        ),
        show_candidate_boxes=bool(_coalesce(get_arg("show_candidate_boxes"), defaults.show_candidate_boxes)),
        output_scale=float(_coalesce(get_arg("output_scale"), defaults.output_scale)),
        output_frame_step=int(_coalesce(get_arg("output_frame_step"), defaults.output_frame_step)),
        show=bool(_coalesce(get_arg("show"), defaults.show)),
        preview_scale=float(_coalesce(get_arg("preview_scale"), defaults.preview_scale)),
        progress_every=int(_coalesce(get_arg("progress_every"), defaults.progress_every)),
    )
