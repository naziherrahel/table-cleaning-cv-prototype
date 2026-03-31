from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
from urllib.parse import urlsplit, urlunsplit

from .config import ResolvedRuntimeConfig


@dataclass(frozen=True)
class CaptureSource:
    kind: str
    open_target: str
    display_name: str
    reference: str
    is_seekable: bool
    fps_hint: Optional[float] = None

    @property
    def is_stream(self) -> bool:
        return self.kind == "stream"


def _redact_uri(raw_uri: str) -> str:
    if "://" not in raw_uri:
        return raw_uri

    parts = urlsplit(raw_uri)
    username = parts.username or ""
    auth_prefix = ""
    if username:
        auth_prefix = "{0}{1}@".format(username, ":***" if parts.password else "")
    hostname = parts.hostname or ""
    port = ":{0}".format(parts.port) if parts.port else ""
    safe_netloc = "{0}{1}{2}".format(auth_prefix, hostname, port)
    return urlunsplit((parts.scheme, safe_netloc, parts.path, "", ""))


def resolve_capture_source(args, runtime: ResolvedRuntimeConfig) -> CaptureSource:
    video_arg = getattr(args, "video", None)
    source_uri_arg = getattr(args, "source_uri", None)
    source_uri_env_arg = getattr(args, "source_uri_env", None)

    if video_arg and source_uri_arg:
        raise ValueError("Use either --video or --source-uri, not both.")
    if video_arg and source_uri_env_arg:
        raise ValueError("Use either --video or --source-uri-env, not both.")
    if source_uri_arg and source_uri_env_arg:
        raise ValueError("Use either --source-uri or --source-uri-env, not both.")

    if video_arg:
        video_path = Path(video_arg)
        if not video_path.exists():
            raise FileNotFoundError(f"Video file not found: {video_path}")
        return CaptureSource(
            kind="file",
            open_target=str(video_path),
            display_name=video_path.name,
            reference=str(video_path),
            is_seekable=True,
        )

    if source_uri_arg:
        redacted = _redact_uri(str(source_uri_arg))
        return CaptureSource(
            kind="stream",
            open_target=str(source_uri_arg),
            display_name=runtime.source_label or runtime.camera_id or redacted,
            reference=redacted,
            is_seekable=False,
            fps_hint=runtime.fps_hint,
        )

    env_name = source_uri_env_arg or runtime.stream_uri_env
    if env_name:
        env_value = os.getenv(env_name)
        if not env_value:
            raise ValueError("Environment variable '{0}' is not set, but it is required for the camera stream.".format(env_name))
        redacted = _redact_uri(env_value)
        return CaptureSource(
            kind="stream",
            open_target=env_value,
            display_name=runtime.source_label or runtime.camera_id or redacted,
            reference=redacted,
            is_seekable=False,
            fps_hint=runtime.fps_hint,
        )

    if runtime.source_kind == "stream":
        if runtime.stream_uri:
            redacted = _redact_uri(runtime.stream_uri)
            return CaptureSource(
                kind="stream",
                open_target=runtime.stream_uri,
                display_name=runtime.source_label or runtime.camera_id or redacted,
                reference=redacted,
                is_seekable=False,
                fps_hint=runtime.fps_hint,
            )
        raise ValueError(
            "Deployment '{0}' is configured as a stream source. Provide stream_uri, stream_uri_env, --source-uri, or --source-uri-env.".format(
                runtime.deployment_id or "unknown"
            )
        )

    raise ValueError("No input source provided. Use --video for files or --source-uri / --source-uri-env for camera streams.")
