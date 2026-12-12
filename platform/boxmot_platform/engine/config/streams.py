"""Validated authored settings for one camera or recorded image sequence."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

from boxmot.engine.config.runtime import build_mode_namespace
from boxmot.utils.config import ConfigurationError, load_yaml_mapping
from boxmot_platform.engine.config.association import AssociationPublisherConfig
from boxmot_platform.engine.config.live import LiveConfig, MediaConfig
from boxmot_platform.engine.config.monitor import PreviewConfig
from boxmot_platform.engine.config.tracking import resolve_stream_tracking
from boxmot_platform.incidents.config import IncidentConfig


@dataclass(frozen=True, slots=True)
class StreamConfig:
    """Camera identity and deployment policy; credentials stay in the environment."""

    camera_id: str
    source_url_env: str = "BOXMOT_CAMERA_URL"
    source_type: str = "network"
    recording_id: str = ""
    processing_generation: int | None = None
    recordings_root: Path = Path("/recordings")
    materializations_root: Path | None = None
    database_url_env: str = "BOXMOT_ATTRIBUTES_DATABASE_URL"
    attributes: Any = "person-appearance-vllm-cpu"
    attributes_host: str | None = None
    tracking: dict[str, Any] = field(default_factory=dict)
    preview: PreviewConfig | dict[str, Any] = field(default_factory=PreviewConfig)
    live: LiveConfig | dict[str, Any] = field(default_factory=LiveConfig)
    media: MediaConfig | dict[str, Any] = field(default_factory=MediaConfig)
    association: AssociationPublisherConfig | dict[str, Any] = field(default_factory=AssociationPublisherConfig)
    incidents: IncidentConfig | dict[str, Any] = field(default_factory=IncidentConfig)
    output_dir: Path = Path("runs/streams")
    health_port: int = 8080
    capture_timeout_s: float = 10
    capture_backend: str = "ffmpeg"
    max_frame_age_s: float = 0
    rtsp_transport: str = "auto"
    decoder_buffering: str = "default"
    timestamp_source: str = "capture"
    reconnect_max_s: float = 30
    ready_timeout_s: float = 30
    rotation_bytes: int = 64 * 1024 * 1024
    rotation_seconds: float = 3600
    retention_days: int = 7
    max_output_bytes: int = 512 * 1024 * 1024
    max_pending_jobs: int = 1000
    max_crop_bytes: int = 256 * 1024 * 1024
    max_frame_bytes: int = 32 * 1024 * 1024

    def __post_init__(self) -> None:
        for name, config_type in (("live", LiveConfig), ("media", MediaConfig), ("incidents", IncidentConfig)):
            value = getattr(self, name)
            if isinstance(value, dict):
                try:
                    value = config_type(**value)
                except TypeError:
                    raise ConfigurationError(f"Unsupported {name} settings.") from None
                object.__setattr__(self, name, value)
            if not isinstance(value, config_type):
                raise ConfigurationError(f"{name} must be a mapping of settings.")
        if isinstance(self.association, dict):
            try:
                object.__setattr__(self, "association", AssociationPublisherConfig(**self.association))
            except TypeError:
                raise ConfigurationError("Unsupported association publisher settings.") from None
        if not isinstance(self.association, AssociationPublisherConfig):
            raise ConfigurationError("association must be a mapping of publisher settings.")
        if isinstance(self.preview, dict):
            try:
                object.__setattr__(self, "preview", PreviewConfig(**self.preview))
            except TypeError:
                raise ConfigurationError("Unsupported preview settings.") from None
        if not isinstance(self.preview, PreviewConfig):
            raise ConfigurationError("preview must be a mapping of archive settings.")
        if not isinstance(self.camera_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,62}", self.camera_id):
            raise ConfigurationError("camera_id must contain 1–63 letters, digits, underscores or hyphens.")
        if not isinstance(self.source_url_env, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", self.source_url_env):
            raise ConfigurationError("source_url_env must be an environment variable name.")
        if not isinstance(self.database_url_env, str) or not re.fullmatch(
            r"[A-Za-z_][A-Za-z0-9_]*", self.database_url_env
        ):
            raise ConfigurationError("database_url_env must be an environment variable name.")
        if self.capture_backend not in ("ffmpeg", "gstreamer"):
            raise ConfigurationError("capture_backend must be 'ffmpeg' or 'gstreamer'.")
        if self.source_type not in ("network", "recording"):
            raise ConfigurationError("source_type must be 'network' or 'recording'.")
        if self.processing_generation is not None and (
            type(self.processing_generation) is not int or self.processing_generation < 0
        ):
            raise ConfigurationError("processing_generation must be a nonnegative integer or null.")
        if self.processing_generation is not None and self.source_type != "recording":
            raise ConfigurationError("processing_generation requires source_type 'recording'.")
        if self.source_type == "recording":
            if not isinstance(self.recording_id, str) or not re.fullmatch(r"[a-f0-9]{32}", self.recording_id):
                raise ConfigurationError("recording_id must identify an uploaded recording.")
            if self.association.enabled or self.media.enabled:
                raise ConfigurationError("Recordings do not support cross-camera association or live media relay.")
            object.__setattr__(self, "timestamp_source", "media")
        elif self.recording_id != "":
            raise ConfigurationError("recording_id requires source_type 'recording'.")
        if not isinstance(self.recordings_root, (str, Path)) or not str(self.recordings_root).strip():
            raise ConfigurationError("recordings_root must be a directory path.")
        object.__setattr__(self, "recordings_root", Path(self.recordings_root))
        if self.materializations_root is not None:
            if (
                not isinstance(self.materializations_root, (str, Path))
                or "\x00" in str(self.materializations_root)
                or not Path(self.materializations_root).is_absolute()
                or ".." in Path(self.materializations_root).parts
            ):
                raise ConfigurationError("materializations_root must be an absolute directory or null.")
            object.__setattr__(self, "materializations_root", Path(self.materializations_root))
        if self.timestamp_source not in ("capture", "media"):
            raise ConfigurationError("timestamp_source must be 'capture' or 'media'.")
        if self.rtsp_transport not in ("auto", "tcp", "udp"):
            raise ConfigurationError("rtsp_transport must be 'auto', 'tcp' or 'udp'.")
        if self.decoder_buffering not in ("default", "low_latency"):
            raise ConfigurationError("decoder_buffering must be 'default' or 'low_latency'.")
        if (
            isinstance(self.max_frame_age_s, bool)
            or not isinstance(self.max_frame_age_s, (int, float))
            or not math.isfinite(self.max_frame_age_s)
            or self.max_frame_age_s < 0
        ):
            raise ConfigurationError("max_frame_age_s must be finite and nonnegative; zero disables rejection.")
        for name in (
            "health_port",
            "rotation_bytes",
            "retention_days",
            "max_output_bytes",
            "max_pending_jobs",
            "max_crop_bytes",
            "max_frame_bytes",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ConfigurationError(f"{name} must be a positive integer.")
        if self.health_port > 65535:
            raise ConfigurationError("health_port must be <= 65535.")
        for name in ("capture_timeout_s", "reconnect_max_s", "ready_timeout_s", "rotation_seconds"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ConfigurationError(f"{name} must be finite and positive.")
        if not isinstance(self.tracking, dict):
            raise ConfigurationError("tracking must be a mapping of tracking settings.")
        allowed = {
            "experiment",
            "detector",
            "tracker",
            "reid",
            "device",
            "half",
            "conf",
            "iou",
            "imgsz",
            "classes",
            "geometry",
            "tracker_config",
            "tracker_backend",
            "per_class",
            "variable_dt",
        }
        unknown = set(self.tracking) - allowed
        if unknown:
            raise ConfigurationError(f"Unsupported streaming tracking options: {', '.join(sorted(unknown))}.")
        if self.tracking.get("tracker") == "edgetam":
            raise ConfigurationError("Streaming requires a detector-driven tracker.")
        resolved_tracking = resolve_stream_tracking(self.tracking)
        if self.association.enabled and self.association.include_embeddings and not resolved_tracking.get("reid"):
            raise ConfigurationError("Association embeddings require a tracking.reid encoder or experiment ReID.")
        object.__setattr__(self, "output_dir", Path(self.output_dir))

    def tracking_args(self) -> Any:
        """Normalize authored experiment defaults and explicit camera overrides."""
        return build_mode_namespace(
            "track",
            {
                **resolve_stream_tracking(self.tracking),
                "show": False,
                "save": False,
                "save_json": False,
                "save_txt": False,
            },
            explicit_keys=self.tracking,
        )


def load_stream_config(path: str | Path) -> StreamConfig:
    """Load one strict YAML configuration with no embedded camera credentials."""
    values = load_yaml_mapping(Path(path))
    unknown = set(values) - {item.name for item in fields(StreamConfig)}
    if unknown:
        raise ConfigurationError(f"Unknown stream configuration fields: {', '.join(sorted(unknown))}.")
    if "camera_id" not in values:
        raise ConfigurationError("Stream configuration requires camera_id.")
    return StreamConfig(**values)
