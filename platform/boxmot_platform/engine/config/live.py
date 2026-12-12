"""Bounded live imagery and optional trusted media relay settings."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from urllib.parse import urlsplit

from boxmot.utils.config import ConfigurationError


@dataclass(frozen=True, slots=True)
class LiveConfig:
    """Transient exact tracking frames, independent of evidence retention."""

    enabled: bool = False
    fps: float = 5
    width: int = 640
    max_age_s: float = 2

    def __post_init__(self) -> None:
        if type(self.enabled) is not bool:
            raise ConfigurationError("live.enabled must be a boolean.")
        for field, low, high in (("fps", 0.1, 15), ("max_age_s", 0.1, 30)):
            value = getattr(self, field)
            if (
                isinstance(value, bool) or not isinstance(value, (float, int))
                or not math.isfinite(value) or not low <= value <= high
            ):
                raise ConfigurationError(f"live.{field} must be between {low} and {high}.")
        if type(self.width) is not int or not 160 <= self.width <= 1920:
            raise ConfigurationError("live.width must be an integer between 160 and 1920.")


@dataclass(frozen=True, slots=True)
class MediaConfig:
    """Administrator-owned relay origins; credentials never enter viewer responses."""

    enabled: bool = False
    api_url: str = ""
    rtsp_url: str = ""
    whep_url: str = ""
    token_env: str = "BOXMOT_MEDIA_TOKEN"

    def __post_init__(self) -> None:
        if type(self.enabled) is not bool:
            raise ConfigurationError("media.enabled must be a boolean.")
        if not isinstance(self.token_env, str) or not re.fullmatch(r"[A-Z_][A-Z0-9_]{0,127}", self.token_env):
            raise ConfigurationError("media.token_env must name an environment variable.")
        for field in ("api_url", "rtsp_url", "whep_url"):
            value = getattr(self, field)
            if not isinstance(value, str):
                raise ConfigurationError(f"media.{field} must be an origin.")
            if not value:
                continue
            try:
                parts = urlsplit(value)
                valid = (
                    parts.scheme in (("rtsp", "rtsps") if field == "rtsp_url" else ("http", "https"))
                    and parts.hostname and not parts.username and not parts.password
                    and parts.path in ("", "/") and not parts.query and not parts.fragment
                    and (parts.port is None or 1 <= parts.port <= 65535)
                )
            except ValueError:
                valid = False
            if not valid:
                raise ConfigurationError(f"media.{field} must be a credential-free relay origin.")
