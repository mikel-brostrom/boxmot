"""Bounded live fan-out and same-origin WHEP signaling for configured cameras."""

from __future__ import annotations

import math
import re
import threading
import time
from dataclasses import dataclass
from typing import Any
from urllib.error import HTTPError
from urllib.parse import urljoin, urlsplit
from urllib.request import ProxyHandler, Request, build_opener
from uuid import uuid4

from boxmot.utils.config import ConfigurationError
from boxmot_platform.engine.config.live import LiveConfig, MediaConfig
from boxmot_platform.engine.streaming.live import MAX_PACKET_BYTES, unpack_metadata
from boxmot_platform.engine.streaming.media import NoRedirect, authorization, media_token


@dataclass
class _CameraFrame:
    lock: Any
    checked: float = -math.inf
    packet: bytes | None = None
    identity: str = ""
    captured: float = 0


class LiveFrames:
    """Fetch at most once per sample interval per camera, independently of viewers."""

    def __init__(self, config: LiveConfig) -> None:
        self.config = config
        self._lock = threading.Lock()
        self._cameras: dict[str, _CameraFrame] = {}
        self._opener = build_opener(ProxyHandler({}), NoRedirect())

    def read(self, camera: str, origin: str, after: str = "", *, policy: LiveConfig | None = None) -> bytes | None:
        """Return a fresh encoded frame without querying any observation tables."""
        policy = policy or self.config
        with self._lock:
            if camera not in self._cameras:
                if len(self._cameras) >= 64:
                    raise ValueError("Live camera capacity exceeded.")
                self._cameras[camera] = _CameraFrame(threading.Lock())
            cached = self._cameras[camera]
        with cached.lock:
            now = time.monotonic()
            if now - cached.checked >= 1 / policy.fps:
                cached.checked = now
                try:
                    with self._opener.open(origin.rstrip("/") + "/live", timeout=1) as response:
                        packet = response.read(MAX_PACKET_BYTES + 1)
                        if response.status == 204:
                            cached.packet = None
                        else:
                            metadata = unpack_metadata(packet)
                            captured = metadata.get("captured_at_unix_s")
                            if (
                                metadata.get("camera_id") != camera or not isinstance(captured, (int, float))
                                or not math.isfinite(captured) or captured > time.time() + 5
                            ):
                                raise ValueError("Invalid live camera metadata.")
                            cached.packet, cached.identity, cached.captured = packet, metadata["id"], captured
                except Exception:
                    if cached.packet is None or time.time() - cached.captured > policy.max_age_s:
                        raise ConnectionError("Camera live preview is unavailable.") from None
            if (
                cached.packet is None or cached.identity == after
                or time.time() - cached.captured > policy.max_age_s
            ):
                return None
            return cached.packet


class WhepProxy:
    """Keep relay credentials and upstream session locations out of the browser."""

    def __init__(self, config: MediaConfig) -> None:
        if not config.whep_url:
            raise ConfigurationError("The monitor media relay requires whep_url.")
        self.origin = config.whep_url.rstrip("/")
        self._authorization = authorization(media_token(config.token_env))
        self._opener = build_opener(ProxyHandler({}), NoRedirect())
        self._lock = threading.Lock()
        self._sessions: dict[str, tuple[str, str, float]] = {}
        self._pending = 0

    def _request(self, method: str, url: str, body: bytes | None = None) -> tuple[int, bytes, Any]:
        request = Request(url, method=method, data=body, headers={
            "Authorization": self._authorization, "Content-Type": "application/sdp",
        })
        try:
            response = self._opener.open(request, timeout=5)
        except HTTPError as exc:
            response = exc
        with response:
            data = response.read(128 * 1024 + 1)
            if len(data) > 128 * 1024:
                raise ConnectionError("Media signaling response exceeded its limit.")
            return response.status, data, response.headers

    def create(self, camera: str, offer: bytes) -> tuple[bytes, str]:
        """Create one bounded, camera-scoped full-ICE WHEP session."""
        with self._lock:
            now = time.monotonic()
            self._sessions = {key: value for key, value in self._sessions.items() if now - value[2] < 21600}
            if len(self._sessions) + self._pending >= 256:
                raise ConnectionError("Live video session capacity reached.")
            self._pending += 1
        try:
            endpoint = f"{self.origin}/{camera}/whep"
            status, answer, headers = self._request("POST", endpoint, offer)
            if status != 201 or not answer.startswith(b"v=0"):
                raise ConnectionError("Camera live video is unavailable.")
            location = headers.get("Location", "")
            target = urljoin(endpoint, location)
            parts, origin = urlsplit(target), urlsplit(self.origin)
            if (
                not location or (parts.scheme, parts.netloc) != (origin.scheme, origin.netloc)
                or not re.fullmatch(rf"/{re.escape(camera)}/whep/[A-Za-z0-9_-]+", parts.path)
                or parts.query or parts.fragment
            ):
                raise ConnectionError("Invalid media session location.")
            identity = uuid4().hex
            with self._lock:
                self._sessions[identity] = (camera, target, time.monotonic())
            return answer, f"/api/cameras/{camera}/whep/{identity}"
        except Exception:
            raise ConnectionError("Camera live video is unavailable.") from None
        finally:
            with self._lock:
                self._pending -= 1

    def delete(self, camera: str, identity: str) -> None:
        """Close only a previously issued session for the requested camera."""
        with self._lock:
            session = self._sessions.get(identity)
            if session is None or session[0] != camera:
                raise KeyError("Unknown media session.")
            del self._sessions[identity]
        try:
            self._request("DELETE", session[1])
        except Exception:
            pass
