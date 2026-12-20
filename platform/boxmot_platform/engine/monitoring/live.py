"""Bounded live fan-out and same-origin WHEP signaling for configured cameras."""

from __future__ import annotations

import math
import re
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor, wait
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
            interval = 1 / policy.fps
            remaining = interval - (time.monotonic() - cached.checked)
            wait_for = remaining if (
                cached.packet is not None and after and after == cached.identity
                and 0 < remaining <= min(0.25, interval)
            ) else 0
        if wait_for:
            # Browser timers and other viewers can shift the refresh phase.
            # Wait once for the next sample instead of delaying a full poll.
            # Release both locks so new viewers and other cameras stay prompt.
            time.sleep(wait_for)
        with cached.lock:
            now = time.monotonic()
            # Another viewer may have refreshed while this request waited.
            if now >= cached.checked + interval:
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
                                metadata.get("camera_id") != camera
                                or not isinstance(captured, (int, float))
                                or not math.isfinite(captured)
                                or captured > time.time() + 5
                            ):
                                raise ValueError("Invalid live camera metadata.")
                            cached.packet, cached.identity, cached.captured = packet, metadata["id"], captured
                except Exception:
                    if cached.packet is None or time.time() - cached.captured > policy.max_age_s:
                        raise ConnectionError("Camera live preview is unavailable.") from None
            if cached.packet is None or cached.identity == after or time.time() - cached.captured > policy.max_age_s:
                return None
            return cached.packet


@dataclass
class _MediaSession:
    camera: str
    target: str
    created: float
    owner: str | None = None
    expires_at: float | None = None
    closing: bool = False


class WhepProxy:
    """Keep relay credentials and upstream session locations out of the browser."""

    def __init__(self, config: MediaConfig) -> None:
        if not config.whep_url:
            raise ConfigurationError("The monitor media relay requires whep_url.")
        self.origin = config.whep_url.rstrip("/")
        self._authorization = authorization(media_token(config.token_env))
        self._opener = build_opener(ProxyHandler({}), NoRedirect())
        self._lock = threading.Lock()
        self._sessions: dict[str, _MediaSession] = {}
        self._pending = 0
        self._owner_validator: Callable[[str], bool] | None = None
        self._stop = threading.Event()
        self._cleaner: threading.Thread | None = None
        self._executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="boxmot-whep-delete")
        self._deleting: dict[str, Future[None]] = {}
        self._closed = False
        self._shutdown = False

    def set_owner_validator(self, validator: Callable[[str], bool]) -> None:
        """Require live auth sessions and start bounded expiry cleanup before serving requests."""
        with self._lock:
            if self._closed or self._sessions or self._pending or self._owner_validator is not None:
                raise RuntimeError("Configure media authentication before serving requests.")
            self._owner_validator = validator
            self._cleaner = threading.Thread(target=self._cleanup_loop, name="boxmot-whep-expiry", daemon=True)
            self._cleaner.start()

    def _active_owner(self, owner: str | None, expires_at: float | None) -> bool:
        """Check auth outside the media lock to avoid nested auth/media locking."""
        if self._owner_validator is None:
            return owner is None and expires_at is None
        return bool(
            owner
            and expires_at is not None
            and math.isfinite(expires_at)
            and expires_at > time.time()
            and self._owner_validator(owner)
        )

    def _cleanup_loop(self) -> None:
        """Queue expired sessions each second; failures keep their bounded capacity and retry."""
        while not self._stop.wait(1):
            self._schedule_cleanup()

    def _schedule_cleanup(self) -> None:
        with self._lock:
            if self._shutdown:
                return
            for identity, session in self._sessions.items():
                if session.expires_at is not None and session.expires_at <= time.time():
                    session.closing = True
                previous = self._deleting.get(identity)
                if session.closing and (previous is None or previous.done()):
                    self._deleting[identity] = self._executor.submit(self._dispose, identity, session)

    def _dispose(self, identity: str, session: _MediaSession) -> None:
        """Keep failed relay deletions retryable without exposing credentials or blocking auth."""
        try:
            status, _, _ = self._request("DELETE", session.target)
            if status not in (200, 202, 204, 404, 410):
                return
        except Exception:
            return
        with self._lock:
            if self._sessions.get(identity) is session:
                del self._sessions[identity]

    def revoke_owner(self, owner: str) -> None:
        """Queue this user's relay sessions for immediate teardown without network I/O here."""
        with self._lock:
            if self._closed:
                return
            for session in self._sessions.values():
                if session.owner == owner:
                    session.closing = True
        self._schedule_cleanup()

    def close(self) -> None:
        """Try closing all relay sessions, with a five-second total shutdown wait."""
        deadline = time.monotonic() + 5
        with self._lock:
            if self._closed:
                return
            self._closed = True
            for session in self._sessions.values():
                session.closing = True
        self._stop.set()
        if self._cleaner is not None:
            self._cleaner.join(timeout=1)
        self._schedule_cleanup()
        with self._lock:
            futures = tuple(self._deleting.values())
        wait(futures, timeout=max(0, deadline - time.monotonic()))
        with self._lock:
            self._shutdown = True
        self._executor.shutdown(wait=False, cancel_futures=True)

    def _request(self, method: str, url: str, body: bytes | None = None) -> tuple[int, bytes, Any]:
        request = Request(
            url,
            method=method,
            data=body,
            headers={
                "Authorization": self._authorization,
                "Content-Type": "application/sdp",
            },
        )
        try:
            response = self._opener.open(request, timeout=5)
        except HTTPError as exc:
            response = exc
        with response:
            data = response.read(128 * 1024 + 1)
            if len(data) > 128 * 1024:
                raise ConnectionError("Media signaling response exceeded its limit.")
            return response.status, data, response.headers

    def create(
        self, camera: str, offer: bytes, *, owner: str | None = None, expires_at: float | None = None
    ) -> tuple[bytes, str]:
        """Create one bounded, camera-scoped full-ICE WHEP session."""
        if not self._active_owner(owner, expires_at):
            raise ConnectionError("Live video session authorization expired.")
        with self._lock:
            now = time.monotonic()
            self._sessions = {
                key: value
                for key, value in self._sessions.items()
                if value.owner is not None or now - value.created < 21600
            }
            self._deleting = {key: value for key, value in self._deleting.items() if not value.done()}
            if self._closed:
                raise ConnectionError("Live video is shutting down.")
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
                not location
                or (parts.scheme, parts.netloc) != (origin.scheme, origin.netloc)
                or not re.fullmatch(rf"/{re.escape(camera)}/whep/[A-Za-z0-9_-]+", parts.path)
                or parts.query
                or parts.fragment
            ):
                raise ConnectionError("Invalid media session location.")
            identity = uuid4().hex
            session = _MediaSession(camera, target, time.monotonic(), owner, expires_at)
            with self._lock:
                self._sessions[identity] = session
                closed = self._closed
            # Store first: logout either marks this entry or this second auth check
            # catches a logout that completed while the relay POST was in flight.
            if closed or not self._active_owner(owner, expires_at):
                with self._lock:
                    session.closing = True
                if closed:
                    self._dispose(identity, session)
                else:
                    self._schedule_cleanup()
                raise ConnectionError("Live video session authorization expired.")
            return answer, f"/api/cameras/{camera}/whep/{identity}"
        except Exception:
            raise ConnectionError("Camera live video is unavailable.") from None
        finally:
            with self._lock:
                self._pending -= 1

    def delete(self, camera: str, identity: str, *, owner: str | None = None) -> None:
        """Close only a previously issued session for the requested camera."""
        with self._lock:
            session = self._sessions.get(identity)
            if session is None or session.camera != camera or session.owner != owner or session.closing:
                raise KeyError("Unknown media session.")
            session.closing = True
        if self._owner_validator is None:
            self._dispose(identity, session)
            with self._lock:
                self._sessions.pop(identity, None)
        else:
            self._schedule_cleanup()
