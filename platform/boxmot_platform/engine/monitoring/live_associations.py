"""Bounded asynchronous global identities for transient live-preview packets."""

from __future__ import annotations

import json
import math
import struct
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from boxmot_platform.engine.streaming.live import MAX_METADATA_BYTES, MAX_PACKET_BYTES, unpack_metadata


@dataclass
class _Assignments:
    """Retain one refresh and one small identity map per configured camera."""

    key: tuple[Any, ...]
    checked: float = -math.inf
    rows: dict[int, dict[str, Any]] = field(default_factory=dict)
    pending: Future | None = None
    pending_key: tuple[Any, ...] | None = None


class LiveAssociations:
    """Refresh independently of video; missing/stale evidence keeps local IDs."""

    def __init__(self, reader: Any, executor: ThreadPoolExecutor) -> None:
        self._reader = reader
        self._executor = executor
        self._lock = threading.Lock()
        self._cameras: dict[str, _Assignments] = {}

    def _read(self, camera: str, session: str, generation: int) -> tuple[float, dict[int, dict[str, Any]]]:
        """Timestamp completion so a slow query never blocks a live response."""
        rows = self._reader.live_assignments(camera, session, generation)
        return time.monotonic(), rows

    def enrich(self, camera: str, packet: bytes, *, cameras: list[str]) -> bytes:
        """Extend confirmed mappings only for fresh, exact-key live metadata."""
        metadata = unpack_metadata(packet)
        tracks = metadata.get("tracks")
        if not isinstance(tracks, list) or not all(isinstance(track, dict) for track in tracks):
            return packet
        # A camera worker cannot assert a shared identity on the monitor's
        # behalf. Only this bounded active-epoch lookup supplies associations.
        clean = [{key: value for key, value in track.items() if key != "association"} for track in tracks]
        session, generation = metadata.get("session_id"), metadata.get("generation")
        timestamp, captured = metadata.get("timestamp_s"), metadata.get("captured_at_unix_s")
        valid = (
            camera in cameras
            and metadata.get("camera_id") == camera
            and isinstance(session, str)
            and 1 <= len(session) <= 256
            and type(generation) is int
            and generation >= 0
            and type(timestamp) in (float, int)
            and math.isfinite(timestamp)
            and timestamp >= 0
            and type(captured) in (float, int)
            and math.isfinite(captured)
            and -0.25 <= time.time() - captured <= 2.0
        )
        rows: dict[int, dict[str, Any]] = {}
        if valid and clean:
            key = (session, generation, tuple(sorted(cameras)))
            with self._lock:
                for removed in self._cameras.keys() - set(cameras):
                    previous = self._cameras.pop(removed)
                    if previous.pending is not None:
                        previous.pending.cancel()
                cached = self._cameras.get(camera)
                if cached is None and len(self._cameras) < 64:
                    cached = self._cameras[camera] = _Assignments(key)
                if cached is not None:
                    if cached.key != key:
                        cached.key, cached.checked, cached.rows = key, -math.inf, {}
                    if cached.pending is not None and cached.pending.done():
                        try:
                            checked, values = cached.pending.result()
                            if cached.pending_key == key:
                                cached.checked, cached.rows = checked, values
                        except Exception:
                            # Storage may be offline while camera pixels are
                            # available. Never retain identities on read errors.
                            cached.checked, cached.rows = time.monotonic(), {}
                        cached.pending = None
                    now = time.monotonic()
                    if cached.pending is None and now - cached.checked >= 0.15:
                        cached.pending_key = key
                        cached.pending = self._executor.submit(self._read, camera, session, generation)
                    # The 100 ms grace permits a normal refresh to complete but
                    # does not preserve old epochs while a query is delayed.
                    if now - cached.checked <= 0.25:
                        rows = cached.rows
        wall_now = time.time()
        for track in clean:
            if type(track.get("track_id")) is not int:
                continue
            assignment = rows.get(track.get("track_id"))
            if assignment is None:
                continue
            if (
                assignment["camera_id"] == camera
                and assignment["session_id"] == session
                and assignment["generation"] == generation
                and assignment["track_id"] == track.get("track_id")
                and wall_now <= assignment["_live_expires_at"]
                and assignment["confirmed_timestamp_s"]
                <= timestamp
                <= min(assignment["live_valid_until_timestamp_s"], assignment["last_timestamp_s"] + 1.0)
            ):
                track["association"] = {key: value for key, value in assignment.items() if not key.startswith("_")}
        if clean == tracks:
            return packet
        raw = json.dumps({**metadata, "tracks": clean}, allow_nan=False, separators=(",", ":")).encode()
        length = struct.unpack_from("!I", packet)[0]
        image = packet[4 + length :]
        if len(raw) > MAX_METADATA_BYTES or len(raw) + 4 + len(image) > MAX_PACKET_BYTES:
            return packet
        return struct.pack("!I", len(raw)) + raw + image
