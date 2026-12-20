"""Bounded asynchronous global identities for transient live-preview packets."""

from __future__ import annotations

import json
import math
import struct
import threading
import time
from collections import Counter
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from boxmot_platform.engine.streaming.live import MAX_METADATA_BYTES, MAX_PACKET_BYTES, unpack_metadata


@dataclass
class _Assignments:
    """Retain one refresh and a bounded identity map per configured camera."""

    key: tuple[Any, ...]
    attempted: float = -math.inf
    calibration: dict[str, Any] | None = None
    rows: dict[int, tuple[float, dict[str, Any]]] = field(default_factory=dict)
    pending: Future | None = None
    pending_key: tuple[Any, ...] | None = None
    pending_tracks: tuple[int, ...] = ()

    def accept(self, checked: float, snapshot: dict[str, Any]) -> None:
        """Apply authoritative invalidation, preserving only unqueried aliases."""
        calibration = snapshot["calibration"]
        if calibration is None or calibration != self.calibration:
            self.rows.clear()
        self.calibration = calibration
        for track in self.pending_tracks:
            self.rows.pop(track, None)
        if calibration is not None:
            for track, row in snapshot["assignments"].items():
                if track in self.pending_tracks and all(row[name] == value for name, value in calibration.items()):
                    self.rows[track] = (checked, row)
        # Insertion order evicts old, absent tracks first. Current queries and
        # returned rows are independently bounded to 256 identities.
        while len(self.rows) > 256:
            self.rows.pop(next(iter(self.rows)))


class LiveAssociations:
    """Keep confirmed identities stable while refreshing active-epoch proofs."""

    def __init__(self, reader: Any, executor: ThreadPoolExecutor) -> None:
        self._reader = reader
        self._executor = executor
        self._lock = threading.Lock()
        self._cameras: dict[str, _Assignments] = {}

    def _read(
        self, camera: str, session: str, generation: int, tracks: tuple[int, ...]
    ) -> tuple[float, dict[str, Any]]:
        """Bound proof age from query start, including slow database responses."""
        checked = time.monotonic()
        return checked, self._reader.live_assignments(camera, session, generation, list(tracks))

    def enrich(self, camera: str, packet: bytes, *, cameras: list[str]) -> bytes:
        """Attach live-only identity proof without extending archived intervals."""
        metadata = unpack_metadata(packet)
        tracks = metadata.get("tracks")
        if not isinstance(tracks, list) or not all(isinstance(track, dict) for track in tracks):
            return packet
        # Camera workers cannot assert shared identities on the monitor's behalf.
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
            visible = tuple(sorted({track["track_id"] for track in clean if type(track.get("track_id")) is int}))[:256]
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
                        cached.key, cached.attempted, cached.calibration = key, -math.inf, None
                        cached.rows.clear()
                    if cached.pending is not None and cached.pending.done():
                        try:
                            checked, snapshot = cached.pending.result()
                            if cached.pending_key == key:
                                cached.accept(checked, snapshot)
                        except Exception:
                            # Read errors are not an authoritative empty result.
                            # Existing proofs expire after two seconds, allowing
                            # transient database delays without flashing IDs.
                            pass
                        cached.pending = None
                    now = time.monotonic()
                    if cached.pending is None and now - cached.attempted >= 0.2:
                        cached.attempted, cached.pending_key, cached.pending_tracks = now, key, visible
                        cached.pending = self._executor.submit(self._read, camera, session, generation, visible)
                    rows = {track: row for track, (checked, row) in cached.rows.items() if now - checked <= 2.0}
        eligible = {
            track: row
            for track, row in rows.items()
            if row["camera_id"] == camera
            and row["session_id"] == session
            and row["generation"] == generation
            and row["track_id"] == track
            and row["confirmed_timestamp_s"] <= timestamp
        }
        identities = Counter(
            eligible[track["track_id"]]["global_id"]
            for track in clean
            if type(track.get("track_id")) is int and track["track_id"] in eligible
        )
        for track in clean:
            if type(track.get("track_id")) is not int:
                continue
            assignment = eligible.get(track["track_id"])
            # Sequential aliases are valid; concurrent local tracks claiming
            # one identity in the same camera remain visibly unresolved.
            if assignment is not None and identities[assignment["global_id"]] == 1:
                track["association"] = {**assignment, "live_identity_confirmed": True}
        if clean == tracks:
            return packet
        raw = json.dumps({**metadata, "tracks": clean}, allow_nan=False, separators=(",", ":")).encode()
        length = struct.unpack_from("!I", packet)[0]
        image = packet[4 + length :]
        if len(raw) > MAX_METADATA_BYTES or len(raw) + 4 + len(image) > MAX_PACKET_BYTES:
            return packet
        return struct.pack("!I", len(raw)) + raw + image
