"""Encode a single replaceable live frame on demand, without durable storage."""

from __future__ import annotations

import copy
import json
import struct
import threading
import time
from dataclasses import asdict
from typing import Any
from uuid import uuid4

from boxmot_platform.engine.config.live import LiveConfig

MAX_PACKET_BYTES = 4 * 1024 * 1024
MAX_METADATA_BYTES = 512 * 1024


def unpack_metadata(packet: bytes) -> dict[str, Any]:
    """Validate the bounded frame envelope before forwarding it to a viewer."""
    if not 6 <= len(packet) <= MAX_PACKET_BYTES:
        raise ValueError("Invalid live frame size.")
    length = struct.unpack_from("!I", packet)[0]
    if not 1 <= length <= MAX_METADATA_BYTES or length + 6 > len(packet):
        raise ValueError("Invalid live metadata size.")
    value = json.loads(packet[4:4 + length])
    if (
        not isinstance(value, dict) or not isinstance(value.get("id"), str)
        or packet[4 + length:6 + length] != b"\xff\xd8"
    ):
        raise ValueError("Invalid live frame envelope.")
    return value


class LivePreview:
    """One pending raw frame and one encoded result, shared by all viewers.

    Only viewer demand enables encoding. A pending sample is replaced when the
    encoder falls behind; neither encoding nor a network client holds up tracking.
    """

    def __init__(self, config: LiveConfig) -> None:
        self.config = config
        self._condition = threading.Condition()
        self._pending: tuple[Any, dict[str, Any], float] | None = None
        self._packet: bytes | None = None
        self._packet_at = 0.0
        self._interested_until = self._next = 0.0
        self._closed = False
        self.encoded = self.replaced = self.expired = self.failures = 0
        self._thread = threading.Thread(target=self._run, daemon=True, name="boxmot-live-preview")
        self._thread.start()

    def wants_frame(self) -> bool:
        """Avoid even metadata serialization when there is no due viewer sample."""
        now = time.monotonic()
        with self._condition:
            return not self._closed and now <= self._interested_until and now >= self._next

    def submit(self, image: Any, metadata: dict[str, Any], *, captured_at: float) -> None:
        """Sample immutable frames only while a viewer is actively requesting them."""
        now = time.monotonic()
        with self._condition:
            if self._closed or now > self._interested_until or now < self._next:
                return
            interval = 1 / self.config.fps
            # Keep the sampling phase when source frames arrive late.
            # Starting a fresh interval at every arrival otherwise rounds the
            # preview rate down to a slower multiple of the source frame rate.
            # Skip every missed deadline at once; no catch-up work is queued.
            self._next += (int((now - self._next) / interval) + 1) * interval
            if self._next <= now:  # Rounding at an exact deadline must still advance.
                self._next += interval
            if now - captured_at > self.config.max_age_s:
                self.expired += 1
                return
            if self._pending is not None:
                self.replaced += 1
            self._pending = (image.copy(), copy.deepcopy(metadata), captured_at)
            self._condition.notify()

    def read(self) -> bytes | None:
        """Refresh viewer interest and return the newest unexpired immutable packet."""
        now = time.monotonic()
        with self._condition:
            if self._closed:
                return None
            if now > self._interested_until:
                self._next = now
            self._interested_until = now + max(3, 2 / self.config.fps)
            if self._packet is None or now - self._packet_at > self.config.max_age_s:
                return None
            return self._packet

    def snapshot(self) -> dict[str, Any]:
        """Expose policy and bounded counters independently of the archive."""
        with self._condition:
            return {
                **asdict(self.config), "encoded": self.encoded, "replaced": self.replaced,
                "expired": self.expired, "failures": self.failures,
                "active": time.monotonic() <= self._interested_until,
            }

    def _run(self) -> None:
        """Resize and encode outside the tracking thread and the publication lock."""
        import cv2

        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._closed or self._pending is not None)
                if self._closed:
                    return
                image, metadata, captured_at = self._pending
                self._pending = None
            try:
                height, width = image.shape[:2]
                if width > self.config.width:
                    image = cv2.resize(image, (self.config.width, max(1, round(height * self.config.width / width))))
                ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 75])
                if not ok:
                    raise ValueError("Live image encoding failed.")
                data = {
                    **metadata, "id": uuid4().hex, "width": width, "height": height,
                    "retained": False, "latency_origin": "decoder_receipt",
                }
                raw = json.dumps(data, allow_nan=False, separators=(",", ":")).encode()
                packet = struct.pack("!I", len(raw)) + raw + encoded.tobytes()
                if len(raw) > MAX_METADATA_BYTES or len(packet) > MAX_PACKET_BYTES:
                    raise ValueError("Live frame exceeds its size budget.")
                with self._condition:
                    if self._closed:
                        return
                    if time.monotonic() - captured_at > self.config.max_age_s:
                        self.expired += 1
                    else:
                        self._packet, self._packet_at = packet, captured_at
                        self.encoded += 1
            except Exception:
                with self._condition:
                    self.failures += 1

    def close(self) -> None:
        """Discard transient samples and stop the encoder with a bounded wait."""
        with self._condition:
            self._closed = True
            self._pending = self._packet = None
            self._condition.notify_all()
        self._thread.join(timeout=2)
