"""Small independent health endpoint with distinct live and ready conditions."""

from __future__ import annotations

import json
import math
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

_LATENCY_STAGES = (
    "receipt_to_start",
    "pipeline",
    "persistence",
    "receipt_to_result",
    "receipt_to_completion",
    "processed_interval",
)
_LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0)
_LATENCY_WINDOW = 300


class _LatencyWindow:
    """Fixed-memory recent quantiles and cumulative Prometheus histogram counts."""

    def __init__(self) -> None:
        self.samples: deque[float] = deque(maxlen=_LATENCY_WINDOW)
        self.buckets = [0] * len(_LATENCY_BUCKETS)
        self.count = 0
        self.total = 0.0

    def observe(self, seconds: float) -> None:
        self.samples.append(seconds)
        self.count += 1
        self.total += seconds
        for index, boundary in enumerate(_LATENCY_BUCKETS):
            if seconds <= boundary:
                self.buckets[index] += 1

    def snapshot(self) -> dict[str, int | float | None]:
        ordered = sorted(self.samples)
        return {
            "count": self.count,
            "window_count": len(ordered),
            "p50": ordered[math.ceil(0.5 * len(ordered)) - 1] if ordered else None,
            "p95": ordered[math.ceil(0.95 * len(ordered)) - 1] if ordered else None,
            "p99": ordered[math.ceil(0.99 * len(ordered)) - 1] if ordered else None,
            "max": ordered[-1] if ordered else None,
            "last": self.samples[-1] if ordered else None,
            "mean": sum(ordered) / len(ordered) if ordered else None,
        }


class StreamHealth:
    """Liveness follows supervision; readiness additionally requires fresh frames."""

    def __init__(self, ready_timeout_s: float = 30) -> None:
        self.ready_timeout_s = ready_timeout_s
        self.heartbeat = time.monotonic()
        self.last_frame = 0.0
        self.owned = False
        self.initialized = False
        self.connected = False
        self.stopping = False
        self.source_type = "network"
        self.source_state = "connecting"
        self.recording_id: str | None = None
        self.recording_frame_count: int | None = None
        self.recording_position_s: float | None = None
        self.recording_duration_s: float | None = None
        self.frames = 0
        self.dropped_frames = 0
        self.stale_frames = 0
        self.received_frames = 0
        self.reconnects = 0
        self.pending_batches = 0
        self.queued_crop_bytes = 0
        self.oldest_batch_age_s = 0.0
        self.mean_frame_ms = 0.0
        self.processing_seconds = 0.0
        self.attribute_events = dict.fromkeys(("completed", "failed", "cancelled", "ineligible"), 0)
        self._queue_observed_at = 0.0
        self.ownership_lost: threading.Event | None = None
        self.preview = None
        self.live_preview = None
        self.association = None
        self.incidents = None
        self._latencies = {stage: _LatencyWindow() for stage in _LATENCY_STAGES}
        self._latency_lock = threading.Lock()

    def snapshot(self) -> dict[str, object]:
        now = time.monotonic()
        live = not self.stopping and now - self.heartbeat < max(60, self.ready_timeout_s)
        owned = self.owned and (self.ownership_lost is None or not self.ownership_lost.is_set())
        completed = self.source_type == "recording" and self.source_state == "completed"
        ready = live and owned and (completed or (self.connected and now - self.last_frame < self.ready_timeout_s))
        with self._latency_lock:
            latencies = {stage: window.snapshot() for stage, window in self._latencies.items()}
        return {
            "live": live,
            "ready": ready,
            "connected": self.connected,
            "initialized": self.initialized,
            "source_type": self.source_type,
            "source_state": self.source_state,
            "recording_id": self.recording_id,
            "recording_frame_count": self.recording_frame_count,
            "recording_position_s": self.recording_position_s,
            "recording_duration_s": self.recording_duration_s,
            "frame_age_s": now - self.last_frame if self.last_frame else None,
            "frames": self.frames,
            "dropped_frames": self.dropped_frames,
            "stale_frames": self.stale_frames,
            "received_frames": self.received_frames,
            "latency_origin": "decoder_receipt",
            "latency_window_frames": _LATENCY_WINDOW,
            "latencies_s": latencies,
            "live_preview": self.live_preview.snapshot() if self.live_preview is not None else None,
            "reconnects": self.reconnects,
            "pending_batches": self.pending_batches,
            "queued_crop_bytes": self.queued_crop_bytes,
            "oldest_batch_age_s": (
                self.oldest_batch_age_s + max(0, now - self._queue_observed_at)
                if self.pending_batches and self._queue_observed_at
                else self.oldest_batch_age_s
            ),
            "mean_frame_ms": self.mean_frame_ms,
            "association": self.association.snapshot() if self.association is not None else None,
            "incidents": self.incidents.snapshot() if self.incidents is not None else None,
            "preview": (
                {
                    "committed": self.preview.committed,
                    "dropped": self.preview.dropped,
                    "failures": self.preview.failures,
                }
                if self.preview is not None
                else None
            ),
        }

    def observe_latency(self, stage: str, seconds: float) -> None:
        """Observe a fixed stage; ages start at decoder receipt, not sensor exposure."""
        if stage not in self._latencies:
            raise ValueError("Unknown stream latency stage.")
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError("Stream latency must be finite and nonnegative.")
        with self._latency_lock:
            self._latencies[stage].observe(seconds)

    def observe_queue(self, metrics: dict[str, int | float]) -> None:
        """Cache database aggregates; HTTP probes never query the database."""
        self.pending_batches = int(metrics["pending_batches"])
        self.queued_crop_bytes = int(metrics["queued_crop_bytes"])
        self.oldest_batch_age_s = float(metrics["oldest_batch_age_s"])
        self._queue_observed_at = time.monotonic()

    def observe_attribute_event(self, event: dict[str, object]) -> None:
        """Count acknowledged exports, including recovered events from old sessions."""
        status = event.get("status")
        if isinstance(status, str) and status in self.attribute_events:
            self.attribute_events[status] += 1

    def metrics(self) -> bytes:
        """Render bounded Prometheus text with no frame, session, or URL labels.

        Counters have this worker process's lifetime. Queue gauges describe the
        current session and are sampled by supervision, never by a scrape.
        """
        snapshot = self.snapshot()
        samples = (
            ("ready", "gauge", "Worker owns the camera and has fresh frames.", int(snapshot["ready"])),
            ("initialized", "gauge", "Tracking pipeline initialization completed.", int(self.initialized)),
            ("frames_total", "counter", "Frames successfully processed by this worker.", self.frames),
            ("dropped_frames_total", "counter", "Decoded frames replaced before processing.", self.dropped_frames),
            ("stale_frames_total", "counter", "Frames rejected by the decoder-receipt age budget.", self.stale_frames),
            (
                "received_frames_total",
                "counter",
                "Decoded frames observed by source index, including replaced and stale frames.",
                self.received_frames,
            ),
            ("reconnects_total", "counter", "Capture disconnects triggering a new session.", self.reconnects),
            ("pending_batches", "gauge", "Current session attribute batches awaiting outcomes.", self.pending_batches),
            ("queued_crop_bytes", "gauge", "Current session attribute crop payload bytes.", self.queued_crop_bytes),
            (
                "oldest_batch_age_seconds",
                "gauge",
                "Age of the oldest pending attribute batch, extrapolated since the last sample.",
                snapshot["oldest_batch_age_s"],
            ),
            (
                "queue_sample_age_seconds",
                "gauge",
                "Seconds since the supervisor refreshed attribute queue metrics.",
                max(0, time.monotonic() - self._queue_observed_at) if self._queue_observed_at else 0,
            ),
            (
                "frame_processing_seconds_total",
                "counter",
                "Total processing time of successfully processed frames, including output writes.",
                self.processing_seconds,
            ),
            (
                "frame_processing_mean_seconds",
                "gauge",
                "Mean processing time over at most the last 300 frames.",
                self.mean_frame_ms / 1000,
            ),
        )
        lines = []
        for suffix, kind, help_text, value in samples:
            name = f"boxmot_stream_{suffix}"
            lines.extend((f"# HELP {name} {help_text}", f"# TYPE {name} {kind}", f"{name} {value}"))
        name = "boxmot_stream_attribute_events_exported_total"
        lines.extend(
            (
                f"# HELP {name} Acknowledged attribute outcome exports, including recovery replay.",
                f"# TYPE {name} counter",
            )
        )
        lines.extend(f'{name}{{status="{status}"}} {count}' for status, count in self.attribute_events.items())
        with self._latency_lock:
            for stage, window in self._latencies.items():
                name = f"boxmot_stream_{stage}_seconds"
                lines.extend(
                    (
                        f"# HELP {name} {stage.replace('_', ' ')} duration; "
                        "receipt means decoded frame receipt, not sensor exposure.",
                        f"# TYPE {name} histogram",
                    )
                )
                lines.extend(
                    f'{name}_bucket{{le="{boundary}"}} {count}'
                    for boundary, count in zip(_LATENCY_BUCKETS, window.buckets)
                )
                lines.extend(
                    (
                        f'{name}_bucket{{le="+Inf"}} {window.count}',
                        f"{name}_sum {window.total}",
                        f"{name}_count {window.count}",
                    )
                )
        if self.association is not None:
            for key, value in self.association.snapshot().items():
                if isinstance(value, (int, float)):
                    kind = "gauge" if key in ("pending", "pending_bytes") else "counter"
                    suffix = "" if kind == "gauge" else "_total"
                    name = f"boxmot_stream_association_{key}{suffix}"
                    lines.extend((f"# TYPE {name} {kind}", f"{name} {value}"))
        return ("\n".join(lines) + "\n").encode()


class HealthServer:
    """Serve read-only health without importing the separate tracking HTTP service."""

    def __init__(self, state: StreamHealth, port: int = 8080) -> None:
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                if self.path == "/live":
                    preview = getattr(state, "live_preview", None)
                    lost = getattr(state, "ownership_lost", None)
                    usable = preview is not None and not state.stopping and not (lost and lost.is_set())
                    body = preview.read() if usable else None
                    self.send_response(200 if body else 204)
                    self.send_header("Content-Type", "application/octet-stream")
                    self.send_header("Content-Length", str(len(body) if body else 0))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    if body:
                        try:
                            self.wfile.write(body)
                        except (BrokenPipeError, ConnectionResetError):
                            pass
                    return
                if self.path == "/metrics":
                    body = state.metrics()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if self.path not in ("/healthz", "/readyz", "/startupz"):
                    self.send_error(404)
                    return
                snapshot = state.snapshot()
                body = json.dumps(snapshot).encode()
                good = (
                    state.initialized
                    if self.path == "/startupz"
                    else snapshot["live" if self.path == "/healthz" else "ready"]
                )
                self.send_response(200 if good else 503)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_args: object) -> None:
                pass

        self.server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
        self.server.daemon_threads = True
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True, name="boxmot-health")
        self.thread.start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=1)
