"""Supervise a single active association owner with healthy standby replicas."""

from __future__ import annotations

import signal
import threading
import time
from typing import Any

from boxmot.utils import logger as LOGGER
from boxmot_platform.engine.association.store import AssociationWorker
from boxmot_platform.engine.streaming.health import HealthServer


class AssociationHealth:
    """Serve cached health without making probe requests depend on PostgreSQL."""

    def __init__(self) -> None:
        self.initialized = False
        self.heartbeat = time.monotonic()
        self.stopping = False
        self.connected = False
        self.status = "starting"
        self.processed = 0
        self.failures = 0

    def snapshot(self) -> dict[str, Any]:
        """Idle and standby workers are ready; a database outage is unready."""
        live = not self.stopping and time.monotonic() - self.heartbeat < 60
        return {
            "live": live,
            "ready": live and self.connected,
            "initialized": self.initialized,
            "status": self.status,
            "processed": self.processed,
            "failures": self.failures,
        }

    def metrics(self) -> bytes:
        """Expose bounded process totals without identity or credential labels."""
        values = {
            "processed_total": self.processed,
            "failures_total": self.failures,
            "ready": int(self.snapshot()["ready"]),
        }
        return ("\n".join(f"boxmot_association_{name} {value}" for name, value in values.items()) + "\n").encode()


def run_association(config: Any, stop_event: threading.Event | None = None) -> None:
    """Run until termination, reconnecting after bounded database failures.

    PostgreSQL session locks fence both leader ownership and committed state.
    A restarted process resumes persisted state and replays unacknowledged rows.
    """
    stop = stop_event or threading.Event()
    signals: dict[int, Any] = {}
    if threading.current_thread() is threading.main_thread():
        for signum in (signal.SIGINT, signal.SIGTERM):
            signals[signum] = signal.getsignal(signum)
            signal.signal(signum, lambda *_args: stop.set())
    health = AssociationHealth()
    server = HealthServer(health, config.health_port)
    worker = None
    try:
        while not stop.is_set():
            health.heartbeat = time.monotonic()
            try:
                if worker is None:
                    worker = AssociationWorker(config)
                result = worker.step()
                health.connected = health.initialized = True
                health.status = result["status"]
                health.processed += int(result.get("processed", 0))
                stop.wait(config.poll_interval_s)
            except Exception as exc:
                health.connected = False
                health.status = "database_or_processing_error"
                health.failures += 1
                LOGGER.warning(f"Association worker retrying after {type(exc).__name__}.")
                if worker is not None:
                    worker.close()
                    worker = None
                stop.wait(max(1, config.poll_interval_s))
    finally:
        health.stopping = True
        if worker is not None:
            worker.close()
        server.close()
        for signum, handler in signals.items():
            signal.signal(signum, handler)
