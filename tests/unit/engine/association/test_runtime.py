"""Association supervision health and recovery without network dependencies."""

from __future__ import annotations

import threading

from boxmot_platform.engine.association import runtime
from boxmot_platform.engine.config.association import AssociationConfig


def test_waiting_and_standby_workers_are_ready_but_database_outages_are_not():
    health = runtime.AssociationHealth()
    assert not health.snapshot()["ready"]
    health.connected = health.initialized = True
    for status in ("waiting_for_calibration", "standby", "running"):
        health.status = status
        assert health.snapshot()["ready"]
    health.connected = False
    assert health.snapshot()["live"] and not health.snapshot()["ready"]
    health.stopping = True
    assert not health.snapshot()["live"]


def test_supervisor_reconnects_after_failure_then_closes_on_stop(monkeypatch):
    real_stop = threading.Event()
    instances, servers = [], []

    class Stop:
        def is_set(self):
            return real_stop.is_set()

        def set(self):
            real_stop.set()

        def wait(self, _delay):
            return real_stop.is_set()

    class Server:
        def __init__(self, health, _port):
            self.health, self.closed = health, False
            servers.append(self)

        def close(self):
            self.closed = True

    class Worker:
        def __init__(self, _config):
            self.closed = False
            instances.append(self)

        def step(self):
            if len(instances) == 1:
                raise RuntimeError("simulated database outage")
            real_stop.set()
            return {"status": "standby", "processed": 0}

        def close(self):
            self.closed = True

    monkeypatch.setattr(runtime, "HealthServer", Server)
    monkeypatch.setattr(runtime, "AssociationWorker", Worker)
    runtime.run_association(AssociationConfig(), stop_event=Stop())
    assert len(instances) == 2 and all(worker.closed for worker in instances)
    assert servers[0].closed and servers[0].health.failures == 1
    assert servers[0].health.status == "standby"
