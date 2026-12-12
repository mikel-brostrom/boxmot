"""Worker analytics reach monitor clients without adding archive database writes."""

from __future__ import annotations

import json
import math
import time
from types import SimpleNamespace

import pytest
from boxmot_platform.engine.monitoring.server import MonitorGateway
from boxmot_platform.engine.streaming.health import StreamHealth
from boxmot_platform.incidents.evaluator import IncidentEvaluator
from boxmot_platform.incidents.rules import zone_spec


class _ArchiveReader:
    """Expose only retained-status reads; analytics must come from the worker."""

    def read(self, camera: str, path: str) -> dict[str, int]:
        assert camera == "camera" and path == "/viewer/status"
        return {"frames": 0}

    def close(self) -> None:
        pass


def _analytics() -> IncidentEvaluator:
    """Observe two real positions crossing a line within an occupied region."""
    evaluator = IncidentEvaluator("camera")
    rules = [
        {**zone_spec({
            "id": "queue", "name": "Queue", "type": "occupancy",
            "polygon": [[0, 0], [1, 0], [1, 1], [0, 1]],
            "dwell_seconds": 10, "count_threshold": 2,
        }), "camera_id": "camera", "revision": 1},
        {**zone_spec({
            "id": "gate", "name": "Gate", "type": "line_crossing",
            "polygon": [[0.5, 0.2], [0.5, 0.8]], "direction": "both",
        }), "camera_id": "camera", "revision": 2},
    ]
    for frame, x in enumerate((80, 20)):
        evaluator.update([
            {"geometry_mode": "aabb", "geometry": [x - 5, 40, x + 5, 60],
             "track_id": 1, "class_id": 0, "detection_index": 0},
        ], rules, {
            "session_id": "session", "generation": 1, "width": 100, "height": 100,
            "observed_monotonic": float(frame), "captured_at_unix_s": 1700000000 + frame,
            "timestamp_s": float(frame), "frame_index": frame, "sample_id": str(frame),
        })
    return evaluator


@pytest.mark.parametrize("connected", [True, False])
def test_observed_analytics_survive_health_and_monitor_serialization(connected: bool) -> None:
    """Transport preserves measured counts and reports a disconnected worker explicitly."""
    evaluator = _analytics()
    health = StreamHealth()
    health.initialized = health.owned = True
    health.connected = connected
    health.last_frame = time.monotonic()
    health.incidents = SimpleNamespace(snapshot=lambda: {"enabled": True, "analytics": evaluator.snapshot()})
    gateway = MonitorGateway({"camera": "http://camera:8080"}, reader=_ArchiveReader())
    gateway.fetch = lambda *_args, **_kwargs: health.snapshot()
    try:
        camera = json.loads(json.dumps(gateway.read("/api/cameras"), allow_nan=False))["cameras"][0]
        assert camera["status"] == ("live" if connected else "offline")
        analytics = camera["health"]["incidents"]["analytics"]
        rules = {rule["id"]: rule for rule in analytics["rules"]}
        assert rules["queue"]["count"] == 1
        assert rules["queue"]["max_dwell_seconds"] == 1
        assert rules["gate"]["crossings_a_to_b"] == 1
        assert rules["gate"]["crossings_b_to_a"] == 0
        heatmap = analytics["heatmap"]
        assert len(heatmap["values"]) == heatmap["width"] * heatmap["height"] == 576
        assert all(math.isfinite(value) and value >= 0 for value in heatmap["values"])
        assert sum(heatmap["values"]) == pytest.approx(1.0)
        assert analytics["session_id"] == "session"
        assert camera["archive"] == {"frames": 0}
    finally:
        gateway.close()


def test_disabling_incident_processing_does_not_invent_zero_analytics() -> None:
    """Absence of the worker feature stays distinguishable from measured empty regions."""
    health = StreamHealth()
    gateway = MonitorGateway({"camera": "http://camera:8080"}, reader=_ArchiveReader())
    gateway.fetch = lambda *_args, **_kwargs: health.snapshot()
    try:
        camera = gateway.read("/api/cameras")["cameras"][0]
        assert camera["health"]["incidents"] is None
    finally:
        gateway.close()
