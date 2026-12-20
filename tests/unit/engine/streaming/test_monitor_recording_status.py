"""Recording work state outlives ephemeral workers and belongs to one generation."""

import time
from types import SimpleNamespace

import pytest
from boxmot_platform.engine.monitoring.server import MonitorGateway


@pytest.fixture
def recording_gateway():
    record = {
        "id": "recorded", "name": "Recording", "location": "", "enabled": True,
        "revision": 2, "processing_generation": 2, "source_type": "recording", "recording_id": "a" * 32,
        "status": {"phase": "queued", "processing_generation": 2, "queue_position": 3, "observed_revision": 2},
    }
    results = {"runs": [{"state": "completed", "settings": {"processing_generation": 1}}]}
    gateway = MonitorGateway(
        {"recorded": "http://recorded:8080"},
        reader=SimpleNamespace(read=lambda *_: {"frames": 5}, close=lambda: None),
        recording_results=SimpleNamespace(list=lambda *_: results, close=lambda: None),
    )
    gateway._camera_records = {"recorded": record}
    gateway.fetch = lambda *_: pytest.fail("Inactive recordings must not contact a worker")
    try:
        yield gateway, record, results
    finally:
        gateway.close()


def test_new_generation_is_queued_even_with_completed_prior_results(recording_gateway):
    gateway, _, _ = recording_gateway
    result = gateway._status("recorded")
    assert result["status"] == "queued"
    assert result["processing_generation"] == 2
    assert result["provisioning"]["queue_position"] == 3
    assert result["health"] is None
    assert result["archive"] == {"frames": 5}


@pytest.mark.parametrize(
    "state,expected", [("completed", "completed"), ("failed", "failed"), ("interrupted", "failed")],
)
def test_current_durable_run_resolves_terminal_state_before_controller_catches_up(recording_gateway, state, expected):
    gateway, _, results = recording_gateway
    results["runs"].insert(0, {"state": state, "settings": {"processing_generation": 2}})
    assert gateway._status("recorded")["status"] == expected


def test_completed_run_wins_over_newer_interrupted_duplicate_of_same_generation(recording_gateway):
    gateway, _, results = recording_gateway
    results["runs"] = [
        {"state": "interrupted", "settings": {"processing_generation": 2}},
        {"state": "completed", "settings": {"processing_generation": 2}},
    ]
    assert gateway._status("recorded")["status"] == "completed"


def test_worker_failure_overrides_a_processing_run_awaiting_lease_expiry(recording_gateway):
    gateway, record, results = recording_gateway
    record["status"]["phase"] = "failed"
    results["runs"] = [{"state": "processing", "settings": {"processing_generation": 2}}]
    assert gateway._status("recorded")["status"] == "failed"


def test_missing_generation_matches_only_the_initial_request(recording_gateway):
    gateway, record, results = recording_gateway
    results["runs"] = [{"state": "completed", "settings": {}}]
    assert gateway._status("recorded")["status"] == "queued"
    record["processing_generation"] = 0
    assert gateway._status("recorded")["status"] == "completed"


@pytest.mark.parametrize("phase", ["queued", "completed", "failed", "error", "disabled", "stopping"])
def test_provisioning_fallback_survives_storage_outage_without_upstream_probe(recording_gateway, phase):
    gateway, record, _ = recording_gateway
    record["status"]["phase"] = phase

    def unavailable(*_):
        raise RuntimeError("postgresql://password@private-db")

    gateway._recording_results.list = unavailable
    result = gateway._status("recorded")
    assert result["status"] == phase
    assert "password" not in str(result)


def test_new_generation_replaces_cached_completion_before_async_refresh(recording_gateway):
    gateway, record, _ = recording_gateway
    gateway._status_cache["recorded"] = (time.monotonic(), {
        "id": "recorded", "status": "completed", "processing_generation": 1, "health": None, "archive": None,
    })
    assert gateway._live_status("recorded")["status"] == "queued"
    record["enabled"] = False
    record["status"]["phase"] = "disabled"
    assert gateway._live_status("recorded")["status"] == "disabled"


def test_generation_change_during_result_lookup_cannot_relabel_an_old_completion(recording_gateway):
    gateway, record, _ = recording_gateway

    def completed(*_):
        gateway._camera_records["recorded"] = {
            **record, "processing_generation": 3,
            "status": {**record["status"], "processing_generation": 3},
        }
        return {"runs": [{"state": "completed", "settings": {"processing_generation": 2}}]}

    gateway._recording_results.list = completed
    result = gateway._status("recorded")
    assert result["status"] == "completed" and result["processing_generation"] == 2
    gateway._status_cache["recorded"] = (time.monotonic(), result)
    assert gateway._live_status("recorded")["status"] == "queued"


def test_current_completed_run_remains_visible_after_disabling_recording(recording_gateway):
    gateway, record, results = recording_gateway
    record["enabled"] = False
    results["runs"] = [{"state": "completed", "settings": {"processing_generation": 2}}]
    assert gateway._status("recorded")["status"] == "completed"


def test_processing_run_keeps_worker_health_for_telemetry(recording_gateway):
    gateway, _, results = recording_gateway
    results["runs"] = [{"state": "processing", "settings": {"processing_generation": 2}}]
    gateway.fetch = lambda *_: {"ready": True, "initialized": True, "connected": True}
    result = gateway._status("recorded")
    assert result["status"] == "processing"
    assert result["health"]["ready"] is True
