"""Incident evidence and rules are open while camera scope and bounds are enforced."""

from __future__ import annotations

import json
import threading
from contextlib import ExitStack
from http.client import HTTPConnection
from uuid import uuid4

import pytest
from boxmot_platform.attributes.database import ensure_schema
from boxmot_platform.engine.config.monitor import IncidentMonitorConfig
from boxmot_platform.engine.incidents.store import IncidentConflict, IncidentStore
from boxmot_platform.engine.monitoring.server import MonitorGateway, create_server
from boxmot_platform.incidents.rules import INCIDENT_TYPES, zone_spec

from boxmot.utils.config import ConfigurationError


class Reader:
    def close(self):
        pass


class Store:
    """Record scoped calls without using a database or camera worker."""

    def __init__(self):
        self.calls = []
        self.error = None
        self.closed = False
        self.event = {"id": "event-1", "camera_id": "north", "acknowledged_at": None}

    def record(self, action, camera, value=None):
        self.calls.append((action, camera, value))
        if self.error is not None:
            raise self.error

    def list_zones(self, camera):
        self.record("list_zones", camera)
        return []

    def save_zone(self, camera, body):
        self.record("save_zone", camera, body)
        return {**zone_spec(body), "camera_id": camera, "id": "zone-1", "revision": 1}

    def delete_zone(self, camera, identity, revision):
        self.record("delete_zone", camera, (identity, revision))

    def needs_review_counts(self, cameras):
        self.record("needs_review_counts", cameras)
        return {camera: 105 if camera == "north" else 0 for camera in cameras}

    def list_events(self, camera, *, state, limit, incident_type):
        self.record("list_events", camera, (state, limit, incident_type))
        return [self.event]

    def evidence(self, camera, identity):
        self.record("evidence", camera, identity)
        return b"jpeg", self.event

    def acknowledge(self, camera, identity):
        self.record("acknowledge", camera, identity)
        self.event["acknowledged_at"] = "2026-12-11T12:00:00+00:00"
        return self.event

    def close(self):
        self.closed = True


@pytest.fixture
def gateway(monkeypatch):
    from boxmot_platform.engine.incidents.ground_store import GroundIncidentStore

    monkeypatch.setattr(GroundIncidentStore, "needs_review_counts", lambda _self, _cameras: {})
    store = Store()
    instance = MonitorGateway(
        {"north": "http://north:8080"}, reader=Reader(),
        incidents=IncidentMonitorConfig(enabled=True), incident_store=store,
    )
    yield instance, store
    instance.close()
    assert store.closed


@pytest.fixture
def api(gateway, tmp_path):
    instance, store = gateway
    with ExitStack() as resources:
        server = create_server(instance, "127.0.0.1", 0, tmp_path)
        resources.callback(server.server_close)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        resources.callback(server.shutdown)

        def request(method, path, body=None, headers=None):
            selected = {"Content-Type": "application/json", **(headers or {})}
            client = HTTPConnection("127.0.0.1", server.server_port, timeout=5)
            try:
                client.request(method, path, body=body, headers=selected)
                response = client.getresponse()
                assert response.getheader("Cache-Control") == "no-store"
                return response.status, json.loads(response.read())
            finally:
                client.close()

        yield request, store


def test_status_is_available_without_credentials(api):
    request, store = api
    assert request("GET", "/api/incidents/status") == (200, {"enabled": True})
    assert store.calls == []


def test_summary_counts_configured_cameras_without_loading_events(api):
    """The summary returns the durable total independently of the inbox limit."""
    request, store = api
    assert request("GET", "/api/incidents/summary") == (
        200, {"needs_review": 105, "cameras": {"north": 105}, "groups": {}},
    )
    assert store.calls == [("needs_review_counts", ["north"], None)]


def test_summary_refreshes_camera_scope_and_keeps_zero_counts(gateway, monkeypatch):
    """Deleted cameras leave the summary and empty camera lists remain valid."""
    instance, store = gateway

    def refresh() -> None:
        instance.cameras = {"south": "http://south:8080"}

    monkeypatch.setattr(instance, "_refresh_registry", refresh)
    assert instance.incident_request("GET", "/api/incidents/summary") == {
        "needs_review": 0, "cameras": {"south": 0}, "groups": {},
    }
    assert store.calls == [("needs_review_counts", ["south"], None)]
    monkeypatch.setattr(instance, "_refresh_registry", lambda: None)
    instance.cameras = {}
    assert instance.incident_request("GET", "/api/incidents/summary") == {
        "needs_review": 0, "cameras": {}, "groups": {},
    }
    assert store.calls[-1] == ("needs_review_counts", [], None)


@pytest.mark.parametrize("state", ["open", "reviewed", "all"])
@pytest.mark.parametrize("kind", sorted(INCIDENT_TYPES))
def test_review_and_rule_filters_reach_storage(gateway, state, kind):
    """Each supported rule can be filtered at every review status."""
    instance, store = gateway
    assert instance.incident_request(
        "GET", f"/api/incidents/events?camera=north&state={state}&type={kind}",
    ) == {"events": [store.event]}
    assert store.calls == [("list_events", "north", (state, 100, kind))]


def test_create_inspect_acknowledge_and_remove_zone_without_credentials(api):
    request, store = api
    body = {
        "camera_id": "north", "name": "Loading bay", "polygon": [[0, 0], [1, 0], [1, 1]],
        "dwell_seconds": 30, "notification_sound": True,
    }
    status, created = request("POST", "/api/incidents/zones", json.dumps(body))
    assert status == 200 and created["zone"]["camera_id"] == "north"
    assert "camera_id" not in store.calls[-1][2]
    assert store.calls[-1][2]["notification_sound"] is True
    assert created["zone"]["notification_sound"] is True
    assert request("GET", "/api/incidents/zones?camera=north") == (200, {"zones": []})
    assert request("GET", "/api/incidents/events?camera=north&state=all")[0] == 200
    assert store.calls[-1] == ("list_events", "north", ("all", 100, None))
    status, detail = request("GET", "/api/incidents/events/event-1?camera=north")
    assert status == 200 and detail["event"]["image"] == "data:image/jpeg;base64,anBlZw=="
    status, acknowledged = request(
        "POST", "/api/incidents/events/event-1/ack", json.dumps({"camera_id": "north"}),
    )
    assert status == 200 and acknowledged["event"]["acknowledged_at"] is not None
    assert request(
        "POST", "/api/incidents/zones/zone-1/delete", json.dumps({"camera_id": "north", "revision": 1}),
    ) == (200, {"deleted": True})
    assert store.calls[-1] == ("delete_zone", "north", ("zone-1", 1))


def test_count_only_rule_is_available_through_http_without_alert_options(api):
    """The public rule API accepts counting without an incident threshold."""
    request, store = api
    body = {
        "camera_id": "north", "name": "Count visitors", "type": "region_count",
        "polygon": [[0, 0], [1, 0], [1, 1]],
    }
    status, created = request("POST", "/api/incidents/zones", json.dumps(body))
    assert status == 200 and created["zone"]["type"] == "region_count"
    assert created["zone"]["dwell_seconds"] == 0
    assert created["zone"]["notification_sound"] is False
    assert store.calls[-1][1] == "north"


def test_count_rules_persist_and_change_independently_for_each_camera(attribute_database):
    """The API routes matching rule IDs to their separate durable camera records."""
    ensure_schema(attribute_database)
    north, south = "north-" + uuid4().hex[:14], "south-" + uuid4().hex[:14]
    store = IncidentStore("BOXMOT_ATTRIBUTES_DATABASE_URL")
    instance = MonitorGateway(
        {north: "http://north:8080", south: "http://south:8080"}, reader=Reader(),
        incidents=IncidentMonitorConfig(enabled=True), incident_store=store,
    )
    body = {
        "id": "entrance", "name": "Count visitors", "type": "region_count",
        "polygon": [[0, 0], [1, 0], [1, 1]],
    }

    def save(camera, **changes):
        return instance.incident_request(
            "POST", "/api/incidents/zones", {**body, "camera_id": camera, **changes},
        )["zone"]

    def listed(camera):
        return instance.incident_request("GET", f"/api/incidents/zones?camera={camera}")["zones"]

    try:
        first, second = save(north), save(south)
        assert first["id"] == second["id"] == "entrance"
        assert listed(north) == [first] and listed(south) == [second]
        renamed = save(north, name="Lobby visitors", revision=first["revision"])
        assert renamed["revision"] > first["revision"]
        assert renamed["type"] == "region_count" and renamed["notification_sound"] is False
        assert listed(north) == [renamed] and listed(south) == [second]
        with pytest.raises(IncidentConflict):
            save(south, revision=renamed["revision"])
        line = save(
            south, type="line_crossing", polygon=[[0.5, 0.1], [0.5, 0.9]],
            direction="a_to_b", revision=second["revision"],
        )
        assert listed(north) == [renamed] and listed(south) == [line]
        assert line["type"] == "line_crossing" and line["direction"] == "a_to_b"
        for camera in (north, south):
            assert instance.incident_request("GET", f"/api/incidents/events?camera={camera}") == {"events": []}
        instance.incident_request(
            "POST", "/api/incidents/zones/entrance/delete", {"camera_id": north, "revision": renamed["revision"]},
        )
        assert listed(north) == [] and listed(south) == [line]
    finally:
        instance.close()
        attribute_database.execute(
            "DELETE FROM boxmot_attributes.incident_zones WHERE camera_id = ANY(%s)", ([north, south],),
        )


@pytest.mark.parametrize("kind", sorted(INCIDENT_TYPES))
def test_each_method_round_trips_rule_evidence_and_acknowledgement_through_http(api, kind):
    request, store = api
    body = {
        "camera_id": "north", "name": "Entrance", "type": kind,
        "polygon": [[0, 0], [1, 0], [1, 1]], "notification_sound": True,
        "dwell_seconds": 5 if kind in {"dwell", "occupancy"} else 0,
    }
    if kind == "line_crossing":
        body.update(polygon=[[0.5, 0.1], [0.5, 0.9]], direction="a_to_b")
    if kind == "occupancy":
        body["count_threshold"] = 4
    status, created = request("POST", "/api/incidents/zones", json.dumps(body))
    assert status == 200 and created["zone"]["type"] == kind
    assert created["zone"]["polygon"] == body["polygon"]
    store.event.update(type=kind, zone=created["zone"])
    if kind == "occupancy":
        store.event.update(count=4, count_threshold=4, track=None, tracks=[{"track_id": 7}])
    if kind == "line_crossing":
        store.event["direction"] = "a_to_b"
    assert request("GET", "/api/incidents/events?camera=north")[1]["events"] == [store.event]
    status, detail = request("GET", "/api/incidents/events/event-1?camera=north")
    assert status == 200
    assert detail["event"] == {**store.event, "image": "data:image/jpeg;base64,anBlZw=="}
    status, acknowledged = request(
        "POST", "/api/incidents/events/event-1/ack", json.dumps({"camera_id": "north"}),
    )
    assert status == 200 and acknowledged["event"]["type"] == kind
    assert acknowledged["event"]["acknowledged_at"]


@pytest.mark.parametrize("changes", [
    {"type": "unknown"},
    {"type": "line_crossing", "polygon": [[0.5, 0.1], [0.5, 0.1]]},
    {"type": "line_crossing", "polygon": [[0.5, 0.1], [0.5, 0.9]], "direction": "backwards"},
    {"type": "occupancy", "count_threshold": 0},
    {"type": "occupancy", "count_threshold": 4097},
    {"type": "occupancy", "count_threshold": True},
    {"type": "occupancy", "count_threshold": 2, "dwell_seconds": -1},
    {"type": "region_entry", "dwell_seconds": 5},
    {"type": "region_exit", "count_threshold": 2},
    {"type": "region_count", "notification_sound": True},
    {"type": "region_count", "dwell_seconds": 1},
    {"type": "region_count", "count_threshold": 2},
    {"type": "region_count", "direction": "both"},
    {"type": "dwell", "direction": "both"},
])
def test_invalid_method_rules_return_actionable_client_errors(api, changes):
    request, _store = api
    body = {
        "camera_id": "north", "name": "Entrance", "polygon": [[0, 0], [1, 0], [1, 1]],
        "dwell_seconds": 0, **changes,
    }
    status, result = request("POST", "/api/incidents/zones", json.dumps(body))
    assert status == 400 and isinstance(result["error"], str) and result["error"]


@pytest.mark.parametrize("route", (
    "/api/incidents/zones", "/api/incidents/zones?camera=", "/api/incidents/zones?camera=north&camera=south",
    "/api/incidents/events?camera=north&state=bogus", "/api/incidents/zones?camera=north&state=open",
    "/api/incidents/events/event-1?camera=north&state=open", "/api/incidents/status?camera=north",
    "/api/incidents/events?camera=north#fragment",
    "/api/incidents/events?camera=north&state=", "/api/incidents/events?camera=north&state=acknowledged",
    "/api/incidents/events?camera=north&type=", "/api/incidents/events?camera=north&type=unknown",
    "/api/incidents/events?camera=north&type=region_count",
    "/api/incidents/events?camera=north&type=dwell&type=occupancy",
    "/api/incidents/events?camera=north&state=open&state=reviewed",
    "/api/incidents/events?camera=north&limit=200",
    "/api/incidents/events?state=reviewed&type=dwell",
    "/api/incidents/zones?camera=north&type=dwell",
    "/api/incidents/summary?camera=north", "/api/incidents/summary?state=open",
    "/api/incidents/summary?type=dwell", "/api/incidents/summary?unknown=1",
    "/api/incidents/summary#fragment",
))
def test_invalid_query_never_reaches_storage(gateway, route):
    instance, store = gateway
    with pytest.raises((ValueError, KeyError)):
        instance.incident_request("GET", route)
    assert store.calls == []


@pytest.mark.parametrize("method,path,body", (
    ("GET", "/api/incidents/zones?camera=south", None),
    ("GET", "/api/incidents/events/event-1?camera=south", None),
    ("POST", "/api/incidents/zones", {"camera_id": "south"}),
    ("POST", "/api/incidents/events/event-1/ack", {"camera_id": "south"}),
))
def test_camera_scope_is_checked_before_any_store_access(gateway, method, path, body):
    instance, store = gateway
    with pytest.raises(KeyError):
        instance.incident_request(method, path, body)
    assert store.calls == []


@pytest.mark.parametrize("body,headers", (
    ("[]", {}), ("{broken", {}), ("{}", {"Content-Type": "text/plain"}),
    ("{}", {"Content-Length": str(65537)}), ("{}", {"Transfer-Encoding": "chunked"}),
))
def test_invalid_or_unbounded_body_never_reaches_storage(api, body, headers):
    request, store = api
    assert request("POST", "/api/incidents/zones", body, headers=headers)[0] == 400
    assert store.calls == []


def test_conflicts_are_distinct_from_sanitized_storage_failures(api):
    request, store = api
    store.error = IncidentConflict("Zone changed; reload before saving.")
    assert request("GET", "/api/incidents/zones?camera=north")[0] == 409
    store.error = RuntimeError("postgresql://password@private-host")
    status, response = request("GET", "/api/incidents/zones?camera=north")
    assert status == 503 and "password" not in json.dumps(response)


def test_incidents_are_disabled_without_explicit_configuration():
    instance = MonitorGateway({"north": "http://north:8080"}, reader=Reader())
    try:
        assert instance.incident_request("GET", "/api/incidents/status") == {"enabled": False}
        with pytest.raises(KeyError):
            instance.incident_request("GET", "/api/incidents/zones?camera=north")
        with pytest.raises(KeyError):
            instance.incident_request("GET", "/api/incidents/summary")
        with pytest.raises(KeyError):
            instance.incident_request("POST", "/api/incidents/zones", {"camera_id": "north"})
    finally:
        instance.close()


@pytest.mark.parametrize("enabled", ["true", 1, None])
def test_incident_monitor_config_rejects_invalid_values(enabled):
    with pytest.raises(ConfigurationError):
        IncidentMonitorConfig(enabled=enabled)
