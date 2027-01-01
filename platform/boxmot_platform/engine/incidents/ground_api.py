"""Ground-rule management routes sharing the monitor's existing authorization boundary."""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import parse_qs, urlsplit

from boxmot_platform.engine.incidents.ground_store import GroundIncidentStore


def ground_incident_request(
    incident_store: Any, cameras: list[str], method: str, path: str, payload: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Strictly route group operations without synthetic camera identities."""
    parsed = urlsplit(path)
    params = parse_qs(parsed.query, max_num_fields=4, keep_blank_values=True)
    if any(len(values) != 1 for values in params.values()):
        raise ValueError("Repeated ground incident query parameters are not supported.")
    body = dict(payload or {})
    if method == "GET":
        allowed = {"group", "state", "type"} if parsed.path == "/api/incidents/ground-events" else {"group"}
        if set(params) - allowed:
            raise ValueError("Invalid ground incident query parameters.")
        group_id = params.get("group", [None])[0]
    else:
        if parsed.query:
            raise ValueError("Ground incident changes do not accept query parameters.")
        group_id = body.pop("group_id", None)
    if not isinstance(group_id, str) or not group_id:
        raise ValueError("Select a camera group for ground incident operations.")
    store = GroundIncidentStore(incident_store)
    if parsed.path == "/api/incidents/ground-zones":
        if method == "GET":
            return {"zones": store.list_zones(group_id, cameras)}
        if method == "POST":
            return {"zone": store.save_zone(group_id, cameras, body)}
    if method == "GET" and parsed.path == "/api/incidents/ground-analytics":
        return {"analytics": store.analytics(group_id, cameras)}
    if method == "GET" and parsed.path == "/api/incidents/ground-events":
        return {
            "events": store.list_events(
                group_id, cameras, state=params.get("state", ["open"])[0], incident_type=params.get("type", [None])[0]
            )
        }
    match = re.fullmatch(r"/api/incidents/ground-zones/([a-z0-9_-]{1,64})/delete", parsed.path)
    if method == "POST" and match:
        if set(body) != {"revision"}:
            raise ValueError("Deleting a ground rule requires its revision.")
        store.delete_zone(group_id, cameras, match[1], body["revision"])
        return {"deleted": True}
    match = re.fullmatch(r"/api/incidents/ground-events/([a-z0-9_-]{1,64})(/ack)?", parsed.path)
    if match:
        event_id, action = match.groups()
        if method == "GET" and action is None:
            return {"event": store.event(group_id, cameras, event_id)}
        if method == "POST" and action == "/ack":
            if body:
                raise ValueError("Acknowledgement accepts only group_id.")
            return {"event": store.event(group_id, cameras, event_id, acknowledge=True)}
    raise KeyError("Unknown ground incident route.")
