import assert from "node:assert/strict";
import test from "node:test";
import {
  groundIncidentDescription,
  groundIncidentTitle,
  mergeGroundIncident,
} from "./groundIncidents.ts";
import type { GroundIncident } from "./groundIncidents";
import { IncidentDeliveries } from "./notifications.ts";

const event = {
  id: "visit",
  group_id: "site",
  type: "dwell",
  global_id: "abcdef1234",
  zone: { name: "Entrance", notification_sound: true },
  support_point: [1, 2],
  dwell_seconds: 3,
  visit_dwell_seconds: 10,
  visit_last_seen_at_unix_s: 20,
  visit_status: "active",
  acknowledged_at: null,
} as GroundIncident;

test("ground alerts use the shared global label and observed durations", () => {
  assert.match(groundIncidentTitle(event), /Entrance/);
  assert.equal(
    groundIncidentDescription(event),
    "Person Gabcdef12 in the region: 10s observed.",
  );
  assert.match(
    groundIncidentDescription({ ...event, visit_status: "interrupted" }),
    /tracking interrupted/,
  );
  assert.equal(
    groundIncidentDescription({ ...event, type: "region_entry" }),
    "Person Gabcdef12 entered the region.",
  );
});

test("visit updates preserve immutable evidence and cannot roll back duration or revive ended visits", () => {
  const updated = {
    ...event,
    support_point: [9, 9],
    visit_dwell_seconds: 12,
    visit_last_seen_at_unix_s: 22,
  } as GroundIncident;
  const merged = mergeGroundIncident(event, updated);
  assert.deepEqual(merged.support_point, [1, 2]);
  assert.equal(merged.visit_dwell_seconds, 12);
  assert.equal(mergeGroundIncident(merged, event).visit_dwell_seconds, 12);
  assert.equal(
    mergeGroundIncident({ ...merged, visit_status: "ended" }, updated)
      .visit_status,
    "ended",
  );
  assert.equal(
    mergeGroundIncident(event, { ...updated, group_id: "other" }),
    event,
  );
  assert.equal(
    mergeGroundIncident(event, { ...updated, acknowledged_at: "reviewed" })
      .acknowledged_at,
    "reviewed",
  );
});

test("group notifications are silent initially and deduplicate later global events", () => {
  const deliveries = new IncidentDeliveries();
  assert.deepEqual(deliveries.receive("site", [event]), []);
  const next = { ...event, id: "next" };
  assert.deepEqual(deliveries.receive("site", [next, event]), [next]);
  assert.deepEqual(deliveries.receive("site", [next, event]), []);
  assert.deepEqual(deliveries.receive("other-site", [next]), []);
  deliveries.retain(new Set(["other-site"]));
  assert.deepEqual(deliveries.receive("site", [next]), []);
});
