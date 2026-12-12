import assert from "node:assert/strict";
import test from "node:test";
import type { IncidentEvent } from "./incidents.ts";
import { alertsReducer, IncidentDeliveries } from "./notifications.ts";

function event(id: string, acknowledged = false): IncidentEvent {
  return {
    id,
    acknowledged_at: acknowledged ? "2026-12-11T00:00:00Z" : null,
  } as IncidentEvent;
}

test("initial history is silent; new visits deliver once, acknowledged visits stay silent", () => {
  const deliveries = new IncidentDeliveries();
  assert.deepEqual(deliveries.receive("north", [event("historic")]), []);
  assert.deepEqual(
    deliveries
      .receive("north", [event("new"), event("ack", true), event("historic")])
      .map((item) => item.id),
    ["new"],
  );
  assert.deepEqual(
    deliveries.receive("north", [event("new"), event("historic")]),
    [],
  );
  assert.deepEqual(
    deliveries.receive("north", [event("ack"), event("new", true)]),
    [],
  );
});

test("displayed visits refresh without redelivery, duplicate notifications or changed trigger evidence", () => {
  const deliveries = new IncidentDeliveries();
  deliveries.receive("north", []);
  const original = {
    ...event("visit"),
    camera_id: "north",
    dwell_seconds: 3,
    visit_dwell_seconds: 3,
    visit_last_seen_at_unix_s: 100,
    visit_status: "active" as const,
  };
  const alert = { event: original, cameraName: "North camera" };
  const initial = alertsReducer(
    { items: [], more: false },
    {
      type: "receive",
      fresh: [alert],
      latest: [alert],
    },
  );
  assert.equal(deliveries.receive("north", [original]).length, 1);
  const updated = {
    ...original,
    visit_dwell_seconds: 20,
    visit_last_seen_at_unix_s: 117,
  };
  const fresh = deliveries.receive("north", [updated]);
  assert.deepEqual(fresh, []);
  const progressed = alertsReducer(initial, {
    type: "receive",
    fresh: [],
    latest: [{ ...alert, event: updated }],
  });
  assert.equal(progressed.items.length, 1);
  assert.equal(progressed.items[0].event.visit_dwell_seconds, 20);
  assert.equal(progressed.items[0].event.dwell_seconds, 3);
  const ended = alertsReducer(progressed, {
    type: "receive",
    fresh: [],
    latest: [{ ...alert, event: { ...updated, visit_status: "ended" } }],
  });
  assert.equal(ended.items[0].event.visit_status, "ended");
  const dismissed = alertsReducer(ended, {
    type: "remove",
    key: "north/visit",
  });
  assert.equal(
    alertsReducer(dismissed, { type: "receive", fresh: [], latest: [alert] })
      .items.length,
    0,
  );
  const acknowledged = alertsReducer(progressed, {
    type: "receive",
    fresh: [],
    latest: [
      {
        ...alert,
        event: { ...updated, acknowledged_at: "2026-12-11T00:00:00Z" },
      },
    ],
  });
  assert.equal(acknowledged.items.length, 0);
});

test("bursts retain three notifications and keep overflow available after dismissal", () => {
  const alerts = Array.from({ length: 5 }, (_, index) => ({
    event: { ...event(`visit-${index}`), camera_id: "north" },
    cameraName: "North camera",
  }));
  const state = alertsReducer(
    { items: [], more: false },
    { type: "receive", fresh: alerts, latest: alerts },
  );
  assert.deepEqual(
    state.items.map(({ event }) => event.id),
    ["visit-2", "visit-3", "visit-4"],
  );
  assert.equal(state.more, true);
  const dismissed = alertsReducer(state, {
    type: "remove",
    key: "north/visit-4",
  });
  const refreshed = alertsReducer(dismissed, {
    type: "receive",
    fresh: [],
    latest: alerts,
  });
  assert.deepEqual(
    refreshed.items.map(({ event }) => event.id),
    ["visit-2", "visit-3"],
  );
  assert.equal(refreshed.more, true);
  assert.equal(alertsReducer(refreshed, { type: "clearMore" }).more, false);
});

test("camera scope changes retain included history and silently baseline newly included cameras", () => {
  const deliveries = new IncidentDeliveries();
  deliveries.receive("north", []);
  deliveries.receive("south", []);
  deliveries.retain(new Set(["north"]));
  assert.equal(deliveries.receive("north", [event("north-new")]).length, 1);
  assert.deepEqual(deliveries.receive("south", [event("outside-scope")]), []);
  assert.equal(
    deliveries.receive("south", [event("south-new"), event("outside-scope")])
      .length,
    1,
  );
});

test("bounded recent history avoids repeating current events during long sessions", () => {
  const deliveries = new IncidentDeliveries();
  deliveries.receive("north", []);
  for (let batch = 0; batch < 10; batch++) {
    const events = Array.from({ length: 100 }, (_, index) =>
      event(`${batch}-${index}`),
    );
    assert.equal(deliveries.receive("north", events).length, 100);
    assert.deepEqual(deliveries.receive("north", events), []);
  }
});
