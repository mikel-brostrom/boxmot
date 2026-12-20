import { strict as assert } from "node:assert";
import { test } from "node:test";
import {
  dwellCondition,
  dwellDuration,
  incidentSubject,
  incidentVisitDescription,
  mergeIncidentProgress,
  parseClassIds,
  reusableRuleSettings,
  validateZonePolygon,
  zoneChange,
  zonePoint,
} from "./incidents.ts";
import type { IncidentEvent, IncidentZone, RuleType } from "./incidents.ts";

test("zone points stay normalized when the image is resized or page is scrolled", () => {
  assert.deepEqual(
    zonePoint(300, 160, { left: 100, top: 60, width: 400, height: 200 }),
    [0.5, 0.5],
  );
  assert.deepEqual(
    zonePoint(220, 720, { left: 20, top: 620, width: 800, height: 400 }),
    [0.25, 0.25],
  );
  assert.deepEqual(
    zonePoint(-1, 1000, { left: 0, top: 0, width: 320, height: 180 }),
    [0, 1],
  );
  assert.throws(() =>
    zonePoint(0, 0, { left: 0, top: 0, width: 0, height: 0 }),
  );
});

test("visit text distinguishes live observations, ended visits and missing or stale tracking", () => {
  const event = {
    id: "visit",
    camera_id: "north",
    class_id: 0,
    track_id: 42,
    track: { class_name: "person" },
    dwell_seconds: 3,
    visit_dwell_seconds: 20,
    visit_last_seen_at_unix_s: 100,
    visit_status: "active",
  } as IncidentEvent;
  assert.equal(
    incidentVisitDescription(event, 100),
    "Person #42 has been in the region for 20s.",
  );
  assert.equal(
    incidentVisitDescription(event, 110),
    "Person #42 has been in the region for 20s.",
  );
  assert.equal(
    incidentVisitDescription(event, 116),
    "Person #42 last observed in the region for 20s.",
  );
  assert.equal(
    incidentVisitDescription({ ...event, visit_status: "ended" }, 1000),
    "Person #42 was in the region for 20s.",
  );
  assert.equal(
    incidentVisitDescription({ ...event, visit_status: "interrupted" }, 1000),
    "Person #42 observed in the region for 20s (tracking interrupted).",
  );
  assert.equal(
    incidentVisitDescription({ ...event, visit_status: "completed" }, 1000),
    "Person #42 observed in the region for 20s (recording finished).",
  );
  for (const partial of [
    { visit_dwell_seconds: undefined },
    { visit_dwell_seconds: null },
    { visit_last_seen_at_unix_s: undefined },
    { visit_status: undefined },
  ]) {
    assert.equal(
      incidentVisitDescription({ ...event, ...partial }, 100),
      "Person #42 · 3s at alert.",
    );
  }
});

test("completed recording visits keep their final duration through late progress polls", () => {
  const event = {
    id: "visit",
    camera_id: "recording",
    type: "occupancy",
    count_threshold: 2,
    visit_dwell_seconds: 12,
    visit_last_seen_at_unix_s: 100,
    visit_status: "completed",
  } as IncidentEvent;
  assert.equal(
    incidentVisitDescription(event, 1000),
    "Count at or above 2 observed for 12s (recording finished).",
  );
  const merged = mergeIncidentProgress(event, {
    ...event,
    visit_status: "active",
    visit_dwell_seconds: 13,
  });
  assert.equal(merged.visit_status, "completed");
  assert.equal(merged.visit_dwell_seconds, 12);
});

test("visit progress merge preserves trigger evidence and acknowledgment through out-of-order polls", () => {
  const original = {
    id: "visit",
    camera_id: "north",
    dwell_seconds: 3,
    image: "original-trigger.jpeg",
    zone: { name: "Original region" },
    acknowledged_at: "2026-12-11T00:00:00Z",
    visit_dwell_seconds: 20,
    visit_last_seen_at_unix_s: 100,
    visit_status: "active",
  } as IncidentEvent;
  const update = {
    ...original,
    dwell_seconds: 35,
    image: "changed.jpeg",
    zone: { ...original.zone, name: "Edited region" },
    acknowledged_at: null,
    visit_dwell_seconds: 35,
    visit_last_seen_at_unix_s: 115,
  };
  const progressed = mergeIncidentProgress(original, update);
  assert.equal(progressed.visit_dwell_seconds, 35);
  assert.equal(progressed.dwell_seconds, 3);
  assert.equal(progressed.image, original.image);
  assert.equal(progressed.zone, original.zone);
  assert.equal(progressed.acknowledged_at, original.acknowledged_at);
  assert.deepEqual(mergeIncidentProgress(progressed, original), progressed);
  const ended = mergeIncidentProgress(progressed, {
    ...update,
    visit_status: "ended",
  });
  assert.equal(ended.visit_status, "ended");
  assert.deepEqual(mergeIncidentProgress(ended, update), ended);
  assert.deepEqual(
    mergeIncidentProgress(ended, {
      ...update,
      visit_dwell_seconds: 45,
      visit_last_seen_at_unix_s: 125,
    }),
    ended,
  );
  assert.equal(
    mergeIncidentProgress(original, { ...update, camera_id: "other" }),
    original,
  );
});

test("visit elapsed time orders updates across wall-clock corrections and terminal state freezes", () => {
  const original = {
    id: "visit",
    camera_id: "north",
    dwell_seconds: 3,
    acknowledged_at: null,
    visit_dwell_seconds: 20,
    visit_last_seen_at_unix_s: 100,
    visit_status: "active",
  } as IncidentEvent;
  const progressed = mergeIncidentProgress(original, {
    ...original,
    visit_dwell_seconds: 35,
    visit_last_seen_at_unix_s: 90,
  });
  assert.equal(progressed.visit_dwell_seconds, 35);
  assert.equal(progressed.visit_last_seen_at_unix_s, 90);
  assert.deepEqual(
    mergeIncidentProgress(progressed, {
      ...original,
      visit_last_seen_at_unix_s: 110,
    }),
    progressed,
  );
  const ended = mergeIncidentProgress(progressed, {
    ...progressed,
    visit_last_seen_at_unix_s: 80,
    visit_status: "ended",
  });
  assert.equal(ended.visit_status, "ended");
  assert.equal(ended.visit_last_seen_at_unix_s, 80);
  assert.deepEqual(
    mergeIncidentProgress(ended, {
      ...progressed,
      visit_dwell_seconds: 45,
      visit_last_seen_at_unix_s: 120,
    }),
    ended,
  );
  assert.deepEqual(
    mergeIncidentProgress(ended, {
      ...ended,
      visit_dwell_seconds: 45,
      visit_last_seen_at_unix_s: 120,
    }),
    ended,
  );
});

test("class filters reject blanks, fractions and negative IDs and deduplicate", () => {
  assert.deepEqual(parseClassIds("0, 2, 0"), [0, 2]);
  for (const value of [
    "",
    "0,",
    "-1",
    "1.5",
    "person",
    "0,,2",
    "100001",
    Array.from({ length: 33 }, (_, i) => i).join(","),
  ])
    assert.throws(() => parseClassIds(value));
});

test("zone validation requires bounded points surrounding a nonzero area", () => {
  validateZonePolygon([
    [0, 0],
    [1, 0],
    [1, 1],
    [0, 1],
  ]);
  assert.throws(() =>
    validateZonePolygon([
      [0, 0],
      [1, 1],
    ]),
  );
  assert.throws(() =>
    validateZonePolygon([
      [0, 0],
      [0.5, 0.5],
      [1, 1],
    ]),
  );
  assert.throws(() =>
    validateZonePolygon([
      [0, 0],
      [1.1, 0],
      [1, 1],
    ]),
  );
});

test("enabling a saved zone carries its revision and original rule", () => {
  const zone = {
    id: "zone-1",
    camera_id: "north-gate",
    name: "Loading area",
    polygon: [
      [0, 0],
      [1, 0],
      [1, 1],
    ] as [number, number][],
    dwell_seconds: 120,
    class_ids: [0],
    enabled: false,
    notification_sound: true,
    revision: 3,
  };
  assert.deepEqual(zoneChange(zone, true), { ...zone, enabled: true });
  assert.equal(zone.enabled, false);
});

test("notification text explains elapsed duration, class conditions and captured labels", () => {
  assert.equal(dwellDuration(125.9), "2m 05s");
  assert.equal(dwellDuration(59.99), "59s");
  assert.equal(dwellDuration(3660), "1h 01m");
  assert.equal(
    dwellCondition([0], 120),
    "Notify when a person stays for at least 2 minutes.",
  );
  assert.equal(
    dwellCondition([2], 1),
    "Notify when an object in class 2 stays for at least 1 second.",
  );
  assert.equal(
    dwellCondition([2, 7], 1.5),
    "Notify when an object in classes 2, 7 stays for at least 1.5 seconds.",
  );
  const event = {
    class_id: 0,
    track_id: 42,
    track: { class_name: "person" },
  } as IncidentEvent;
  assert.equal(incidentSubject(event), "Person #42");
  assert.equal(
    incidentSubject({ ...event, track: { ...event.track, class_name: "" } }),
    "Class 0 #42",
  );
});

test("all incident methods have distinct titles, conditions and captured summaries", async () => {
  const { incidentTitle, incidentCondition, directionLabel, incidentTracks } =
    await import("./incidents.ts");
  const base = {
    type: "dwell",
    zone_name: "Entrance",
    track_id: 7,
    class_id: 0,
    track: { class_name: "person", track_id: 7 },
    dwell_seconds: 3,
    zone: { type: "dwell", class_ids: [0], dwell_seconds: 3 },
  } as IncidentEvent;
  assert.equal(incidentTitle(base), "Dwell alert — Entrance");
  for (const [type, title, summary] of [
    ["region_entry", "Region entry", "Person #7 entered the region."],
    ["region_exit", "Region exit", "Person #7 left the region."],
    ["line_crossing", "Line crossing", "Person #7 crossed the line A → B."],
  ] as const) {
    const event = { ...base, type, direction: "a_to_b" as const };
    assert.equal(incidentTitle(event), `${title} — Entrance`);
    assert.equal(incidentVisitDescription(event, 100), summary);
    assert.deepEqual(incidentTracks(event), [base.track]);
  }
  assert.equal(directionLabel("both"), "in either direction");
  assert.equal(directionLabel("b_to_a"), "B → A");
  assert.equal(
    incidentCondition(base.zone),
    "Notify when a person stays for at least 3 seconds.",
  );
  assert.equal(
    incidentCondition({ ...base.zone, type: "region_entry" }),
    "Notify when a person enters the region.",
  );
  assert.equal(
    incidentCondition({ ...base.zone, type: "region_exit" }),
    "Notify when a person leaves the region.",
  );
  assert.equal(
    incidentCondition({
      ...base.zone,
      type: "line_crossing",
      direction: "b_to_a",
    }),
    "Notify when a person crosses B → A.",
  );
  const zone = {
    ...base.zone,
    type: "occupancy" as const,
    count_threshold: 5,
    dwell_seconds: 0,
    class_ids: [0, 2],
  };
  assert.equal(
    incidentCondition(zone),
    "Notify when at least 5 objects (classes 0, 2) occupy the region.",
  );
  assert.equal(
    incidentCondition({ ...zone, dwell_seconds: 60 }),
    "Notify when at least 5 objects (classes 0, 2) occupy the region for 60 seconds.",
  );
  assert.equal(
    incidentCondition({ ...zone, dwell_seconds: 0.5 }),
    "Notify when at least 5 objects (classes 0, 2) occupy the region for 0.5 seconds.",
  );
  const occupancy = {
    ...base,
    type: "occupancy" as const,
    zone,
    count: 6,
    count_threshold: 5,
    track: null,
    track_id: null,
    class_id: null,
    tracks: [base.track!],
  };
  assert.equal(incidentTitle(occupancy), "Occupancy alert — Entrance");
  assert.equal(incidentSubject(occupancy), "6 objects");
  assert.deepEqual(incidentTracks(occupancy), [base.track]);
  assert.equal(
    incidentVisitDescription(occupancy, 100),
    "6 objects in the region at alert · threshold 5.",
  );
  const active = {
    ...occupancy,
    visit_status: "active" as const,
    visit_dwell_seconds: 20,
    visit_last_seen_at_unix_s: 100,
  };
  assert.equal(
    incidentVisitDescription(active, 100),
    "Observed count has stayed at or above 5 for 20s.",
  );
  assert.equal(
    incidentVisitDescription(active, 116),
    "Count at or above 5 last observed for 20s.",
  );
  assert.match(
    incidentVisitDescription({ ...active, visit_status: "ended" }, 100),
    /Observed count stayed at or above 5 for 20s, then fell below/,
  );
  assert.match(
    incidentVisitDescription({ ...active, visit_status: "interrupted" }, 100),
    /observed for 20s \(tracking interrupted\)/,
  );
  assert.deepEqual(incidentTracks({ ...occupancy, tracks: [] }), []);
  assert.deepEqual(incidentTracks({ ...base, track: null }), []);
});

test("line drawings require exactly two distinct bounded endpoints and label signed sides", async () => {
  const { validateIncidentGeometry, lineSideLabels } =
    await import("./incidents.ts");
  const points: [number, number][] = [
    [0.2, 0.5],
    [0.8, 0.5],
  ];
  validateIncidentGeometry(points, "line_crossing");
  for (const invalid of [
    [],
    [[0, 0]],
    [
      [0, 0],
      [1, 0],
      [1, 1],
    ],
    [
      [0, 0],
      [0, 0],
    ],
    [
      [0, 0],
      [1.01, 1],
    ],
    [
      [0, 0],
      [NaN, 1],
    ],
  ] as [number, number][][])
    assert.throws(() => validateIncidentGeometry(invalid, "line_crossing"));
  for (const type of [
    "region_count",
    "dwell",
    "region_entry",
    "region_exit",
    "occupancy",
  ] as const) {
    validateIncidentGeometry(
      [
        [0, 0],
        [1, 0],
        [1, 1],
      ],
      type,
    );
    assert.throws(() => validateIncidentGeometry(points, type));
  }
  assert.throws(() =>
    validateIncidentGeometry(
      [
        [0, 0],
        [1e-8, 0],
      ],
      "line_crossing",
    ),
  );
  validateIncidentGeometry(
    [
      [0, 0],
      [2e-8, 0],
    ],
    "line_crossing",
  );
  const [a, b] = lineSideLabels(points, 800, 450);
  assert.equal(a.label, "A");
  assert.equal(b.label, "B");
  assert.ok(a.y < 225 && b.y > 225);
  assert.equal(a.x, b.x);
  assert.deepEqual(lineSideLabels([[0, 0]], 800, 450), []);
  assert.deepEqual(
    lineSideLabels(
      [
        [0, 0],
        [0, 0],
      ],
      800,
      450,
    ),
    [],
  );
  const reverse = lineSideLabels([...points].reverse(), 800, 450);
  assert.ok(reverse[0].y > 225 && reverse[1].y < 225);
});

test("saved rule updates preserve each method's parameters and revision", () => {
  const base = {
    id: "rule",
    camera_id: "north",
    name: "Queue",
    polygon: [
      [0, 0],
      [1, 0],
      [1, 1],
    ] as [number, number][],
    dwell_seconds: 2,
    class_ids: [0],
    enabled: true,
    notification_sound: false,
    revision: 3,
  };
  for (const type of [
    "region_count",
    "dwell",
    "region_entry",
    "region_exit",
    "line_crossing",
    "occupancy",
  ] as const) {
    const zone = {
      ...base,
      type,
      ...(type === "line_crossing" ? { direction: "b_to_a" as const } : {}),
      ...(type === "occupancy" ? { count_threshold: 7 } : {}),
    };
    assert.deepEqual(zoneChange(zone, false), { ...zone, enabled: false });
    assert.equal(zone.enabled, true);
  }
});

test("counting has its own rule label and condition, never an incident type", async () => {
  const { incidentTypes, ruleTypes, ruleDescriptions, incidentCondition } =
    await import("./incidents.ts");
  assert.equal(ruleTypes.region_count, "Region counting");
  assert.match(ruleDescriptions.region_count, /No alerts/);
  assert.ok(!("region_count" in incidentTypes));
  assert.equal(
    incidentCondition({
      type: "region_count",
      class_ids: [0, 2],
      dwell_seconds: 0,
    }),
    "Count objects (classes 0, 2) inside the region, including entries and exits. No alerts.",
  );
});

for (const type of [
  "region_count",
  "line_crossing",
  "occupancy",
  "dwell",
  "region_entry",
  "region_exit",
] as RuleType[]) {
  test(`reusing ${type} copies settings without camera identity or geometry`, () => {
    const source: IncidentZone = {
      id: "source-rule",
      camera_id: "north",
      revision: 42,
      name: "Entrance",
      type,
      polygon: [
        [0, 0],
        [1, 0],
        [1, 1],
      ],
      dwell_seconds: type === "dwell" ? 60 : type === "occupancy" ? 5 : 0,
      class_ids: [0, 2],
      notification_sound: type !== "region_count",
      enabled: false,
      ...(type === "line_crossing" ? { direction: "b_to_a" as const } : {}),
      ...(type === "occupancy" ? { count_threshold: 12 } : {}),
    };
    const result = reusableRuleSettings(source);
    assert.deepEqual(result, {
      name: source.name,
      type,
      dwell_seconds: source.dwell_seconds,
      class_ids: [0, 2],
      notification_sound: type !== "region_count",
      enabled: false,
      ...(type === "line_crossing" ? { direction: "b_to_a" } : {}),
      ...(type === "occupancy" ? { count_threshold: 12 } : {}),
    });
    for (const field of ["id", "camera_id", "revision", "polygon"])
      assert.equal(field in result, false);
    result.class_ids.push(7);
    assert.deepEqual(source.class_ids, [0, 2]);
    assert.deepEqual(source.polygon, [
      [0, 0],
      [1, 0],
      [1, 1],
    ]);
  });
}
