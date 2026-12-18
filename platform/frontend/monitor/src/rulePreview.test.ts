import assert from "node:assert/strict";
import test from "node:test";
import type { Frame, Track } from "./domain.ts";
import type { IncidentZone, RuleType, ZonePoint } from "./incidents.ts";
import { ruleFrameCount } from "./rulePreview.ts";

const zone = (overrides: Partial<IncidentZone> = {}): IncidentZone => ({
  id: "entrance",
  camera_id: "north",
  name: "Entrance",
  type: "region_count",
  polygon: [
    [0.25, 0.25],
    [0.75, 0.25],
    [0.75, 0.75],
    [0.25, 0.75],
  ],
  dwell_seconds: 3,
  class_ids: [0],
  enabled: true,
  notification_sound: false,
  revision: 1,
  ...overrides,
});

const track = (
  id: number,
  x = 50,
  y = 50,
  overrides: Partial<Track> = {},
): Track => ({
  track_id: id,
  class_id: 0,
  geometry_mode: "aabb",
  geometry: [x - 5, y - 5, x + 5, y + 5],
  detection_index: id,
  score: 0.9,
  attributes: null,
  ...overrides,
});

const frame = (tracks: Track[], overrides: Partial<Frame> = {}): Frame => ({
  id: "frame",
  camera_id: "north",
  session_id: "run",
  generation: 1,
  frame_index: 0,
  sample_id: "sample",
  timestamp_s: 0,
  captured_at_unix_s: 1_700_000_000,
  timestamp_source: "recording_media",
  width: 100,
  height: 100,
  image: "/frame.png",
  tracks,
  ...overrides,
});

test("counts the centroid rather than full-box containment or any box overlap", () => {
  assert.equal(
    ruleFrameCount(
      zone(),
      frame([
        track(0, 50, 50, { geometry: [-20, -20, 120, 120] }),
        track(1, 0, 0, { geometry: [0, 30, 40, 60] }),
        track(2, 60, 60),
        track(3, 90, 90),
      ]),
    ),
    2,
  );
});

test("polygon edges and corners count as inside, while points beyond the boundary do not", () => {
  const boundary: ZonePoint[] = [
    [25, 25],
    [75, 25],
    [75, 75],
    [25, 75],
    [50, 25],
    [75, 50],
    [50, 75],
    [25, 50],
  ];
  const rows = boundary.map(([x, y], index) => track(index, x, y));
  rows.push(track(20, 24.9, 50), track(21, 75.1, 50), track(22, 50, 75.1));
  assert.equal(ruleFrameCount(zone(), frame(rows)), boundary.length);
});

test("concave polygons and either winding order have the same membership", () => {
  const polygon: ZonePoint[] = [
    [0.1, 0.1],
    [0.9, 0.1],
    [0.9, 0.4],
    [0.4, 0.4],
    [0.4, 0.9],
    [0.1, 0.9],
  ];
  const rows = frame([
    track(0, 20, 70),
    track(1, 70, 20),
    track(2, 70, 70),
    track(3, 40, 40),
  ]);
  assert.equal(ruleFrameCount(zone({ polygon }), rows), 3);
  assert.equal(
    ruleFrameCount(zone({ polygon: [...polygon].reverse() }), rows),
    3,
  );
});

test("normalization follows frame dimensions and rotated boxes use their center", () => {
  const rows = [
    track(0, 100, 50),
    track(1, 180, 50),
    track(2, 0, 0, {
      geometry_mode: "obb",
      geometry: [50, 25, 200, 80, Math.PI / 3],
    }),
  ];
  assert.equal(
    ruleFrameCount(zone(), frame(rows, { width: 200, height: 100 })),
    2,
  );
  const doubled = rows.map((row) => ({
    ...row,
    geometry: row.geometry.map((value, index) =>
      index < 4 ? value * 2 : value,
    ),
  }));
  assert.equal(
    ruleFrameCount(zone(), frame(doubled, { width: 400, height: 200 })),
    2,
  );
});

test("only observed detections count; missing detection indices have no permissive default", () => {
  const invalid = [undefined, -1, 0.5, NaN, Infinity, "0", true];
  const rows = invalid.map((detection_index, index) =>
    track(index, 50, 50, {
      detection_index: detection_index as number | undefined,
    }),
  );
  rows.push(track(100, 50, 50, { detection_index: 0 }));
  assert.equal(ruleFrameCount(zone(), frame(rows)), 1);
});

test("class selection excludes unselected or invalid classes and invalid identities", () => {
  const rows = [
    track(0),
    track(1, 50, 50, { class_id: 2 }),
    track(2, 50, 50, { class_id: 3 }),
  ];
  for (const invalid of [-1, 0.5, NaN, Infinity, "0", true])
    rows.push(track(rows.length, 50, 50, { class_id: invalid as number }));
  for (const invalid of [0.5, NaN, Infinity, "99", true])
    rows.push(track(invalid as number, 50, 50, { detection_index: 0 }));
  assert.equal(ruleFrameCount(zone({ class_ids: [0, 2] }), frame(rows)), 2);
});

test("deduplication keeps the first valid observation even when outside or a different class", () => {
  const rows = [
    track(1, 90, 90),
    track(1),
    track(2, 50, 50, { class_id: 3 }),
    track(2),
    track(3, 50, 50, { detection_index: -1 }),
    track(3),
    track(3),
    track(4, 50, 50, { geometry: [0, 0, 0, 0] }),
    track(4),
  ];
  assert.equal(ruleFrameCount(zone(), frame(rows)), 2);
});

test("invalid, degenerate and unsupported geometries do not establish presence", () => {
  const invalid: Partial<Track>[] = [
    { geometry: [] },
    { geometry: [45, 45, 55] },
    { geometry: [50, 45, 50, 55] },
    { geometry: [55, 45, 45, 55] },
    { geometry: [45, 55, 55, 45] },
    { geometry: [45, 45, NaN, 55] },
    { geometry: [45, 45, Infinity, 55] },
    { geometry_mode: "mask" },
    { geometry_mode: "obb", geometry: [50, 50, 0, 10, 0] },
    { geometry_mode: "obb", geometry: [50, 50, 10, -1, 0] },
    { geometry_mode: "obb", geometry: [50, 50, 10, 10, NaN] },
    { geometry_mode: "obb", geometry: [50, 50, 10, 10] },
  ];
  const rows = invalid.map((overrides, index) =>
    track(index, 50, 50, overrides),
  );
  rows.push(track(100));
  assert.equal(ruleFrameCount(zone(), frame(rows)), 1);
});

test("the worker's 4096-track observation bound is also applied to previews", () => {
  const rows = Array.from({ length: 4096 }, (_, index) => track(index, 90, 90));
  rows.push(track(5000));
  assert.equal(ruleFrameCount(zone(), frame(rows)), 0);
  rows[4095] = track(4095);
  assert.equal(ruleFrameCount(zone(), frame(rows)), 1);
});

test("polygon counts are frame-local for every rule type and crossing lines have no occupancy", () => {
  const rows = frame([track(0)], { timestamp_s: 100, frame_index: 3000 });
  for (const type of [
    "region_count",
    "dwell",
    "region_entry",
    "region_exit",
    "occupancy",
  ] as RuleType[]) {
    assert.equal(
      ruleFrameCount(
        zone({ type, dwell_seconds: 500, count_threshold: 20 }),
        rows,
      ),
      1,
    );
    assert.equal(ruleFrameCount(zone({ type }), frame([])), 0);
    assert.equal(ruleFrameCount(zone({ type }), rows), 1);
  }
  assert.equal(
    ruleFrameCount(
      zone({
        type: "line_crossing",
        polygon: [
          [0, 0],
          [1, 1],
        ],
      }),
      rows,
    ),
    null,
  );
});

test("disabled or other-camera rules and invalid frame dimensions cannot contribute counts", () => {
  const rows = frame([track(0)]);
  assert.equal(ruleFrameCount(zone({ enabled: false }), rows), 0);
  assert.equal(ruleFrameCount(zone({ camera_id: "south" }), rows), 0);
  for (const value of [0, -1, NaN, Infinity]) {
    assert.equal(ruleFrameCount(zone(), { ...rows, width: value }), 0);
    assert.equal(ruleFrameCount(zone(), { ...rows, height: value }), 0);
  }
});
