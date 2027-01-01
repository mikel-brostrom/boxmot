import { strict as assert } from "node:assert";
import { test } from "node:test";
import type { Track } from "./domain.ts";
import {
  cameraHeatmapPoints,
  emptyHeatmap,
  HEATMAP_WINDOW_SECONDS,
  heatmapColor,
  HeatmapHistory,
  type HeatmapPoint,
  type HeatmapSnapshot,
} from "./heatmap.ts";
import type { TrajectoryFrame } from "./trajectories.ts";

function point(at: number, x = 0.2, y = 0.3, id = "person"): HeatmapPoint {
  return { id, x, y, at };
}

function total(snapshot: HeatmapSnapshot): number {
  return snapshot.cells.reduce((sum, cell) => sum + cell.seconds, 0);
}

function close(actual: number, expected: number): void {
  assert.ok(Math.abs(actual - expected) < 1e-8, `${actual} != ${expected}`);
}

function frame(
  tracks: Partial<Track>[],
  overrides: Partial<TrajectoryFrame> = {},
): TrajectoryFrame {
  return {
    camera_id: "north",
    session_id: "session-1",
    generation: 1,
    frame_index: 0,
    timestamp_s: 0,
    width: 100,
    height: 200,
    tracks: tracks.map((track) => ({
      track_id: 1,
      class_id: 0,
      geometry_mode: "aabb",
      geometry: [10, 20, 30, 60],
      score: 0.9,
      attributes: null,
      ...track,
    })),
    ...overrides,
  };
}

test("heat reflects observed time independently of input FPS", () => {
  for (const fps of [1, 10, 30, 60]) {
    const history = new HeatmapHistory();
    assert.deepEqual(history.push("camera", 0, [point(0)]), emptyHeatmap());
    for (let index = 1; index <= fps * 5; index += 1)
      history.push("camera", index / fps, [point(index / fps)]);
    close(total(history.snapshot(5)), 5);
    assert.equal(history.snapshot(5).cells.length, 1);
  }
});

test("heat counts each object's time and assigns intervals to the previous position", () => {
  const history = new HeatmapHistory(2, 2);
  history.push("camera", 0, [point(0), point(0, 0.8, 0.8, "other")]);
  assert.deepEqual(
    history.push("camera", 1, [point(1, 0.8, 0.8), point(1, 0.8, 0.8, "other")])
      .cells,
    [
      { column: 0, row: 0, seconds: 1, intensity: 1 },
      { column: 1, row: 1, seconds: 1, intensity: 1 },
    ],
  );
  assert.deepEqual(
    history.push("camera", 2, [point(2, 0.8, 0.8), point(2, 0.8, 0.8, "other")])
      .cells,
    [
      { column: 0, row: 0, seconds: 1, intensity: 1 / 3 },
      { column: 1, row: 1, seconds: 3, intensity: 1 },
    ],
  );
});

test("duplicate observations and snapshots never add time or move the last observed position", () => {
  const history = new HeatmapHistory(2, 2);
  history.push("camera", 0, [point(0), point(0)]);
  history.push("camera", 1, [point(1)]);
  for (let repeat = 0; repeat < 20; repeat += 1) {
    close(total(history.push("camera", 1, [point(1, 0.8, 0.8)])), 1);
    close(total(history.snapshot(1)), 1);
  }
  assert.deepEqual(history.push("camera", 2, [point(2)]).cells, [
    { column: 0, row: 0, seconds: 2, intensity: 1 },
  ]);
  close(total(history.snapshot(20)), 2);
});

test("missing identities break continuity without discarding existing heat", () => {
  const history = new HeatmapHistory();
  history.push("camera", 0, [point(0)]);
  history.push("camera", 1, [point(1)]);
  close(total(history.push("camera", 2, [])), 1);
  close(total(history.push("camera", 3, [point(3)])), 1);
  close(total(history.push("camera", 4, [point(4)])), 2);
});

test("expiry snapshots do not rewind the observation clock when a polled view repeats", () => {
  const history = new HeatmapHistory();
  history.push("group", 0, [point(0)]);
  history.push("group", 1, [point(1)]);
  close(total(history.snapshot(1.7)), 1);
  close(total(history.push("group", 1, [point(1)])), 1);
  close(total(history.snapshot(2.4)), 1);
  close(total(history.push("group", 2, [point(2)])), 2);
});

test("scope changes, backwards time, long observation gaps and clear reset heat", () => {
  for (const reset of ["scope", "rollback", "gap", "clear"] as const) {
    const history = new HeatmapHistory();
    history.push("camera", 1, [point(1)]);
    history.push("camera", 2, [point(2)]);
    if (reset === "clear") history.clear();
    const now = reset === "rollback" ? 0 : reset === "gap" ? 8 : 3;
    assert.equal(
      total(
        history.push(reset === "scope" ? "other" : "camera", now, [point(now)]),
      ),
      0,
    );
    close(
      total(
        history.push(reset === "scope" ? "other" : "camera", now + 1, [
          point(now + 1),
        ]),
      ),
      1,
    );
  }
});

test("individual stale observations and large per-identity gaps cannot bridge heat", () => {
  const history = new HeatmapHistory();
  history.push("camera", 1, [point(1)]);
  history.push("camera", 2, [point(2)]);
  close(total(history.push("camera", 3, [point(1)])), 1);
  close(total(history.push("camera", 4, [point(4)])), 1);
  for (let now = 5; now < 10; now += 1)
    close(total(history.push("camera", now, [point(4)])), 1);
  close(total(history.push("camera", 10, [point(10)])), 1);
  close(total(history.push("camera", 11, [point(11)])), 2);
});

test("heat expires over a rolling 60-second window with one-second boundary resolution", () => {
  assert.equal(HEATMAP_WINDOW_SECONDS, 60);
  const history = new HeatmapHistory();
  history.push("camera", 0, [point(0)]);
  history.push("camera", 1, [point(1)]);
  close(total(history.snapshot(60)), 1);
  close(total(history.snapshot(60.5)), 0.5);
  assert.deepEqual(history.snapshot(61), emptyHeatmap());
  assert.deepEqual(history.snapshot(1000), emptyHeatmap());
});

test("invalid coordinates, identities and timestamps are ignored and invalid clocks reset", () => {
  const bad = [
    point(0, NaN),
    point(0, Infinity),
    point(0, -0.01),
    point(0, 1.01),
    point(0, 0.2, NaN),
    point(0, 0.2, -0.01),
    point(0, 0.2, 1.01),
    point(NaN),
    point(Infinity),
    point(-1),
    point(2),
    point(0, 0.2, 0.3, ""),
    point(0, 0.2, 0.3, "x".repeat(257)),
  ];
  for (const value of bad) {
    const history = new HeatmapHistory();
    history.push("camera", 0, [value]);
    assert.equal(
      total(history.push("camera", 1, [point(1, 0.2, 0.3, value.id)])),
      0,
    );
  }
  for (const now of [NaN, Infinity, -1, Number.MAX_SAFE_INTEGER]) {
    const history = new HeatmapHistory();
    history.push("camera", 0, [point(0)]);
    history.push("camera", 1, [point(1)]);
    assert.deepEqual(history.snapshot(now), emptyHeatmap());
  }
});

test("edge coordinates belong to the last cell and grid allocations are bounded", () => {
  const history = new HeatmapHistory(4, 3);
  history.push("camera", 0, [point(0, 1, 1)]);
  assert.deepEqual(history.push("camera", 1, [point(1, 1, 1)]).cells, [
    { column: 3, row: 2, seconds: 1, intensity: 1 },
  ]);
  for (const [columns, rows] of [
    [0, 1],
    [1, -1],
    [1.1, 1],
    [Infinity, 2],
    [65, 65],
  ])
    assert.throws(() => new HeatmapHistory(columns, rows), RangeError);
});

test("memory is bounded by the rolling grid and 2000 identities without retaining caller objects", () => {
  const history = new HeatmapHistory(2, 2);
  const observations = Array.from({ length: 2100 }, (_, index) =>
    point(0, 0.2, 0.3, String(index)),
  );
  history.push("camera", 0, observations);
  observations[0].x = 0.9;
  close(
    total(
      history.push(
        "camera",
        1,
        observations.map((value) => ({ ...value, at: 1 })),
      ),
    ),
    2000,
  );
  assert.deepEqual(history.snapshot(1).cells, [
    { column: 0, row: 0, seconds: 2000, intensity: 1 },
  ]);
  for (let now = 2; now < 150; now += 1)
    history.push("camera", now, [point(now)]);
  const retained = history as unknown as {
    previous: Map<string, HeatmapPoint>;
    buckets: Map<number, Float64Array>;
  };
  assert.equal(retained.previous.size, 1);
  assert.ok(retained.buckets.size <= HEATMAP_WINDOW_SECONDS + 1);
  for (const bucket of retained.buckets.values())
    assert.equal(bucket.length, 4);
  close(total(history.snapshot(149)), 60);
});

test("camera points normalize AABB/OBB centroids and isolate class and geometry changes", () => {
  assert.deepEqual(
    cameraHeatmapPoints(
      frame([
        {},
        {
          track_id: 2,
          class_id: 1,
          geometry_mode: "obb",
          geometry: [50, 100, 4, 8, Math.PI / 3],
        },
      ]),
    ),
    [
      { id: "1:0:aabb", x: 0.2, y: 0.2, at: 0 },
      { id: "2:1:obb", x: 0.5, y: 0.5, at: 0 },
    ],
  );
  const ids = [
    {},
    { class_id: 1 },
    { geometry_mode: "obb", geometry: [20, 40, 20, 40, 0] },
  ].map((track) => cameraHeatmapPoints(frame([track]))[0].id);
  assert.equal(new Set(ids).size, 3);
});

test("camera helpers reject invalid dimensions, timestamps, IDs and geometry", () => {
  for (const overrides of [
    { width: 0 },
    { height: NaN },
    { timestamp_s: Infinity },
    { timestamp_s: -1 },
  ])
    assert.deepEqual(cameraHeatmapPoints(frame([{}], overrides)), []);
  for (const track of [
    { geometry: [0, 0, 0, 20] },
    { geometry: [0, 0, 10] },
    { geometry: [0, 0, Infinity, 20] },
    { geometry: [101, 0, 110, 20] },
    { geometry_mode: "obb", geometry: [0, 0, 0, 20, 0] },
    { geometry_mode: "obb", geometry: [0, 0, 10, 20, NaN] },
    { geometry_mode: "unknown" },
    { track_id: NaN },
    { class_id: Infinity },
    { track_id: -1 },
    { class_id: -1 },
  ])
    assert.deepEqual(cameraHeatmapPoints(frame([track])), []);
});

test("shared colors are translucent, finite and clamped", () => {
  assert.equal(heatmapColor(0), "hsl(240 95% 50% / 0)");
  assert.equal(heatmapColor(1), "hsl(0 95% 50% / 0.55)");
  assert.equal(heatmapColor(0.5), "hsl(120 95% 50% / 0.35)");
  assert.equal(heatmapColor(2), heatmapColor(1));
  assert.equal(heatmapColor(-1), heatmapColor(0));
  assert.equal(heatmapColor(NaN), heatmapColor(0));
});
