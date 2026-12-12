import { strict as assert } from "node:assert";
import { test } from "node:test";
import { analyticsStatus, heatmapCells } from "./analytics.ts";
import type { IncidentAnalytics } from "./analytics.ts";
import type { Camera } from "./domain.ts";

const data: IncidentAnalytics = {
  session_id: "session",
  generation: 1,
  started_at_unix_s: 80,
  captured_at_unix_s: 100,
  rules: [],
  heatmap: {
    width: 2,
    height: 2,
    window_seconds: 60,
    bucket_seconds: 1,
    values: [0, 1, 4, 0],
  },
};
const camera = {
  id: "north",
  status: "live",
  health: { ready: true, incidents: { analytics: data } },
} as Camera;

test("analytics distinguish zero observations from stale, disconnected and not-yet-started tracking", () => {
  assert.equal(analyticsStatus(camera, 100), "live");
  assert.equal(analyticsStatus(camera, 115), "live");
  assert.equal(analyticsStatus(camera, 116), "stale");
  assert.equal(
    analyticsStatus({ ...camera, status: "offline" }, 100),
    "unavailable",
  );
  assert.equal(
    analyticsStatus({ ...camera, health: null }, 100),
    "unavailable",
  );
  assert.equal(
    analyticsStatus(
      { ...camera, health: { ...camera.health!, ready: false } },
      100,
    ),
    "unavailable",
  );
  assert.equal(
    analyticsStatus(
      { ...camera, health: { ...camera.health!, incidents: null } },
      100,
    ),
    "waiting",
  );
  assert.equal(
    analyticsStatus(
      {
        ...camera,
        health: {
          ...camera.health!,
          incidents: { analytics: { ...data, captured_at_unix_s: null } },
        },
      },
      100,
    ),
    "waiting",
  );
  assert.equal(
    analyticsStatus(
      {
        ...camera,
        health: {
          ...camera.health!,
          incidents: { analytics: { ...data, captured_at_unix_s: NaN } },
        },
      },
      100,
    ),
    "stale",
  );
});

test("heatmaps preserve row-major coordinates and relative object-seconds intensity", () => {
  const cells = heatmapCells(data.heatmap);
  assert.equal(cells.length, 2);
  assert.deepEqual(
    cells.map(({ x, y, value }) => ({ x, y, value })),
    [
      { x: 1, y: 0, value: 1 },
      { x: 0, y: 1, value: 4 },
    ],
  );
  assert.ok(cells[0].opacity < cells[1].opacity);
  assert.equal(cells[1].opacity, 0.8);
  assert.deepEqual(heatmapCells({ ...data.heatmap, values: [0, 0, 0, 0] }), []);
});

test("invalid and oversized heatmaps cannot render misleading or unbounded values", () => {
  for (const bad of [
    { width: 0 },
    { width: 1.5 },
    { height: -1 },
    { width: 4097 },
    { values: [] },
    { values: [0, 1, NaN, 0] },
    { values: [0, 1, Infinity, 0] },
    { values: [0, 1, -1, 0] },
  ])
    assert.deepEqual(heatmapCells({ ...data.heatmap, ...bad }), []);
});
