import assert from "node:assert/strict";
import test from "node:test";
import { groundHeatmapPoints, groundHeatmapScope } from "./groundHeatmap.ts";
import type { GroundBounds, GroundView } from "./groundView.ts";
import { HeatmapHistory } from "./heatmap.ts";

const bounds: GroundBounds = { minX: -2, maxX: 10, minY: -1, maxY: 7 };

function view(at = 100): GroundView {
  return {
    group_id: "loading",
    calibration_version: "calibration-1",
    calibration_epoch: 1,
    generated_at: at + 0.1,
    max_age_s: 2,
    status: "ready",
    cameras: [
      {
        camera_id: "left",
        region: [
          [0, 0],
          [8, 0],
          [8, 6],
          [0, 6],
        ],
      },
      {
        camera_id: "right",
        region: [
          [4, 0],
          [12, 0],
          [12, 6],
          [4, 6],
        ],
      },
    ],
    tracks: [
      {
        global_id: "shared",
        position: [4, 3],
        observed_at: at,
        camera_ids: ["left", "right"],
      },
      {
        global_id: "shared",
        position: [1, 2],
        observed_at: at - 0.1,
        camera_ids: ["right"],
      },
    ],
  };
}

test("shared identities contribute one ground position and one interval of observed time", () => {
  assert.deepEqual(groundHeatmapPoints(view(), bounds, 0), [
    { id: "shared", x: 0.5, y: 0.5, at: 100 },
  ]);
  const history = new HeatmapHistory();
  for (const at of [100, 101]) {
    const current = view(at);
    history.push(
      groundHeatmapScope(current, bounds),
      current.generated_at,
      groundHeatmapPoints(current, bounds, 0),
    );
  }
  assert.equal(
    history.snapshot(101.1).cells.reduce((sum, cell) => sum + cell.seconds, 0),
    1,
  );
});

test("ground Y is projected upward and unobserved, stale or unavailable identities are excluded", () => {
  const current = view();
  current.tracks[0].position = [-2, 7];
  assert.deepEqual(groundHeatmapPoints(current, bounds, 0)[0], {
    id: "shared",
    x: 0,
    y: 0,
    at: 100,
  });
  assert.deepEqual(groundHeatmapPoints(current, bounds, 2), []);
  for (const status of ["stale", "unavailable", "uncalibrated"] as const)
    assert.deepEqual(
      groundHeatmapPoints({ ...current, status }, bounds, 0),
      [],
    );
});

test("ground activity belongs to one group, calibration, camera membership and coverage extent", () => {
  const original = view();
  const scope = groundHeatmapScope(original, bounds);
  for (const change of [
    { group_id: "other" },
    { calibration_version: "calibration-2" },
    { calibration_epoch: 2 },
    { cameras: original.cameras.slice(0, 1) },
  ])
    assert.notEqual(
      groundHeatmapScope({ ...original, ...change }, bounds),
      scope,
    );
  assert.notEqual(groundHeatmapScope(original, { ...bounds, maxX: 20 }), scope);
  assert.equal(
    groundHeatmapScope(
      { ...original, cameras: [...original.cameras].reverse() },
      bounds,
    ),
    scope,
  );
});
