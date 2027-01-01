import assert from "node:assert/strict";
import test from "node:test";
import {
  freshGroundTracks,
  groundBounds,
  groundGrid,
  groundProjection,
  readGroundView,
} from "./groundView.ts";
import type { GroundView } from "./groundView.ts";

const view = (): GroundView => ({
  group_id: "terrace",
  calibration_version: "v1",
  calibration_epoch: 1,
  status: "ready",
  generated_at: 100,
  max_age_s: 2,
  cameras: [
    {
      camera_id: "left",
      region: [
        [-5, -2],
        [5, -2],
        [5, 2],
        [-5, 2],
      ],
    },
    {
      camera_id: "right",
      region: [
        [0, -2],
        [8, -2],
        [8, 3],
        [0, 3],
      ],
    },
  ],
  tracks: [
    {
      global_id: "one",
      position: [1, 2],
      observed_at: 99.5,
      camera_ids: ["left", "right"],
    },
  ],
});

test("ground responses cannot leak geometry between groups or calibration versions", () => {
  assert.ok(readGroundView(view(), "terrace", "v1"));
  assert.equal(readGroundView(view(), "another-group", "v1"), null);
  assert.equal(readGroundView(view(), "terrace", "new-version"), null);
  assert.equal(
    readGroundView(view(), "terrace", "v1", ["another-camera"]),
    null,
  );
  assert.ok(readGroundView(view(), "terrace", "v1", ["left", "right"]));
  for (const invalid of [
    null,
    { ...view(), max_age_s: Infinity },
    { ...view(), generated_at: NaN },
    { ...view(), calibration_epoch: -1 },
    { ...view(), calibration_epoch: 1.5 },
    {
      ...view(),
      cameras: [
        {
          camera_id: "left",
          region: [
            [0, 1],
            [1, 2],
          ],
        },
      ],
    },
    { ...view(), tracks: [{ ...view().tracks[0], position: [NaN, 1] }] },
    { ...view(), tracks: [{ ...view().tracks[0], observed_at: 0 }] },
    { ...view(), tracks: Array(2001).fill(view().tracks[0]) },
    { ...view(), cameras: Array(65).fill(view().cameras[0]) },
    {
      ...view(),
      cameras: [{ ...view().cameras[0], region: Array(1025).fill([0, 1]) }],
    },
  ])
    assert.equal(readGroundView(invalid, "terrace", "v1"), null);
});

test("freshness uses server ages and elapsed time and expires during hung requests", () => {
  const sample = view();
  assert.equal(freshGroundTracks(sample, 0).length, 1);
  assert.equal(freshGroundTracks(sample, 1.49).length, 1);
  assert.equal(freshGroundTracks(sample, 1.5).length, 0);
  assert.equal(freshGroundTracks(sample, 10).length, 0);
  assert.equal(freshGroundTracks(sample, -1).length, 0);
  assert.equal(freshGroundTracks(sample, NaN).length, 0);
  for (const status of ["stale", "unavailable", "uncalibrated"] as const)
    assert.deepEqual(freshGroundTracks({ ...sample, status }, 0), []);
  assert.deepEqual(
    freshGroundTracks(
      { ...sample, tracks: [{ ...sample.tracks[0], observed_at: 101 }] },
      0,
    ),
    [],
  );
});

test("browser enforces a two-second maximum and renders each global identity once", () => {
  const sample = view();
  sample.max_age_s = 30;
  sample.tracks.push({
    ...sample.tracks[0],
    position: [3, 4],
    observed_at: 99.8,
  });
  const parsed = readGroundView(sample, "terrace", "v1")!;
  assert.equal(parsed.max_age_s, 2);
  assert.deepEqual(freshGroundTracks(parsed, 0), [sample.tracks[1]]);
  assert.deepEqual(freshGroundTracks(parsed, 2), []);
});

test("coverage determines stable bounds regardless of moving objects or camera order", () => {
  const sample = view();
  const bounds = groundBounds(sample.cameras)!;
  assert.ok(bounds.minX < -5 && bounds.maxX > 8);
  assert.ok(bounds.minY < -2 && bounds.maxY > 3);
  sample.tracks[0].position = [999, 999];
  assert.deepEqual(groundBounds(sample.cameras), bounds);
  assert.deepEqual(groundBounds(sample.cameras.reverse()), bounds);
  assert.equal(groundBounds([]), null);
  assert.equal(
    groundBounds([
      {
        camera_id: "bad",
        region: [
          [1, 1],
          [1, 1],
          [1, 1],
        ],
      },
    ]),
    null,
  );
});

test("map preserves equal metre distances and draws positive Y upward", () => {
  const project = groundProjection(groundBounds(view().cameras)!);
  const origin = project([0, 0]);
  const x = project([1, 0]);
  const y = project([0, 1]);
  assert.ok(x[0] > origin[0]);
  assert.ok(y[1] < origin[1]);
  assert.equal(origin[1], x[1]);
  assert.equal(origin[0], y[0]);
  assert.ok(Math.abs(x[0] - origin[0] - (origin[1] - y[1])) < 1e-8);
  for (const camera of view().cameras) {
    for (const point of camera.region) {
      const [px, py] = project(point);
      assert.ok(px > 0 && px < 960 && py > 0 && py < 560);
    }
  }
});

test("metre grid stays bounded and aligned for small and large calibrated sites", () => {
  for (const scale of [0.01, 1, 1000]) {
    const bounds = {
      minX: -5 * scale,
      maxX: 9 * scale,
      minY: -2 * scale,
      maxY: 3 * scale,
    };
    const grid = groundGrid(bounds);
    assert.ok(grid.step > 0);
    assert.ok(grid.xs.length <= 20 && grid.ys.length <= 20);
    assert.ok(grid.xs.includes(0) && grid.ys.includes(0));
    assert.ok(grid.xs.every((x) => x >= bounds.minX && x <= bounds.maxX));
    assert.ok(grid.ys.every((y) => y >= bounds.minY && y <= bounds.maxY));
  }
});
