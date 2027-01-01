import assert from "node:assert/strict";
import test from "node:test";
import { polygon } from "./domain.ts";
import type { Track } from "./domain.ts";
import { selectionGuides } from "./selectionGuides.ts";

const frame = { width: 100, height: 80 };
const track = (geometry: number[], geometry_mode = "aabb"): Track => ({
  track_id: 7,
  class_id: 0,
  geometry_mode,
  geometry,
  score: 0.9,
  attributes: null,
});

function close(actual: number[], expected: number[]): void {
  assert.equal(actual.length, expected.length);
  actual.forEach((value, index) => {
    assert.ok(
      Math.abs(value - expected[index]) < 1e-8,
      `${value} differs from ${expected[index]}`,
    );
  });
}

test("AABB guides begin at side midpoints and end at the matching image edges", () => {
  assert.deepEqual(selectionGuides(track([20, 30, 60, 70]), frame), [
    { start: [40, 30], end: [40, 0] },
    { start: [60, 50], end: [100, 50] },
    { start: [40, 70], end: [40, 80] },
    { start: [20, 50], end: [0, 50] },
  ]);
});

test("OBB guides use actual rotated sides and remain perpendicular and outward", () => {
  const selected = track([50, 40, 40, 20, Math.PI / 4], "obb");
  const points = polygon(selected);
  const guides = selectionGuides(selected, frame);
  assert.equal(guides.length, 4);
  const endpoints = [
    [90, 0],
    [90, 80],
    [10, 80],
    [10, 0],
  ];
  guides.forEach((guide, index) => {
    const [a, b] = [points[index], points[(index + 1) % points.length]];
    close(guide.start, [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2]);
    close(guide.end, endpoints[index]);
    const direction = [
      guide.end[0] - guide.start[0],
      guide.end[1] - guide.start[1],
    ];
    assert.ok(
      Math.abs(direction[0] * (b[0] - a[0]) + direction[1] * (b[1] - a[1])) <
        1e-8,
    );
    assert.ok(
      direction[0] * (guide.start[0] - 50) +
        direction[1] * (guide.start[1] - 40) >
        0,
    );
  });
});

test("a quarter-turn uses cardinal image boundaries without numerical runaway", () => {
  const guides = selectionGuides(
    track([50, 40, 40, 20, Math.PI / 2], "obb"),
    frame,
  );
  assert.equal(guides.length, 4);
  [
    [100, 40],
    [50, 80],
    [0, 40],
    [50, 0],
  ].forEach((endpoint, index) => close(guides[index].end, endpoint));
});

test("partially visible AABBs omit rays that stay outside the image", () => {
  assert.deepEqual(selectionGuides(track([-20, 20, 40, 60]), frame), [
    { start: [10, 20], end: [10, 0] },
    { start: [40, 40], end: [100, 40] },
    { start: [10, 60], end: [10, 80] },
  ]);
  assert.deepEqual(selectionGuides(track([-50, 20, 10, 60]), frame), [
    { start: [10, 40], end: [100, 40] },
  ]);
});

test("partly visible rotated rays are clipped on entry as well as exit", () => {
  const guides = selectionGuides(
    track([-10, 20, 40, 20, Math.PI / 4], "obb"),
    frame,
  );
  assert.equal(guides.length, 2);
  close(guides[0].start, [0, 10]);
  close(guides[0].end, [10, 0]);
  close(guides[1].start, [-10 + Math.SQRT2 * 10, 20 + Math.SQRT2 * 10]);
  close(guides[1].end, [50, 80]);
});

test("offscreen boxes cannot cast rays through the image even if their enclosing AABB overlaps", () => {
  const selected = track([-5, -5, 20, 2, -Math.PI / 4], "obb");
  const points = polygon(selected);
  assert.ok(Math.max(...points.map(([x]) => x)) > 0);
  assert.ok(Math.max(...points.map(([, y]) => y)) > 0);
  assert.deepEqual(selectionGuides(selected, frame), []);
  for (const geometry of [
    [-30, 20, -10, 50],
    [100, 10, 120, 40],
    [20, 80, 40, 100],
  ]) {
    assert.deepEqual(selectionGuides(track(geometry), frame), []);
  }
});

test("boxes filling or enclosing the image omit zero-length and invisible guides", () => {
  assert.deepEqual(selectionGuides(track([0, 0, 100, 80]), frame), []);
  assert.deepEqual(selectionGuides(track([-10, -10, 110, 90]), frame), []);
  assert.deepEqual(selectionGuides(track([0, 20, 60, 60]), frame), [
    { start: [30, 20], end: [30, 0] },
    { start: [60, 40], end: [100, 40] },
    { start: [30, 60], end: [30, 80] },
  ]);
});

test("invalid, nonfinite and degenerate geometry is ignored", () => {
  const invalid = [
    track([]),
    track([1, 2, 3]),
    track([1, 2, 3, 4, 5]),
    track([1, 2, 1, 4]),
    track([3, 2, 1, 4]),
    track([1, 4, 3, 2]),
    track([NaN, 2, 3, 4]),
    track([1, 2, Infinity, 4]),
    track([50, 40, 0, 20, 0], "obb"),
    track([50, 40, 20, -1, 0], "obb"),
    track([50, 40, 20, 10, NaN], "obb"),
    track([50, 40, 20, 10], "obb"),
    track([1, 2, 3, 4], "unknown"),
    track([Number.MAX_VALUE, 40, Number.MAX_VALUE, 20, 0], "obb"),
  ];
  invalid.forEach((selected) =>
    assert.deepEqual(selectionGuides(selected, frame), []),
  );
  for (const [width, height] of [
    [0, 80],
    [100, -1],
    [NaN, 80],
    [100, Infinity],
  ]) {
    assert.deepEqual(
      selectionGuides(track([20, 30, 60, 70]), { width, height }),
      [],
    );
  }
});
