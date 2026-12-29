import assert from "node:assert/strict";
import test from "node:test";
import {
  advanceGroundTrajectories,
  groundTrajectoryPoints,
} from "./groundTrajectories.ts";
import type { GroundTrajectoryHistory } from "./groundTrajectories.ts";
import type { GroundView } from "./groundView.ts";

function view(observedAt = 100): GroundView {
  return {
    group_id: "terrace",
    calibration_version: "v1",
    calibration_epoch: 1,
    status: "ready",
    generated_at: observedAt + 0.1,
    max_age_s: 2,
    cameras: [],
    tracks: [
      {
        global_id: "one",
        position: [observedAt, 2],
        observed_at: observedAt,
        camera_ids: ["left", "right"],
      },
    ],
  };
}

test("an identity shared by cameras has one trajectory through camera handoff", () => {
  const first = view();
  first.tracks.push({
    ...first.tracks[0],
    position: [99.5, 2],
    observed_at: 99.5,
    camera_ids: ["right"],
  });
  let history = advanceGroundTrajectories(null, first, 0);
  const next = view(101);
  next.tracks[0].camera_ids = ["right"];
  history = advanceGroundTrajectories(history, next, 0);
  assert.equal(history.tracks.size, 1);
  assert.deepEqual(groundTrajectoryPoints(history, next, "one"), [
    [100, 2],
    [101, 2],
  ]);
});

test("repeated timestamps and older observations do not rewrite or duplicate the path", () => {
  const initial = advanceGroundTrajectories(null, view(), 0);
  const repeated = view();
  repeated.tracks[0].position = [999, 999];
  let history = advanceGroundTrajectories(initial, repeated, 0.1);
  history = advanceGroundTrajectories(history, view(99.5), 0);
  assert.deepEqual(history.tracks, initial.tracks);
  history = advanceGroundTrajectories(history, view(101), 0);
  assert.equal(initial.tracks.get("one")?.length, 1);
  assert.deepEqual(groundTrajectoryPoints(history, view(101), "one"), [
    [100, 2],
    [101, 2],
  ]);
});

test("history keeps at most ten seconds of observations relative to server time", () => {
  let history: GroundTrajectoryHistory | null = null;
  for (let second = 100; second <= 112; second++)
    history = advanceGroundTrajectories(history, view(second), 0);
  assert.deepEqual(
    history?.tracks.get("one")?.map((sample) => sample.observedAt),
    Array.from({ length: 10 }, (_, index) => 103 + index),
  );
  // Elapsed browser time expires old path points even without another response.
  history = advanceGroundTrajectories(history, view(112), 1.5);
  assert.equal(history.tracks.get("one")?.[0].observedAt, 104);
});

test("high frame rates and large views cannot grow trajectory history without bounds", () => {
  let history: GroundTrajectoryHistory | null = null;
  for (let frame = 0; frame < 100; frame++)
    history = advanceGroundTrajectories(history, view(100 + frame / 100), 0);
  assert.equal(history?.tracks.get("one")?.length, 50);
  assert.equal(history?.tracks.get("one")?.[0].observedAt, 100.5);

  const large = view();
  large.tracks = Array.from({ length: 2001 }, (_, index) => ({
    ...large.tracks[0],
    global_id: String(index),
  }));
  assert.equal(advanceGroundTrajectories(null, large, 0).tracks.size, 2000);
});

test("group, calibration version and calibration epoch each begin new paths", () => {
  const original = view();
  const history = advanceGroundTrajectories(null, original, 0);
  for (const scope of [
    { group_id: "another-group" },
    { calibration_version: "v2" },
    { calibration_epoch: 2 },
  ]) {
    const next = { ...view(101), ...scope };
    assert.deepEqual(groundTrajectoryPoints(history, next, "one"), []);
    const updated = advanceGroundTrajectories(history, next, 0);
    assert.deepEqual(groundTrajectoryPoints(updated, next, "one"), [[101, 2]]);
  }
});

test("disappearance removes the path before a global identity reappears", () => {
  const initial = advanceGroundTrajectories(null, view(), 0);
  const missing = { ...view(100.5), tracks: [] };
  const absent = advanceGroundTrajectories(initial, missing, 0);
  assert.equal(absent.tracks.size, 0);
  const next = view(101);
  const restored = advanceGroundTrajectories(absent, next, 0);
  assert.deepEqual(groundTrajectoryPoints(restored, next, "one"), [[101, 2]]);
});

test("a gap in observations resets a path at the configured maximum of two seconds", () => {
  const initial = advanceGroundTrajectories(null, view(), 0);
  for (const [timestamp, maxAge] of [
    [102, 2],
    [102.01, 2],
    [102.01, 20],
    [100.51, 0.5],
  ]) {
    const next = { ...view(timestamp), max_age_s: maxAge };
    const history = advanceGroundTrajectories(initial, next, 0);
    assert.deepEqual(groundTrajectoryPoints(history, next, "one"), [
      [timestamp, 2],
    ]);
  }
});

test("stale or unavailable responses and invalid elapsed times clear history", () => {
  const initial = advanceGroundTrajectories(null, view(), 0);
  for (const status of ["stale", "unavailable", "uncalibrated"] as const) {
    const next = { ...view(), status };
    assert.equal(advanceGroundTrajectories(initial, next, 0).tracks.size, 0);
    assert.deepEqual(groundTrajectoryPoints(initial, next, "one"), []);
  }
  for (const elapsed of [-1, NaN, Infinity, 2])
    assert.equal(
      advanceGroundTrajectories(initial, view(), elapsed).tracks.size,
      0,
    );
  assert.deepEqual(groundTrajectoryPoints(null, view(), "one"), []);
  assert.deepEqual(groundTrajectoryPoints(initial, view(), "unknown"), []);
});

test("individual tracks expire before their snapshot and no expired path survives", () => {
  const first = view();
  first.tracks.push({
    ...first.tracks[0],
    global_id: "older",
    observed_at: 99,
  });
  const initial = advanceGroundTrajectories(null, first, 0);
  assert.equal(initial.tracks.size, 2);
  const history = advanceGroundTrajectories(initial, first, 1);
  assert.equal(history.tracks.size, 1);
  assert.equal(history.tracks.has("older"), false);
  assert.equal(history.tracks.has("one"), true);
});
