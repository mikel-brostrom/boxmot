import { strict as assert } from "node:assert";
import { test } from "node:test";
import type { Attribute, Frame, Observation, Track } from "./domain.ts";
import {
  findSupportingObservation,
  lookupSupportingObservation,
} from "./evidence.ts";

const epoch = 1_800_000_000;
const identity = {
  camera_id: "camera-01",
  session_id: "session-a",
  generation: 2,
  track_id: 42,
};
const track: Track = {
  track_id: identity.track_id,
  class_id: 0,
  geometry_mode: "aabb",
  geometry: [10, 10, 50, 80],
  score: 0.9,
  attributes: null,
};
const frame: Frame = {
  ...identity,
  id: "frame-400",
  frame_index: 400,
  sample_id: "sample-400",
  timestamp_s: 400,
  captured_at_unix_s: epoch + 400,
  timestamp_source: "capture",
  width: 640,
  height: 480,
  image: "",
  tracks: [track],
};
const attributes: Attribute = {
  status: "completed",
  model: "fixture",
  values: { color: "blue" },
  created_at: new Date((epoch + 400) * 1000).toISOString(),
  samples: [{ frame_index: 5, timestamp_s: 5, sample_id: "sample-5" }],
};
const observations: Observation[] = Array.from({ length: 401 }, (_, step) => ({
  ...track,
  ...identity,
  frame_id: `frame-${step}`,
  sample_id: `sample-${step}`,
  timestamp_s: step,
  seen: epoch + step,
})).reverse();

test("late attributes locate retained evidence beyond the latest 250 observations", async () => {
  const recent = observations.slice(0, 250);
  assert.equal(
    findSupportingObservation(
      recent,
      frame,
      identity.track_id,
      attributes.samples,
    ),
    undefined,
  );
  let calls = 0;
  const controller = new AbortController();
  const found = await lookupSupportingObservation(
    frame,
    identity.track_id,
    attributes.samples,
    async (path, signal) => {
      calls++;
      assert.equal(signal, controller.signal);
      const url = new URL(path, "http://localhost");
      assert.equal(url.pathname, "/api/cameras/camera-01/search");
      assert.equal(url.searchParams.get("session"), identity.session_id);
      assert.equal(url.searchParams.get("generation"), "2");
      assert.equal(url.searchParams.get("track"), "42");
      const from = Number(url.searchParams.get("from"));
      const to = Number(url.searchParams.get("to"));
      assert.deepEqual([from, to], [epoch + 3, epoch + 7]);
      return {
        observations: observations
          .filter((row) => row.seen >= from && row.seen <= to)
          .slice(0, 250),
      };
    },
    controller.signal,
  );
  assert.equal(calls, 1);
  assert.equal(found?.frame_id, "frame-5");
});

test("source lookup verifies sample identity and excludes other tracks and future evidence", () => {
  const source = observations.find((row) => row.sample_id === "sample-5")!;
  for (const change of [
    { sample_id: "nearby-sample" },
    { camera_id: "camera-02" },
    { session_id: "other-session" },
    { generation: 3 },
    { track_id: 7 },
    { timestamp_s: frame.timestamp_s + 1 },
    { seen: frame.captured_at_unix_s + 1 },
  ]) {
    assert.equal(
      findSupportingObservation(
        [{ ...source, ...change }],
        frame,
        identity.track_id,
        attributes.samples,
      ),
      undefined,
    );
  }
  assert.equal(
    findSupportingObservation(
      [source],
      { ...frame, timestamp_s: 4, captured_at_unix_s: epoch + 4 },
      identity.track_id,
      attributes.samples,
    ),
    undefined,
  );
});

test("an aborted stale lookup never returns evidence even when the request completes", async () => {
  const controller = new AbortController();
  await assert.rejects(
    lookupSupportingObservation(
      frame,
      identity.track_id,
      attributes.samples,
      async () => {
        controller.abort();
        return { observations };
      },
      controller.signal,
    ),
    { name: "AbortError" },
  );
});

test("lookup checks other source samples when the latest source was not sampled", async () => {
  const samples = [
    ...attributes.samples,
    { frame_index: 20, timestamp_s: 20, sample_id: "unsampled-20" },
  ];
  let calls = 0;
  const found = await lookupSupportingObservation(
    frame,
    identity.track_id,
    samples,
    async (path) => {
      calls++;
      const params = new URL(path, "http://localhost").searchParams;
      const from = Number(params.get("from"));
      const to = Number(params.get("to"));
      return {
        observations: observations.filter(
          (row) => row.seen >= from && row.seen <= to,
        ),
      };
    },
    new AbortController().signal,
  );
  assert.equal(calls, 2);
  assert.equal(found?.sample_id, "sample-5");
});
