import { strict as assert } from "node:assert";
import { test } from "node:test";
import type { AnalysisCrop, Attribute, Frame, Track } from "./domain.ts";
import { analysisSamples, lookupAnalysisCrops } from "./crops.ts";

const track: Track = {
  track_id: 42,
  class_id: 0,
  geometry_mode: "aabb",
  geometry: [10, 10, 50, 80],
  score: 0.9,
  attributes: null,
};
const frame: Frame = {
  camera_id: "camera-01",
  session_id: "session-a",
  generation: 2,
  id: "frame-400",
  frame_index: 400,
  sample_id: "sample-400",
  timestamp_s: 400,
  captured_at_unix_s: 1_800_000_400,
  timestamp_source: "capture",
  width: 640,
  height: 480,
  image: "",
  tracks: [track],
};
const attribute: Attribute = {
  status: "completed",
  model: "fixture",
  values: { color: "blue" },
  samples: [{ frame_index: 5, timestamp_s: 5, sample_id: "sample-5" }],
};
const crop: AnalysisCrop = {
  camera_id: frame.camera_id,
  session_id: frame.session_id,
  generation: frame.generation,
  track_id: track.track_id,
  run_id: "run-a",
  class_id: track.class_id,
  model: attribute.model,
  ...attribute.samples[0],
  retained_at_unix_s: frame.captured_at_unix_s,
  image: "data:image/jpeg;base64,fixture",
};

test("analysis crops use exact scoped requests without requiring a full frame", async () => {
  const controller = new AbortController();
  const found = await lookupAnalysisCrops(
    frame,
    track,
    attribute,
    async (path, signal) => {
      assert.equal(signal, controller.signal);
      const url = new URL(path, "http://localhost");
      assert.equal(url.pathname, "/api/cameras/camera-01/crops");
      assert.deepEqual(Object.fromEntries(url.searchParams), {
        session: "session-a",
        generation: "2",
        track: "42",
        sample: "sample-5",
      });
      return { crops: [crop] };
    },
    controller.signal,
  );
  assert.deepEqual(found, { crops: [crop], missing: 0, failed: 0 });
});

test("analysis crop lookup rejects mismatched identity, source, model and future evidence", async () => {
  for (const change of [
    { camera_id: "camera-02" },
    { session_id: "other-session" },
    { generation: 3 },
    { track_id: 7 },
    { class_id: 2 },
    { model: "other-model" },
    { sample_id: "nearby-sample" },
    { frame_index: 6 },
    { timestamp_s: 6 },
    { timestamp_s: frame.timestamp_s + 1 },
    { image: "https://unrelated.example/crop.jpg" },
  ]) {
    const result = await lookupAnalysisCrops(
      frame,
      track,
      attribute,
      async () => ({ crops: [{ ...crop, ...change }] }),
      new AbortController().signal,
    );
    assert.deepEqual(result, { crops: [], missing: 1, failed: 0 });
  }
  assert.deepEqual(
    analysisSamples({ ...frame, timestamp_s: 4 }, attribute),
    [],
  );
});

test("stale crop lookups reject a response that arrives after cancellation", async () => {
  const controller = new AbortController();
  await assert.rejects(
    lookupAnalysisCrops(
      frame,
      track,
      attribute,
      async () => {
        controller.abort();
        return { crops: [crop] };
      },
      controller.signal,
    ),
    { name: "AbortError" },
  );
});

test("crop batches keep retained sources and distinguish expiry from request errors", async () => {
  const batch: Attribute = {
    ...attribute,
    samples: [
      ...attribute.samples,
      { sample_id: "expired", frame_index: 6, timestamp_s: 6 },
      { sample_id: "unavailable", frame_index: 7, timestamp_s: 7 },
    ],
  };
  const result = await lookupAnalysisCrops(
    frame,
    track,
    batch,
    async (path) => {
      const sample = new URL(path, "http://localhost").searchParams.get(
        "sample",
      );
      if (sample === "unavailable") throw new Error("Camera unavailable");
      return { crops: sample === "expired" ? [] : [crop] };
    },
    new AbortController().signal,
  );
  assert.deepEqual(result, { crops: [crop], missing: 1, failed: 1 });
});
