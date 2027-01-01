import assert from "node:assert/strict";
import test from "node:test";
import {
  decodeLiveFrame,
  releaseFrame,
  retainFrame,
  sameOriginUrl,
} from "./live.ts";

const metadata = {
  id: "live-17",
  camera_id: "north",
  session_id: "session",
  generation: 1,
  frame_index: 17,
  sample_id: "sample",
  timestamp_s: 1.7,
  timestamp_source: "capture",
  captured_at_unix_s: 1700000000,
  width: 640,
  height: 480,
  tracks: [],
  retained: false,
};
function envelope(value: unknown = metadata): ArrayBuffer {
  const json = new TextEncoder().encode(JSON.stringify(value));
  const buffer = new ArrayBuffer(4 + json.length + 4);
  new DataView(buffer).setUint32(0, json.length, false);
  const bytes = new Uint8Array(buffer);
  bytes.set(json, 4);
  bytes.set([0xff, 0xd8, 0xff, 0xd9], 4 + json.length);
  return buffer;
}

test("live envelopes retain exact metadata and independent image ownership", async () => {
  const frame = decodeLiveFrame(envelope(), "north");
  assert.equal(frame.frame_index, 17);
  assert.equal(frame.retained, false);
  assert.equal(frame.live_blob?.type, "image/jpeg");
  const pinned = retainFrame(frame);
  assert.notEqual(pinned.image, frame.image);
  releaseFrame(frame);
  assert.equal((await fetch(pinned.image)).status, 200);
  releaseFrame(pinned);
  await assert.rejects(fetch(pinned.image));
});

test("malformed or cross-camera envelopes never become selectable observations", () => {
  assert.throws(() => decodeLiveFrame(envelope(), "south"));
  assert.throws(() =>
    decodeLiveFrame(envelope({ ...metadata, timestamp_s: null }), "north"),
  );
  assert.throws(() =>
    decodeLiveFrame(
      envelope({ ...metadata, tracks: [{ track_id: 1, geometry: [] }] }),
      "north",
    ),
  );
  assert.throws(() => decodeLiveFrame(envelope().slice(0, -1), "north"));
  const oversized = envelope();
  new DataView(oversized).setUint32(0, 0xffffffff, false);
  assert.throws(() => decodeLiveFrame(oversized, "north"));
  assert.throws(() => decodeLiveFrame(new ArrayBuffer(3), "north"));
});

test("WHEP endpoints and cleanup locations must stay on the dashboard origin", () => {
  const base = "https://monitor.example/media/camera/whep";
  assert.equal(
    sameOriginUrl("/media/camera/session/1", base),
    "https://monitor.example/media/camera/session/1",
  );
  assert.equal(
    sameOriginUrl("session/1", base),
    "https://monitor.example/media/camera/session/1",
  );
  for (const url of [
    "https://other.example/whep",
    "//other.example/whep",
    "javascript:alert(1)",
    "https://user:pass@monitor.example/whep",
  ])
    assert.throws(() => sameOriginUrl(url, base));
});
