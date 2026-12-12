import assert from "node:assert/strict";
import test from "node:test";
import {
  RecordingClock,
  recordingLead,
  recordingWindow,
} from "./recordingTiming.ts";

test("playback follows elapsed source time without accumulating delayed callbacks", () => {
  const clock = new RecordingClock();
  clock.reset(0, 100, 30, 1);
  assert.equal(clock.frameAt(140), 1);
  assert.equal(clock.frameAt(185), 2);
  assert.equal(clock.frameAt(510), 12);
  assert.equal(clock.frameAt(1100), 30);
  assert.equal(clock.frameAt(6100), 180);
});

test("speed changes and buffering resume from the displayed frame without a catch-up jump", () => {
  const clock = new RecordingClock();
  clock.reset(42, 1000, 30, 2);
  assert.equal(clock.frameAt(1500), 72);
  clock.reset(72, 9000, 30, 0.5);
  assert.equal(clock.frameAt(9000), 72);
  assert.equal(clock.frameAt(10000), 87);
  assert.equal(clock.frameAt(8000), 72);
});

test("lookahead is bounded for small, HD and maximum-size images", () => {
  assert.equal(recordingWindow(640, 480), 48);
  assert.equal(recordingWindow(1920, 1080), 12);
  assert.equal(recordingWindow(4096, 2048), 3);
  assert.equal(recordingWindow(8192, 8192), 2);
  assert.equal(recordingLead(30, 1, 12), 8);
  assert.equal(recordingLead(60, 2, 12), 11);
  assert.equal(recordingLead(30, 1, 2), 1);
});
