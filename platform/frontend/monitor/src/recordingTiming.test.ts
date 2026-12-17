import assert from "node:assert/strict";
import test from "node:test";
import {
  RecordingClock,
  RecordingScheduler,
  recordingLead,
  recordingWindow,
} from "./recordingTiming.ts";

function schedulerFixture(tick: (now: number) => void) {
  let now = 0;
  let nextHandle = 0;
  const frames = new Map<number, (now: number) => void>();
  const microtasks: (() => void)[] = [];
  const scheduler = new RecordingScheduler(tick, {
    requestFrame(callback) {
      const handle = ++nextHandle;
      frames.set(handle, callback);
      return handle;
    },
    cancelFrame(handle) {
      frames.delete(handle);
    },
    microtask(callback) {
      microtasks.push(callback);
    },
    now: () => now,
  });
  return {
    scheduler,
    frames,
    microtasks,
    setTime(value: number) {
      now = value;
    },
    refresh(value: number) {
      now = value;
      const callbacks = [...frames.values()];
      frames.clear();
      for (const callback of callbacks) callback(now);
    },
    flushOne() {
      microtasks.shift()?.();
    },
  };
}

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

test("normal presentation latency does not add another frame interval to playback", () => {
  const clock = new RecordingClock();
  clock.reset(0, 0, 30, 1);
  assert.equal(clock.frameAt(34), 1);
  clock.clampAfterPresentation(1, 40);
  assert.equal(clock.frameAt(65), 1);
  assert.equal(clock.frameAt(67), 2);
  clock.clampAfterPresentation(2, 75);
  assert.equal(clock.frameAt(100), 3);
});

test("a delayed renderer makes only the next frame due without an additional wait", () => {
  const clock = new RecordingClock();
  clock.reset(0, 0, 30, 1);
  assert.equal(clock.frameAt(150), 4);
  clock.clampAfterPresentation(1, 150);
  assert.equal(clock.frameAt(150), 2);
  assert.equal(clock.frameAt(180), 2);
  assert.equal(clock.frameAt(184), 3);
  clock.clampAfterPresentation(2, 250);
  assert.equal(clock.frameAt(250), 3);
  assert.equal(clock.frameAt(280), 3);
});

test("future playback deadlines remain paced by one animation callback", () => {
  const called: number[] = [];
  const fixture = schedulerFixture((now) => called.push(now));
  fixture.scheduler.request();
  fixture.scheduler.request();
  assert.equal(fixture.frames.size, 1);
  assert.equal(fixture.microtasks.length, 0);
  assert.deepEqual(called, []);
  fixture.refresh(34);
  assert.deepEqual(called, [34]);
  fixture.scheduler.request();
  assert.equal(fixture.frames.size, 1);
});

test("a late presentation wakes the next due frame without waiting for another refresh", () => {
  const clock = new RecordingClock();
  clock.reset(0, 0, 30, 1);
  const called: number[] = [];
  const fixture = schedulerFixture((now) => called.push(clock.frameAt(now)));
  fixture.scheduler.request();
  fixture.setTime(82);
  clock.clampAfterPresentation(1, 82);
  fixture.scheduler.request(clock.frameAt(82) > 1);
  fixture.scheduler.request(true);
  fixture.scheduler.request();
  assert.equal(fixture.frames.size, 0);
  assert.equal(fixture.microtasks.length, 1);
  assert.deepEqual(called, []);
  fixture.flushOne();
  assert.deepEqual(called, [2]);
  fixture.refresh(90);
  assert.deepEqual(called, [2]);
});

test("an acknowledgement during a tick schedules work without recursive execution", () => {
  let calls = 0;
  let depth = 0;
  const fixture = schedulerFixture(() => {
    depth += 1;
    assert.equal(depth, 1);
    calls += 1;
    if (calls === 1) fixture.scheduler.request(true);
    depth -= 1;
  });
  fixture.scheduler.request();
  fixture.refresh(34);
  assert.equal(calls, 1);
  assert.equal(fixture.microtasks.length, 1);
  fixture.flushOne();
  assert.equal(calls, 2);
  assert.equal(fixture.frames.size, 0);
});

test("stopping playback cancels both animation and already queued acknowledgement work", () => {
  for (const immediate of [false, true]) {
    const called: number[] = [];
    const fixture = schedulerFixture((now) => called.push(now));
    fixture.scheduler.request(immediate);
    fixture.scheduler.stop();
    fixture.scheduler.request(!immediate);
    fixture.refresh(40);
    fixture.flushOne();
    assert.deepEqual(called, []);
    assert.equal(fixture.frames.size, 0);
    assert.equal(fixture.microtasks.length, 0);
  }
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
