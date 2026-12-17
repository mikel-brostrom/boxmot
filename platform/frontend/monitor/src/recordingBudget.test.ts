import assert from "node:assert/strict";
import test from "node:test";
import type { RecordingPlaybackMode } from "./recordingBudget.ts";
import { RecordingBudget } from "./recordingBudget.ts";

test("every-frame playback preserves full source demand regardless of player count or pressure", () => {
  const budget = new RecordingBudget();
  for (let index = 0; index < 64; index++)
    budget.register(
      String(index),
      index % 2 ? 120 : 30.000000000000107,
      1920,
      1080,
    );
  for (let index = 0; index < 64; index++) {
    assert.equal(budget.snapshot(String(index)).stride, 1);
    assert.equal(budget.reportPressure(String(index), 0), false);
    assert.equal(budget.snapshot(String(index)).stride, 1);
  }
});

test("adaptive players start at full rate without taking FPS away from other players", () => {
  const budget = new RecordingBudget();
  budget.register("full", 120, 640, 480);
  budget.register("adaptive", 60, 640, 480, "adaptive");
  assert.equal(budget.snapshot("full").stride, 1);
  assert.equal(budget.snapshot("adaptive").stride, 1);
  assert.equal(budget.reportPressure("adaptive", 0), true);
  assert.equal(budget.snapshot("adaptive").stride, 2);
  assert.equal(budget.snapshot("full").stride, 1);
  assert.equal(budget.reportPressure("full", 1000), false);
});

test("each adaptive player halves its own sampled demand with an independent cooldown", () => {
  const budget = new RecordingBudget();
  budget.register("first", 25, 1920, 1080, "adaptive");
  budget.register("second", 25, 1920, 1080, "adaptive");
  assert.equal(budget.reportPressure("first", 100), true);
  assert.equal(budget.snapshot("first").stride, 2);
  assert.equal(budget.snapshot("second").stride, 1);
  assert.equal(budget.reportPressure("second", 100), true);
  assert.equal(budget.snapshot("second").stride, 2);
  assert.equal(budget.reportPressure("first", 1099), false);
  assert.equal(budget.reportPressure("first", 1100), true);
  assert.equal(budget.snapshot("first").stride, 4);
  assert.equal(budget.snapshot("second").stride, 2);
  assert.equal(budget.reportPressure("first", 1050), false);
});

for (const rate of [30.000000000000107, 60.000000000000107]) {
  test(`adaptive pressure at ${rate} FPS preserves integer stride boundaries`, () => {
    const budget = new RecordingBudget();
    budget.register("rounded", rate, 1920, 1080, "adaptive");
    assert.equal(budget.snapshot("rounded").stride, 1);
    assert.equal(budget.reportPressure("rounded", 0), true);
    assert.equal(budget.snapshot("rounded").stride, 2);
    assert.equal(budget.reportPressure("rounded", 1000), true);
    assert.equal(budget.snapshot("rounded").stride, 4);
  });
}

test("adaptive pressure stops near one sampled FPS and leaves full-frame playback alone", () => {
  const budget = new RecordingBudget();
  budget.register("adaptive", 30.000000000000107, 10, 10, "adaptive");
  budget.register("full", 30, 10, 10);
  for (let now = 0; now <= 10000; now += 1000)
    budget.reportPressure("adaptive", now);
  assert.equal(budget.snapshot("adaptive").stride, 30);
  assert.equal(budget.snapshot("full").stride, 1);
  assert.equal(budget.reportPressure("adaptive", 12000), false);
  budget.register("slow", 0.5, 10, 10, "adaptive");
  assert.equal(budget.reportPressure("slow", 0), false);
  assert.equal(budget.snapshot("slow").stride, 1);
});

test("restarting an adaptive player resets only its own rate and cooldown", () => {
  const budget = new RecordingBudget();
  const stopFirst = budget.register("first", 30, 1920, 1080, "adaptive");
  const stopSecond = budget.register("second", 30, 1920, 1080, "adaptive");
  budget.reportPressure("first", 5000);
  budget.reportPressure("second", 5000);
  stopFirst();
  assert.equal(budget.snapshot("second").stride, 2);
  budget.register("first", 30, 1920, 1080, "adaptive");
  assert.equal(budget.snapshot("first").stride, 1);
  assert.equal(budget.reportPressure("first", 0), true);
  assert.equal(budget.reportPressure("second", 5500), false);
  stopSecond();
  assert.equal(budget.snapshot("first").stride, 2);
});

test("lookahead shares 192 MiB, respects the per-player limit, and keeps two necessary frames", () => {
  const budget = new RecordingBudget();
  const bytes = 1920 * 1080 * 4;
  const stops = Array.from({ length: 4 }, (_, index) =>
    budget.register(String(index), 30, 1920, 1080),
  );
  for (let index = 0; index < 4; index++)
    assert.equal(budget.snapshot(String(index)).capacity, 6);
  assert.ok(4 * budget.snapshot("0").capacity * bytes <= 192 * 1024 * 1024);
  stops[3]();
  assert.equal(budget.snapshot("0").capacity, 8);
  stops[2]();
  stops[1]();
  assert.equal(budget.snapshot("0").capacity, 12);
  assert.ok(budget.snapshot("0").capacity * bytes <= 96 * 1024 * 1024);
  const small = new RecordingBudget();
  small.register("tiny", 30, 1, 1);
  assert.equal(small.snapshot("tiny").capacity, 48);
  const large = new RecordingBudget();
  large.register("large", 30, 8192, 8192);
  assert.equal(large.snapshot("large").capacity, 2);
});

test("snapshots are immutable and stable, and subscriptions stop after cleanup", () => {
  const budget = new RecordingBudget();
  const inactive = budget.snapshot("first");
  assert.equal(budget.snapshot("other"), inactive);
  assert.ok(Object.isFrozen(inactive));
  let notifications = 0;
  const unsubscribe = budget.subscribe(() => notifications++);
  const stopFirst = budget.register("first", 30, 1920, 1080, "adaptive");
  const first = budget.snapshot("first");
  assert.ok(Object.isFrozen(first));
  assert.equal(notifications, 1);
  assert.equal(budget.snapshot("first"), first);
  const stopSecond = budget.register("second", 30, 1920, 1080);
  assert.equal(budget.snapshot("first"), first);
  assert.equal(notifications, 2);
  unsubscribe();
  budget.reportPressure("first", 0);
  assert.notEqual(budget.snapshot("first"), first);
  assert.equal(notifications, 2);
  stopSecond();
  stopFirst();
  assert.equal(budget.snapshot("first"), inactive);
});

test("replacing a registration preserves stable allocations and ignores an older cleanup", () => {
  const budget = new RecordingBudget();
  const previousCleanup = budget.register("first", 30, 1920, 1080);
  const original = budget.snapshot("first");
  const currentCleanup = budget.register("first", 30, 1920, 1080);
  assert.equal(budget.snapshot("first"), original);
  previousCleanup();
  assert.equal(budget.snapshot("first"), original);
  currentCleanup();
  currentCleanup();
  assert.deepEqual(budget.snapshot("first"), { stride: 1, capacity: 2 });
});

test("invalid registrations leave other allocations unchanged and invalid pressure is ignored", () => {
  const budget = new RecordingBudget();
  budget.register("valid", 30, 1920, 1080, "adaptive");
  const initial = budget.snapshot("valid");
  for (const id of ["", " ", null, 2]) {
    assert.throws(() => budget.register(id as string, 30, 10, 10), TypeError);
  }
  for (const fps of [0, -1, NaN, Infinity, Number.MAX_VALUE]) {
    assert.throws(() => budget.register("invalid", fps, 10, 10), RangeError);
  }
  for (const [width, height] of [
    [0, 1],
    [1, -1],
    [1.5, 2],
    [NaN, 1],
    [1, Infinity],
    [Number.MAX_SAFE_INTEGER, 2],
  ]) {
    assert.throws(
      () => budget.register("invalid", 30, width, height),
      RangeError,
    );
  }
  assert.throws(
    () =>
      budget.register(
        "invalid",
        30,
        10,
        10,
        "unknown" as RecordingPlaybackMode,
      ),
    TypeError,
  );
  for (const now of [-1, NaN, Infinity])
    assert.equal(budget.reportPressure("valid", now), false);
  assert.equal(budget.reportPressure("unknown", 0), false);
  assert.equal(budget.snapshot("valid"), initial);
});
