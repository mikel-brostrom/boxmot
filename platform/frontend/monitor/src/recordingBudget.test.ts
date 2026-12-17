import assert from "node:assert/strict";
import test from "node:test";
import { RecordingBudget } from "./recordingBudget.ts";

test("active players share a 60 FPS ceiling and recover their share when another stops", () => {
  const budget = new RecordingBudget();
  const stopFirst = budget.register("first", 60, 1920, 1080);
  assert.deepEqual(budget.snapshot("first"), { stride: 1, capacity: 12 });
  const stopSecond = budget.register("second", 30, 1920, 1080);
  assert.equal(budget.snapshot("first").stride, 2);
  assert.equal(budget.snapshot("second").stride, 1);
  const stopThird = budget.register("third", 30, 1920, 1080);
  assert.deepEqual(budget.snapshot("first"), { stride: 3, capacity: 8 });
  assert.deepEqual(budget.snapshot("second"), { stride: 2, capacity: 8 });
  assert.deepEqual(budget.snapshot("third"), { stride: 2, capacity: 8 });
  stopThird();
  assert.deepEqual(budget.snapshot("first"), { stride: 2, capacity: 12 });
  stopSecond();
  assert.deepEqual(budget.snapshot("first"), { stride: 1, capacity: 12 });
  stopFirst();
});

test("speed and unequal source rates produce integer strides within the shared ceiling", () => {
  const budget = new RecordingBudget();
  const demands = [120, 25, 2];
  demands.forEach((fps, index) =>
    budget.register(String(index), fps, 640, 480),
  );
  assert.deepEqual(
    demands.map((_, index) => budget.snapshot(String(index)).stride),
    [6, 2, 1],
  );
  const sampled = demands.reduce(
    (sum, fps, index) => sum + fps / budget.snapshot(String(index)).stride,
    0,
  );
  assert.ok(sampled <= 60);
});

for (const rate of [30, 60]) {
  test(`timestamp roundoff near ${rate} FPS does not skip an extra stride before or after pressure`, () => {
    const budget = new RecordingBudget();
    budget.register("exact", rate, 1920, 1080);
    budget.register("rounded", rate + 0.000000000000107, 1920, 1080);
    assert.equal(budget.snapshot("exact").stride, rate / 30);
    assert.equal(budget.snapshot("rounded").stride, rate / 30);
    assert.equal(budget.reportPressure("rounded", 0), true);
    assert.equal(budget.snapshot("exact").stride, rate / 15);
    assert.equal(budget.snapshot("rounded").stride, rate / 15);
  });
}

test("a rate genuinely above the fair share still requires the next stride", () => {
  const budget = new RecordingBudget();
  budget.register("exact", 30, 1920, 1080);
  budget.register("higher", 31, 1920, 1080);
  assert.equal(budget.snapshot("exact").stride, 1);
  assert.equal(budget.snapshot("higher").stride, 2);
});

test("pressure halves actual sampled demand with one cooldown shared by all players", () => {
  const budget = new RecordingBudget();
  budget.register("first", 25, 1920, 1080);
  budget.register("second", 25, 1920, 1080);
  assert.equal(budget.reportPressure("first", 100), true);
  assert.equal(budget.snapshot("first").stride, 2);
  assert.equal(budget.snapshot("second").stride, 2);
  assert.equal(budget.reportPressure("second", 100), false);
  assert.equal(budget.reportPressure("second", 1099), false);
  assert.equal(budget.reportPressure("second", 1100), true);
  assert.equal(budget.snapshot("first").stride, 4);
  assert.equal(budget.snapshot("second").stride, 4);
  // Elapsed time alone never raises the budget and creates another buffering cycle.
  const snapshot = budget.snapshot("first");
  assert.equal(budget.snapshot("first"), snapshot);
  assert.equal(budget.reportPressure("first", 1050), false);
});

test("pressure retains approximately one sampled FPS per player and never exceeds 60 total", () => {
  const budget = new RecordingBudget();
  budget.register("first", 30, 10, 10);
  budget.register("second", 30, 10, 10);
  for (let now = 0; now <= 10000; now += 1000)
    budget.reportPressure("first", now);
  assert.equal(budget.snapshot("first").stride, 30);
  assert.equal(budget.snapshot("second").stride, 30);
  assert.equal(budget.reportPressure("second", 12000), false);

  const many = new RecordingBudget();
  for (let index = 0; index < 64; index++)
    many.register(String(index), 30, 10, 10);
  assert.ok((64 * 30) / many.snapshot("0").stride <= 60);
  assert.equal(many.reportPressure("0", 0), false);
});

test("stopping players redistributes a reduced budget and the last cleanup fully resets it", () => {
  const budget = new RecordingBudget();
  const stopFirst = budget.register("first", 30, 1920, 1080);
  const stopSecond = budget.register("second", 30, 1920, 1080);
  budget.reportPressure("first", 5000);
  assert.equal(budget.snapshot("first").stride, 2);
  stopSecond();
  assert.equal(budget.snapshot("first").stride, 1);
  assert.equal(budget.reportPressure("first", 5500), false);
  stopFirst();
  assert.deepEqual(budget.snapshot("first"), { stride: 1, capacity: 2 });
  budget.register("new", 60, 1920, 1080);
  assert.equal(budget.snapshot("new").stride, 1);
  assert.equal(budget.reportPressure("new", 0), true);
  assert.equal(budget.snapshot("new").stride, 2);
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
  const stopFirst = budget.register("first", 30, 1920, 1080);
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
  budget.register("valid", 30, 1920, 1080);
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
  for (const now of [-1, NaN, Infinity])
    assert.equal(budget.reportPressure("valid", now), false);
  assert.equal(budget.reportPressure("unknown", 0), false);
  assert.equal(budget.snapshot("valid"), initial);
});
