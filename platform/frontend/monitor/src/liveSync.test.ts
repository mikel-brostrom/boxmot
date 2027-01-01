import assert from "node:assert/strict";
import test from "node:test";
import type { Frame } from "./domain.ts";
import { releaseFrame } from "./live.ts";
import { LiveFrameSynchronizer } from "./liveSync.ts";
import type { LiveSyncDelivery } from "./liveSync.ts";

function frame(
  camera: string,
  timestamp: number,
  options: Partial<Frame> = {},
): Frame {
  return {
    id: `${camera}-${timestamp}`,
    camera_id: camera,
    session_id: "session",
    generation: 1,
    frame_index: Math.round(timestamp * 25),
    sample_id: "sample",
    timestamp_s: timestamp,
    captured_at_unix_s: timestamp,
    timestamp_source: "capture",
    width: 360,
    height: 288,
    image: `blob:${camera}-${timestamp}`,
    tracks: [],
    ...options,
  };
}

function clock() {
  let time = 0;
  let nextId = 0;
  const timers = new Map<number, { callback: () => void; at: number }>();
  return {
    now: () => time,
    schedule: ((callback: () => void, delay = 0) => {
      const id = ++nextId;
      timers.set(id, { callback, at: time + delay });
      return id;
    }) as unknown as typeof setTimeout,
    cancel: ((id: number) =>
      timers.delete(id)) as unknown as typeof clearTimeout,
    advance: (amount: number) => {
      const end = time + amount;
      while (true) {
        const next = [...timers.entries()]
          .filter(([, timer]) => timer.at <= end)
          .sort((left, right) => left[1].at - right[1].at)[0];
        if (!next) break;
        time = next[1].at;
        timers.delete(next[0]);
        next[1].callback();
      }
      time = end;
    },
    pending: () => timers.size,
  };
}

function pair(
  options: ConstructorParameters<typeof LiveFrameSynchronizer>[0] = {},
) {
  const timer = clock();
  const released: string[] = [];
  const synchronizer = new LiveFrameSynchronizer({
    ...timer,
    release: (value) => {
      if (value) released.push(value.id);
    },
    ...options,
  });
  const deliveries: { camera: string; value: LiveSyncDelivery }[] = [];
  const a = synchronizer.register("group", "a", (value) =>
    deliveries.push({ camera: "a", value }),
  );
  const b = synchronizer.register("group", "b", (value) =>
    deliveries.push({ camera: "b", value }),
  );
  deliveries.length = 0;
  return { timer, released, synchronizer, deliveries, a, b };
}

test("asymmetric camera rates commit only complete timestamp-aligned batches", () => {
  const state = pair();
  state.a.push(frame("a", 1));
  state.a.push(frame("a", 1.1));
  assert.equal(state.deliveries.length, 0);
  state.b.push(frame("b", 1.05));
  assert.deepEqual(
    state.deliveries.map(({ camera, value }) => [camera, value.frame?.id]),
    [
      ["a", "a-1.1"],
      ["b", "b-1.05"],
    ],
  );
  assert.deepEqual(state.released, ["a-1"]);
  assert.equal(state.deliveries[0].value.status.kind, "aligned");
  assert.deepEqual(
    state.deliveries[0].value.status,
    state.deliveries[1].value.status,
  );
  state.synchronizer.dispose();
  // Ownership of displayed images moved to the camera views, not the queue.
  assert.deepEqual(state.released, ["a-1"]);
  assert.equal(state.timer.pending(), 0);
});

test("out-of-order arrivals can match, but displayed time never moves backwards", () => {
  const state = pair();
  state.a.push(frame("a", 1.3));
  state.a.push(frame("a", 1.1));
  state.b.push(frame("b", 1.12));
  assert.deepEqual(
    state.deliveries.map(({ value }) => value.frame?.id),
    ["a-1.1", "b-1.12"],
  );
  state.a.push(frame("a", 1));
  state.b.push(frame("b", 1.1));
  state.b.push(frame("b", 1.31));
  assert.deepEqual(
    state.deliveries.slice(2).map(({ value }) => value.frame?.id),
    ["a-1.3", "b-1.31"],
  );
  assert.deepEqual(state.released, ["a-1", "b-1.1"]);
  state.synchronizer.dispose();
});

test("mismatched and missing cameras clear as a group instead of showing unrelated moments", () => {
  const state = pair();
  state.a.push(frame("a", 1));
  state.b.push(frame("b", 1.3));
  state.timer.advance(1499);
  assert.equal(state.deliveries.length, 0);
  state.timer.advance(1);
  assert.deepEqual(
    state.deliveries.map(({ value }) => value),
    [
      { frame: null, status: { kind: "waiting" } },
      { frame: null, status: { kind: "waiting" } },
    ],
  );
  assert.deepEqual(state.released.sort(), ["a-1", "b-1.3"]);
  state.a.push(frame("a", 2));
  state.b.push(frame("b", 2.07));
  assert.equal(state.deliveries.at(-1)?.value.status.kind, "aligned");
  state.a.push(frame("a", 2.5));
  state.timer.advance(1500);
  assert.equal(state.deliveries.at(-1)?.value.frame, null);
  assert.equal(state.deliveries.at(-2)?.value.frame, null);
  assert.ok(state.released.includes("a-2.5"));
  state.synchronizer.dispose();
});

test("offscreen removal restores independent playback and disconnect owns no displayed URLs", () => {
  const state = pair();
  state.a.push(frame("a", 1));
  state.b.disconnect();
  state.a.push(frame("a", 2));
  assert.deepEqual(state.deliveries.at(-1)?.value, {
    frame: frame("a", 2),
    status: { kind: "independent" },
  });
  assert.deepEqual(state.released, ["a-1"]);
  state.b.push(frame("b", 2));
  assert.ok(state.released.includes("b-2"));
  state.a.disconnect();
  assert.equal(state.timer.pending(), 0);
  state.synchronizer.dispose();
});

test("session changes discard buffered old-generation frames and clear both views", () => {
  const state = pair();
  state.a.push(frame("a", 1));
  state.b.push(frame("b", 1.01));
  state.b.push(frame("b", 1.5));
  state.a.push(frame("a", 2, { generation: 2 }));
  assert.ok(state.released.includes("b-1.5"));
  assert.equal(state.deliveries.at(-1)?.value.status.kind, "waiting");
  assert.equal(state.deliveries.at(-2)?.value.frame, null);
  state.b.push(frame("b", 2.01));
  assert.deepEqual(
    state.deliveries.slice(-2).map(({ value }) => value.frame?.id),
    ["a-2", "b-2.01"],
  );
  state.synchronizer.dispose();
});

test("frame-count and shared byte budgets release every discarded or abandoned image once", () => {
  const state = pair({ maxFramesPerCamera: 2, maxBytes: 10 });
  for (const timestamp of [1, 2, 3]) state.a.push(frame("a", timestamp));
  assert.deepEqual(state.released, ["a-1"]);
  state.a.push(
    frame("a", 4, {
      width: 1,
      height: 1,
      live_blob: new Blob([new Uint8Array(6)]),
    }),
  );
  state.timer.advance(1);
  state.b.push(
    frame("b", 9, {
      width: 1,
      height: 1,
      live_blob: new Blob([new Uint8Array(6)]),
    }),
  );
  assert.ok(state.released.includes("a-4"));
  state.synchronizer.dispose();
  assert.deepEqual([...state.released].sort(), [
    "a-1",
    "a-2",
    "a-3",
    "a-4",
    "b-9",
  ]);
  state.a.push(frame("a", 10));
  assert.equal(state.released.at(-1), "a-10");
  assert.equal(state.timer.pending(), 0);
});

test("groups never synchronize with one another and duplicate submissions are discarded", () => {
  const state = pair();
  const other: LiveSyncDelivery[] = [];
  const c = state.synchronizer.register("elsewhere", "c", (value) =>
    other.push(value),
  );
  c.push(frame("c", 1));
  state.a.push(frame("a", 1));
  state.a.push(frame("a", 1));
  assert.equal(state.deliveries.length, 0);
  assert.equal(other.at(-1)?.status.kind, "independent");
  assert.deepEqual(state.released, ["a-1"]);
  state.b.push(frame("wrong-camera", 1));
  assert.ok(state.released.includes("wrong-camera-1"));
  state.synchronizer.dispose();
});

test("queued blob URLs are revoked on cleanup while delivered URLs remain owned by their view", async () => {
  const state = pair({ release: releaseFrame });
  const blob = new Blob(["image"], { type: "image/jpeg" });
  const queued = frame("a", 1, {
    live_blob: blob,
    image: URL.createObjectURL(blob),
  });
  state.a.push(queued);
  assert.equal((await fetch(queued.image)).status, 200);
  state.synchronizer.dispose();
  await assert.rejects(fetch(queued.image));
  const deliveries: LiveSyncDelivery[] = [];
  const member = state.synchronizer.register("group", "a", (value) =>
    deliveries.push(value),
  );
  const displayed = frame("a", 2, {
    live_blob: blob,
    image: URL.createObjectURL(blob),
  });
  member.push(displayed);
  state.synchronizer.dispose();
  assert.equal((await fetch(displayed.image)).status, 200);
  releaseFrame(displayed);
});

test("4K overlay coordinates can use a small decoded preview within the memory budget", () => {
  const state = pair();
  const options = { decodedSize: { width: 640, height: 360 } };
  for (const [member, camera] of [
    [state.a, "a"],
    [state.b, "b"],
  ] as const) {
    member.push(
      frame(camera, 1, {
        width: 3840,
        height: 2160,
        live_blob: new Blob([new Uint8Array(100)]),
      }),
      options,
    );
  }
  assert.equal(state.deliveries.length, 2);
  assert.ok(
    state.deliveries.every(({ value }) => value.status.kind === "aligned"),
  );
  assert.equal(state.deliveries[0].value.frame?.width, 3840);
  assert.equal(state.deliveries[0].value.frame?.height, 2160);
  state.synchronizer.dispose();
});

test("oversized or invalid decoded previews are rejected without evicting valid waiting frames", () => {
  const state = pair();
  state.a.push(frame("a", 1));
  for (const [index, dimensions] of [
    { width: 3840, height: 2160 },
    { width: 0, height: 360 },
    { width: Infinity, height: 360 },
    { width: 640.5, height: 360 },
  ].entries()) {
    state.b.push(
      frame("b", 1, {
        id: `invalid-${index}`,
        live_blob: new Blob([new Uint8Array(100)]),
      }),
      { decodedSize: dimensions },
    );
  }
  assert.equal(state.deliveries.length, 0);
  assert.deepEqual(state.released, [
    "invalid-0",
    "invalid-1",
    "invalid-2",
    "invalid-3",
  ]);
  state.b.push(frame("b", 1.01));
  assert.equal(state.deliveries.length, 2);
  state.synchronizer.dispose();
});

test("a nearly expired queued frame cannot join a later-arriving camera frame", () => {
  const state = pair();
  state.a.push(frame("a", 1), { remainingFreshnessMs: 40 });
  state.timer.advance(41);
  assert.deepEqual(state.released, ["a-1"]);
  state.b.push(frame("b", 1.04), { remainingFreshnessMs: 1000 });
  assert.equal(state.deliveries.length, 0);
  state.a.push(frame("a", 1.08), { remainingFreshnessMs: 1000 });
  assert.equal(state.deliveries.length, 2);
  state.synchronizer.dispose();
});

test("the earliest frame freshness deadline expires the complete displayed pair", () => {
  const state = pair();
  state.a.push(frame("a", 1), { remainingFreshnessMs: 40 });
  state.b.push(frame("b", 1.04), { remainingFreshnessMs: 1000 });
  assert.equal(state.deliveries.length, 2);
  state.timer.advance(39);
  assert.equal(state.deliveries.length, 2);
  state.timer.advance(1);
  assert.deepEqual(
    state.deliveries.slice(2).map(({ value }) => value),
    [
      { frame: null, status: { kind: "waiting" } },
      { frame: null, status: { kind: "waiting" } },
    ],
  );
  state.a.push(frame("a", 2), { remainingFreshnessMs: -1 });
  assert.deepEqual(state.released, ["a-2"]);
  state.synchronizer.dispose();
});

test("default browser timers keep their global receiver when called from the coordinator", () => {
  const timer = clock();
  const originalSchedule = globalThis.setTimeout;
  const originalCancel = globalThis.clearTimeout;
  let schedules = 0;
  let cancellations = 0;
  globalThis.setTimeout = function (
    this: unknown,
    ...args: Parameters<typeof setTimeout>
  ) {
    assert.equal(this, globalThis);
    schedules++;
    return timer.schedule(...args);
  } as typeof setTimeout;
  globalThis.clearTimeout = function (
    this: unknown,
    ...args: Parameters<typeof clearTimeout>
  ) {
    assert.equal(this, globalThis);
    cancellations++;
    return timer.cancel(...args);
  } as typeof clearTimeout;
  let synchronizer: LiveFrameSynchronizer | undefined;
  try {
    synchronizer = new LiveFrameSynchronizer({
      now: timer.now,
      release: () => undefined,
    });
    const a = synchronizer.register("group", "a", () => undefined);
    const b = synchronizer.register("group", "b", () => undefined);
    a.push(frame("a", 1));
    b.push(frame("b", 1.04));
    assert.ok(schedules >= 2);
    assert.ok(cancellations >= 1);
    timer.advance(1500);
    assert.equal(timer.pending(), 0);
  } finally {
    try {
      synchronizer?.dispose();
    } finally {
      globalThis.setTimeout = originalSchedule;
      globalThis.clearTimeout = originalCancel;
    }
  }
});
