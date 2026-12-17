import assert from "node:assert/strict";
import test from "node:test";
import type { TestContext } from "node:test";
import { setSession } from "./auth.ts";
import type { Frame } from "./domain.ts";
import { RecordingBuffer, RESULT_PAGE_SIZE } from "./recordingPlayback.ts";
import { TRAJECTORY_LENGTH } from "./trajectories.ts";

const frame = (index: number, run = "run-a"): Frame => ({
  id: `frame-${index}`,
  camera_id: "camera-a",
  session_id: run,
  generation: 1,
  frame_index: index,
  sample_id: `sample-${index}`,
  timestamp_s: index / 30,
  captured_at_unix_s: 1700000000 + index / 30,
  timestamp_source: "recording",
  width: 640,
  height: 480,
  image: `/images/${index}`,
  tracks: [
    {
      track_id: 7,
      class_id: 0,
      geometry_mode: "aabb",
      geometry: [index, 0, index + 10, 10],
      score: 0.9,
      attributes: null,
    },
  ],
});

const page = (start: number, count = RESULT_PAGE_SIZE, run = "run-a") =>
  Array.from({ length: count }, (_, offset) => frame(start + offset, run));
const json = (frames: Frame[]) =>
  new Response(JSON.stringify({ frames }), {
    headers: { "Content-Type": "application/json" },
  });
const nextTurn = () => new Promise<void>((resolve) => setImmediate(resolve));

function deferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (reason: unknown) => void;
  const promise = new Promise<T>((yes, no) => {
    resolve = yes;
    reject = no;
  });
  return { promise, resolve, reject };
}

function setup(
  context: TestContext,
  respond: (path: string, signal: AbortSignal) => Promise<Response> | Response,
) {
  const previousWindow = globalThis.window;
  const previousImage = globalThis.Image;
  globalThis.window = {
    location: { href: "http://monitor.test/", origin: "http://monitor.test" },
  } as Window;
  globalThis.Image = class {
    src = "";
    decode() {
      return Promise.resolve();
    }
  } as unknown as typeof Image;
  setSession({
    enabled: false,
    authenticated: true,
    user: null,
    csrf_token: null,
  });
  const requests: { path: string; signal: AbortSignal }[] = [];
  context.mock.method(
    globalThis,
    "fetch",
    async (input: string, options: RequestInit) => {
      const request = {
        path: String(input),
        signal: options.signal as AbortSignal,
      };
      requests.push(request);
      return respond(request.path, request.signal);
    },
  );
  context.after(() => {
    globalThis.window = previousWindow;
    globalThis.Image = previousImage;
  });
  const buffer = new RecordingBuffer("camera-a", "run-a", 640, 480);
  context.after(() => buffer.dispose());
  return { buffer, requests };
}

const startOf = (path: string) =>
  Number(new URL(path, "http://monitor.test").searchParams.get("start"));

test("trajectory history includes exactly the preceding window, without image requests", async (context) => {
  const { buffer, requests } = setup(context, (path) => {
    assert.match(path, /\/recording-runs\/run-a\/frames\?/);
    return json(page(startOf(path)));
  });
  const rows = await buffer.history(139, new AbortController().signal);
  assert.equal(rows.length, TRAJECTORY_LENGTH);
  assert.deepEqual(
    rows.map((row) => row.frame_index),
    Array.from({ length: 50 }, (_, index) => 90 + index),
  );
  assert.equal(requests.length, 1);
  assert.equal(startOf(requests[0].path), 90);
  assert.ok(rows.every((row) => !("image" in row) && !("live_blob" in row)));
  assert.equal(buffer.ready(139), undefined);
});

test("cached metadata covers continuous playback without a history request per frame", async (context) => {
  const { buffer, requests } = setup(context, (path) =>
    json(page(startOf(path))),
  );
  await buffer.history(139, new AbortController().signal);
  for (let index = 140; index <= 209; index++) {
    const rows = buffer.historyReady(index);
    assert.equal(rows?.length, 50);
    assert.equal(rows?.[0].frame_index, index - 49);
    assert.equal(rows?.at(-1)?.frame_index, index);
  }
  assert.equal(requests.length, 1);
  await buffer.history(210, new AbortController().signal);
  assert.equal(requests.length, 2);
  assert.equal(startOf(requests[1].path), 210);
});

test("history follows backward seeks and frame skips without future points", async (context) => {
  const { buffer } = setup(context, (path) => json(page(startOf(path))));
  await buffer.history(250, new AbortController().signal);
  buffer.clearHistory();
  const backward = await buffer.history(12, new AbortController().signal);
  assert.deepEqual(
    backward.map((row) => row.frame_index),
    Array.from({ length: 13 }, (_, index) => index),
  );
  const skipped = await buffer.history(400, new AbortController().signal);
  assert.equal(skipped[0].frame_index, 351);
  assert.equal(skipped.at(-1)?.frame_index, 400);
  assert.ok(skipped.every((row) => row.session_id === "run-a"));
});

test("byte-short metadata pages advance through the entire requested window", async (context) => {
  const { buffer, requests } = setup(context, (path) =>
    json(page(startOf(path), 2)),
  );
  const rows = await buffer.history(70, new AbortController().signal);
  assert.deepEqual(
    rows.map((row) => row.frame_index),
    Array.from({ length: 50 }, (_, index) => 21 + index),
  );
  assert.deepEqual(
    requests.map(({ path }) => startOf(path)),
    Array.from({ length: 25 }, (_, index) => 21 + index * 2),
  );
  assert.equal(buffer.historyReady(70)?.length, 50);
});

test("pending playback metadata serves history and history cancellation preserves playback", async (context) => {
  const metadata = deferred<Response>();
  const { buffer, requests } = setup(context, (path) =>
    path.startsWith("/images/")
      ? new Response(new Blob(["image"]))
      : metadata.promise,
  );
  const image = buffer.frame(10);
  await nextTurn();
  const controller = new AbortController();
  const history = buffer.history(10, controller.signal);
  await nextTurn();
  assert.equal(requests.length, 1);
  controller.abort();
  await assert.rejects(history, { name: "AbortError" });
  assert.equal(requests[0].signal.aborted, false);
  metadata.resolve(json(page(0)));
  const ready = await image;
  assert.equal(ready.frame_index, 10);
  assert.equal(
    requests.filter(({ path }) => !path.startsWith("/images/")).length,
    1,
  );
  const rows = buffer.historyReady(10);
  assert.equal(rows?.length, 11);
  assert.ok(rows?.every((row) => !("image" in row) && !("live_blob" in row)));
});

test("already cached playback pages provide history without another HTTP request", async (context) => {
  const { buffer, requests } = setup(context, (path) =>
    path.startsWith("/images/")
      ? new Response(new Blob(["image"]))
      : json(page(startOf(path))),
  );
  await buffer.frame(75);
  const before = requests.length;
  assert.equal(
    (await buffer.history(75, new AbortController().signal)).length,
    50,
  );
  assert.equal(requests.length, before);
});

test("disabling history aborts its requests and late responses cannot refill its cache", async (context) => {
  const response = deferred<Response>();
  const { buffer, requests } = setup(context, () => response.promise);
  const history = buffer.history(90, new AbortController().signal);
  await nextTurn();
  buffer.clearHistory();
  await assert.rejects(history, { name: "AbortError" });
  assert.equal(requests[0].signal.aborted, true);
  response.resolve(json(page(41)));
  await nextTurn();
  assert.equal(buffer.historyReady(90), undefined);
});

test("a new history request supersedes a pending seek even if the old response arrives late", async (context) => {
  const old = deferred<Response>();
  const { buffer, requests } = setup(context, (path) =>
    startOf(path) === 0 ? old.promise : json(page(startOf(path))),
  );
  const first = buffer.history(10, new AbortController().signal);
  await nextTurn();
  const rejected = assert.rejects(first, { name: "AbortError" });
  const selected = await buffer.history(220, new AbortController().signal);
  await rejected;
  assert.equal(requests[0].signal.aborted, true);
  assert.equal(selected.at(-1)?.frame_index, 220);
  old.resolve(json(page(0)));
  await nextTurn();
  assert.equal(buffer.historyReady(220)?.[0].frame_index, 171);
});

test("history failure can recover without making the recording buffer unusable", async (context) => {
  let fail = true;
  const { buffer } = setup(context, (path) => {
    if (fail) return new Response("unavailable", { status: 503 });
    if (path.startsWith("/images/")) return new Response(new Blob(["image"]));
    return json(page(startOf(path)));
  });
  await assert.rejects(
    buffer.history(10, new AbortController().signal),
    /Saved tracking results/,
  );
  fail = false;
  assert.equal(
    (await buffer.history(10, new AbortController().signal)).length,
    11,
  );
  assert.equal((await buffer.frame(10)).frame_index, 10);
});

test("missing rows and mismatched camera or run metadata never become trajectory history", async (context) => {
  let mode = "missing";
  const { buffer } = setup(context, (path) => {
    const rows = mode === "missing" ? [] : page(startOf(path));
    if (mode === "run") rows[0].session_id = "other-run";
    if (mode === "camera") rows[0].camera_id = "other-camera";
    return json(rows);
  });
  await assert.rejects(
    buffer.history(4, new AbortController().signal),
    /unavailable/,
  );
  mode = "run";
  await assert.rejects(
    buffer.history(4, new AbortController().signal),
    /does not match/,
  );
  mode = "camera";
  await assert.rejects(
    buffer.history(4, new AbortController().signal),
    /does not match/,
  );
  assert.equal(buffer.historyReady(4), undefined);
});

test("disposed buffers and cancelled callers cannot start additional history requests", async (context) => {
  const { buffer, requests } = setup(context, (path) =>
    json(page(startOf(path))),
  );
  const controller = new AbortController();
  controller.abort();
  await assert.rejects(buffer.history(1, controller.signal), {
    name: "AbortError",
  });
  buffer.dispose();
  await assert.rejects(buffer.history(1, new AbortController().signal), {
    name: "AbortError",
  });
  assert.equal(buffer.historyReady(1), undefined);
  assert.equal(requests.length, 0);
});
