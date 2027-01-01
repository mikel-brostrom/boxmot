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
  decode: (src: string) => Promise<void> = () => Promise.resolve(),
) {
  const previousWindow = globalThis.window;
  const previousImage = globalThis.Image;
  globalThis.window = {
    location: { href: "http://monitor.test/", origin: "http://monitor.test" },
  } as Window;
  globalThis.Image = class {
    src = "";
    decode() {
      return decode(this.src);
    }
  } as unknown as typeof Image;
  setSession({
    enabled: false,
    authenticated: true,
    user: null,
    csrf_token: null,
  });
  const created: string[] = [];
  const revoked: string[] = [];
  const createURL = URL.createObjectURL.bind(URL);
  const revokeURL = URL.revokeObjectURL.bind(URL);
  context.mock.method(URL, "createObjectURL", (blob: Blob) => {
    const url = createURL(blob);
    created.push(url);
    return url;
  });
  context.mock.method(URL, "revokeObjectURL", (url: string) => {
    revoked.push(url);
    revokeURL(url);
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
  return { buffer, requests, created, revoked };
}

const startOf = (path: string) =>
  Number(new URL(path, "http://monitor.test").searchParams.get("start"));

const imageResponse = () => new Response(new Blob(["image"]));
const respondWithFrames = (path: string) =>
  path.startsWith("/images/") ? imageResponse() : json(page(startOf(path)));
const imageIndices = (requests: { path: string }[]) =>
  requests
    .filter(({ path }) => path.startsWith("/images/"))
    .map(({ path }) => Number(path.slice("/images/".length)));

async function settled(predicate: () => boolean): Promise<void> {
  for (let turn = 0; turn < 20 && !predicate(); turn++) await nextTurn();
  assert.ok(predicate(), "Expected queued buffer work to settle.");
}

test("worker lookahead retains compressed images and promotes a cached SVG frame only once", async (context) => {
  const pending = deferred<void>();
  let decodes = 0;
  const { buffer, requests, created } = setup(
    context,
    respondWithFrames,
    () => {
      decodes++;
      return pending.promise;
    },
  );
  buffer.setCapacity(2);
  buffer.setDecodeImages(false);
  await buffer.prepare(0, 10, 1);
  const compressed = buffer.ready(0)!;
  assert.ok(compressed.live_blob instanceof Blob);
  assert.equal(buffer.isDecoded(compressed), false);
  assert.equal(decodes, 0);
  assert.deepEqual(imageIndices(requests), [0, 1]);
  assert.equal(created.length, 2);

  buffer.setDecodeImages(true);
  assert.equal(buffer.ready(0), undefined);
  const first = buffer.frame(0),
    second = buffer.frame(0);
  await settled(() => decodes === 1);
  assert.equal(buffer.ready(0), undefined);
  assert.equal(buffer.decodeLimited(0), true);
  pending.resolve();
  assert.equal(await first, compressed);
  assert.equal(await second, compressed);
  assert.equal(buffer.ready(0), compressed);
  assert.equal(buffer.isDecoded(compressed), true);
  assert.equal(await buffer.frame(0), compressed);
  assert.equal(decodes, 1);
  assert.deepEqual(imageIndices(requests), [0, 1]);
  assert.equal(created.length, 2);
});

test("switching to SVG while an encoded request is arriving waits for decoding", async (context) => {
  const response = deferred<Response>(),
    decode = deferred<void>();
  let decoding = false;
  const { buffer, requests } = setup(
    context,
    (path) =>
      path.startsWith("/images/") ? response.promise : respondWithFrames(path),
    () => {
      decoding = true;
      return decode.promise;
    },
  );
  buffer.setDecodeImages(false);
  const result = buffer.frame(5);
  await settled(() => imageIndices(requests).length === 1);
  buffer.setDecodeImages(true);
  response.resolve(imageResponse());
  await settled(() => decoding);
  assert.equal(buffer.ready(5), undefined);
  decode.resolve();
  const ready = await result;
  assert.equal(buffer.ready(5), ready);
  assert.equal(buffer.isDecoded(ready), true);
});

test("failed cached-image promotion releases its URL and a retry fetches a fresh image", async (context) => {
  let decodes = 0;
  const { buffer, requests, revoked } = setup(
    context,
    respondWithFrames,
    async () => {
      if (++decodes === 1) throw new Error("Invalid image");
    },
  );
  buffer.setDecodeImages(false);
  const compressed = await buffer.frame(3);
  buffer.setDecodeImages(true);
  await assert.rejects(buffer.frame(3), /Invalid image/);
  assert.equal(buffer.ready(3), undefined);
  assert.equal(revoked.filter((url) => url === compressed.image).length, 1);
  const retried = await buffer.frame(3);
  assert.notEqual(retried.image, compressed.image);
  assert.equal(buffer.ready(3), retried);
  assert.equal(buffer.isDecoded(retried), true);
  assert.deepEqual(imageIndices(requests), [3, 3]);
});

test("disposing a buffer during promotion cannot publish or retain the decoded image", async (context) => {
  const pending = deferred<void>();
  let decoding = false;
  const { buffer, revoked } = setup(context, respondWithFrames, () => {
    decoding = true;
    return pending.promise;
  });
  buffer.setDecodeImages(false);
  const compressed = await buffer.frame(2);
  buffer.setDecodeImages(true);
  const result = buffer.frame(2);
  await settled(() => decoding);
  buffer.dispose();
  pending.resolve();
  await assert.rejects(result, { name: "AbortError" });
  assert.equal(buffer.ready(2), undefined);
  assert.equal(buffer.isDecoded(compressed), false);
  assert.equal(revoked.filter((url) => url === compressed.image).length, 1);
});

test("sampled playback requests only display images while preserving complete metadata history", async (context) => {
  const { buffer, requests } = setup(context, respondWithFrames);
  buffer.setCapacity(4);
  await buffer.prepare(10, 100, 3, 3);
  assert.deepEqual(imageIndices(requests), [10, 13, 16, 19]);
  assert.equal(buffer.ready(12), undefined);
  const before = requests.length;
  const history = await buffer.history(19, new AbortController().signal);
  assert.deepEqual(
    history.map((row) => row.frame_index),
    Array.from({ length: 20 }, (_, index) => index),
  );
  assert.equal(requests.length, before);
});

test("an exact seek loads an unsampled frame and keeps the displayed image until replacement", async (context) => {
  const { buffer, requests, revoked } = setup(context, respondWithFrames);
  buffer.setCapacity(4);
  await buffer.prepare(0, 40, 3, 4);
  assert.deepEqual(imageIndices(requests), [0, 4, 8, 12]);
  const displayed = buffer.ready(0)!;
  buffer.pin(0);
  buffer.prefetch(5, 6);
  const sought = await buffer.frame(5);
  assert.equal(sought.frame_index, 5);
  assert.equal(imageIndices(requests).at(-1), 5);
  assert.equal(buffer.ready(0), displayed);
  assert.equal(revoked.includes(displayed.image), false);
  buffer.pin(5);
  buffer.prefetch(5, 6);
  await settled(() => revoked.includes(displayed.image));
  assert.equal(buffer.ready(0), undefined);
});

test("sampled lookahead includes the exact final frame without exceeding its image budget", async (context) => {
  const { buffer, requests } = setup(context, respondWithFrames);
  buffer.setCapacity(4);
  await buffer.prepare(8, 16, 3, 3);
  assert.deepEqual(imageIndices(requests), [8, 11, 14, 15]);
  assert.equal(buffer.ready(15)?.frame_index, 15);
  assert.equal(buffer.ready(16), undefined);
});

test("a pinned frame consumes a slot rather than exceeding the sampled lookahead budget", async (context) => {
  const { buffer, requests } = setup(context, respondWithFrames);
  buffer.setCapacity(3);
  await buffer.frame(0);
  buffer.pin(0);
  await buffer.prepare(8, 16, 3, 3);
  assert.deepEqual(imageIndices(requests), [0, 8, 11]);
  assert.equal(buffer.ready(0)?.frame_index, 0);
  assert.equal(buffer.ready(14), undefined);
  assert.equal(buffer.ready(15), undefined);
});

test("shrinking the image budget immediately releases obsolete decoded images and preserves the pin", async (context) => {
  const { buffer, revoked } = setup(context, respondWithFrames);
  buffer.setCapacity(6);
  await buffer.prepare(0, 100, 5);
  buffer.pin(0);
  const pin = buffer.ready(0)!;
  const obsolete = [2, 3, 4, 5].map((index) => buffer.ready(index)!.image);
  buffer.setCapacity(2);
  assert.equal(buffer.capacity, 2);
  await settled(() => obsolete.every((url) => revoked.includes(url)));
  assert.equal(buffer.ready(0), pin);
  assert.equal(revoked.includes(pin.image), false);
  assert.equal(buffer.ready(1)?.frame_index, 1);
  for (const index of [2, 3, 4, 5])
    assert.equal(buffer.ready(index), undefined);
});

test("shrinking the budget aborts obsolete image requests and prevents queued images from starting", async (context) => {
  const pending = new Map<number, ReturnType<typeof deferred<Response>>>();
  const { buffer, requests } = setup(context, (path, signal) => {
    if (!path.startsWith("/images/")) return json(page(startOf(path)));
    const index = Number(path.slice("/images/".length));
    if (index === 0) return imageResponse();
    const response = deferred<Response>();
    pending.set(index, response);
    signal.addEventListener(
      "abort",
      () => response.reject(new DOMException("Aborted", "AbortError")),
      { once: true },
    );
    return response.promise;
  });
  buffer.setCapacity(6);
  buffer.prefetch(0, 100);
  await settled(() => Boolean(buffer.ready(0)) && pending.has(4));
  buffer.pin(0);
  buffer.setCapacity(2);
  await nextTurn();
  for (const request of requests) {
    if (/\/images\/[234]$/.test(request.path))
      assert.equal(request.signal.aborted, true);
  }
  assert.equal(imageIndices(requests).includes(5), false);
  assert.equal(
    requests.find(({ path }) => path === "/images/1")?.signal.aborted,
    false,
  );
  pending.get(1)!.resolve(imageResponse());
  assert.equal((await buffer.frame(1)).frame_index, 1);
  assert.equal(buffer.ready(0)?.frame_index, 0);
  assert.equal(buffer.ready(2), undefined);
});

test("decode pressure applies only while a requested image is actually decoding", async (context) => {
  const decode = deferred<void>();
  const { buffer, created } = setup(
    context,
    respondWithFrames,
    () => decode.promise,
  );
  const loading = buffer.frame(0);
  await settled(() => created.length === 1);
  assert.equal(buffer.decodeLimited(0), true);
  assert.equal(buffer.decodeLimited(1), false);
  assert.equal(buffer.ready(0), undefined);
  decode.resolve();
  await loading;
  assert.equal(buffer.decodeLimited(0), false);
});

test("an already decoded frame is not decode limited by other active images", async (context) => {
  const decodes: ReturnType<typeof deferred<void>>[] = [];
  let first = true;
  const { buffer } = setup(context, respondWithFrames, () => {
    if (first) {
      first = false;
      return Promise.resolve();
    }
    const decoding = deferred<void>();
    decodes.push(decoding);
    return decoding.promise;
  });
  context.after(() => {
    for (const decoding of decodes) decoding.resolve();
  });
  buffer.setCapacity(5);
  buffer.prefetch(0, 100);
  await settled(() => Boolean(buffer.ready(0)) && decodes.length === 4);
  assert.equal(buffer.decodeLimited(0), false);
  assert.equal(buffer.decodeLimited(1), true);
});

test("discarded pending decodes release their URLs after a budget shrink and cannot refill the cache", async (context) => {
  const decodes: ReturnType<typeof deferred<void>>[] = [];
  let first = true;
  const { buffer, requests, created, revoked } = setup(
    context,
    respondWithFrames,
    () => {
      if (first) {
        first = false;
        return Promise.resolve();
      }
      const decoding = deferred<void>();
      decodes.push(decoding);
      return decoding.promise;
    },
  );
  context.after(() => {
    for (const decoding of decodes) decoding.resolve();
  });
  buffer.setCapacity(5);
  buffer.prefetch(0, 100);
  await settled(() => Boolean(buffer.ready(0)) && decodes.length === 4);
  const pin = buffer.ready(0)!;
  buffer.pin(0);
  buffer.setCapacity(2);
  for (const decoding of decodes) decoding.resolve();
  const next = await buffer.frame(1);
  await settled(() => revoked.length === 3);
  assert.deepEqual(
    created.filter((url) => !revoked.includes(url)),
    [pin.image, next.image],
  );
  for (const index of [2, 3, 4]) {
    assert.equal(buffer.ready(index), undefined);
    assert.equal(
      requests.find(({ path }) => path === `/images/${index}`)?.signal.aborted,
      true,
    );
  }
});

for (const allDecoding of [false, true]) {
  test(`queued images report decode pressure only when every occupied slot is decoding (${allDecoding ? "all decode" : "mixed network/decode"})`, async (context) => {
    const decodes: ReturnType<typeof deferred<void>>[] = [];
    const { buffer, requests } = setup(
      context,
      (path, signal) => {
        if (!path.startsWith("/images/")) return json(page(startOf(path)));
        if (allDecoding || path === "/images/0") return imageResponse();
        return new Promise<Response>((_resolve, reject) => {
          signal.addEventListener(
            "abort",
            () => reject(new DOMException("Aborted", "AbortError")),
            { once: true },
          );
        });
      },
      () => {
        const decoding = deferred<void>();
        decodes.push(decoding);
        return decoding.promise;
      },
    );
    context.after(() => {
      for (const decoding of decodes) decoding.resolve();
    });
    buffer.setCapacity(5);
    buffer.prefetch(0, 100);
    await settled(
      () =>
        decodes.length === (allDecoding ? 4 : 1) &&
        imageIndices(requests).length === 4,
    );
    assert.equal(buffer.decodeLimited(0), true);
    assert.equal(buffer.decodeLimited(4), allDecoding);
    if (!allDecoding) assert.equal(buffer.decodeLimited(1), false);
    assert.equal(imageIndices(requests).includes(4), false);
  });
}

test("disposing a buffer prevents new playback work and releases decoded images", async (context) => {
  const { buffer, requests, created, revoked } = setup(
    context,
    respondWithFrames,
  );
  await buffer.frame(0);
  buffer.dispose();
  const before = requests.length;
  await assert.rejects(buffer.frame(1), { name: "AbortError" });
  await assert.rejects(buffer.prepare(2, 100, 3, 2), { name: "AbortError" });
  buffer.prefetch(20, 100, 2);
  await nextTurn();
  assert.equal(requests.length, before);
  assert.equal(buffer.ready(0), undefined);
  assert.ok(created.every((url) => revoked.includes(url)));
});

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
