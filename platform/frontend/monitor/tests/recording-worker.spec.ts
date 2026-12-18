import { expect, test, type Page } from "@playwright/test";
import { deflateSync } from "node:zlib";
import { openSession } from "./session";
import { openWorkspace } from "./navigation";

const camera = "worker-camera";
const frameCount = 120;
const color = (run: string, index: number) => [
  20 + index,
  run === "run-new" ? 100 : 170,
  35,
];

/** A solid, uniquely colored source image makes canvas/image identity observable. */
function png(run: string, index: number): Buffer {
  const chunk = (name: string, data: Buffer) => {
    const body = Buffer.concat([Buffer.from(name), data]);
    let crc = 0xffffffff;
    for (const byte of body) {
      crc ^= byte;
      for (let bit = 0; bit < 8; bit++)
        crc = (crc >>> 1) ^ (crc & 1 ? 0xedb88320 : 0);
    }
    const size = Buffer.alloc(4),
      checksum = Buffer.alloc(4);
    size.writeUInt32BE(data.length);
    checksum.writeUInt32BE((crc ^ 0xffffffff) >>> 0);
    return Buffer.concat([size, body, checksum]);
  };
  const header = Buffer.alloc(13);
  header.writeUInt32BE(1, 0);
  header.writeUInt32BE(1, 4);
  header[8] = 8;
  header[9] = 2;
  return Buffer.concat([
    Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]),
    chunk("IHDR", header),
    chunk("IDAT", deflateSync(Buffer.from([0, ...color(run, index)]))),
    chunk("IEND", Buffer.alloc(0)),
  ]);
}

async function fixture(
  page: Page,
  failure: "none" | "unsupported" | "worker-error" = "none",
) {
  const state = { writes: [] as string[], errors: [] as string[] };
  page.on("pageerror", (error) => state.errors.push(error.message));
  await page.addInitScript(
    ({ failure }) => {
      const probe = ((window as any).workerProbe = {
        created: [] as number[],
        terminated: [] as number[],
        requests: [] as any[],
        presentations: [] as any[],
        commits: [] as { worker: number; index: number; color: number[] }[],
        pairingErrors: [] as string[],
        images: [] as { run: string; index: number }[],
        decodes: [] as { run: string; index: number }[],
        failedFrames: [] as number[],
        holdDecode: false,
        releaseDecodes: [] as (() => void)[],
        delay: 0,
        fail: failure === "worker-error",
      });
      if (failure === "unsupported") {
        Object.defineProperty(window, "Worker", {
          value: undefined,
          configurable: true,
        });
        return;
      }
      const NativeWorker = window.Worker;
      const bitmapScenes = new WeakMap<
        ImageBitmap,
        { worker: number; id: number; trajectoryIds: number[] }
      >();
      const transferBitmap =
        ImageBitmapRenderingContext.prototype.transferFromImageBitmap;
      ImageBitmapRenderingContext.prototype.transferFromImageBitmap = function (
        bitmap,
      ) {
        const scene = bitmap && bitmapScenes.get(bitmap);
        if (scene) probe.presentations.push(scene);
        transferBitmap.call(this, bitmap);
      };
      const sources = new WeakMap<Blob, { run: string; index: number }>();
      const urls = new Map<string, { run: string; index: number }>();
      const originalFetch = window.fetch;
      window.fetch = async (input, options) => {
        const response = await originalFetch(input, options);
        const match = String(input).match(
          /\/api\/recordings\/(run-new|run-old)\/frames\/(\d+)$/,
        );
        if (match) {
          probe.images.push({ run: match[1], index: Number(match[2]) });
          const blob = response.blob.bind(response);
          response.blob = async () => {
            const value = await blob();
            sources.set(value, { run: match[1], index: Number(match[2]) });
            return value;
          };
        }
        return response;
      };
      const create = URL.createObjectURL;
      URL.createObjectURL = (blob) => {
        const url = create(blob),
          source = sources.get(blob as Blob);
        if (source) urls.set(url, source);
        return url;
      };
      const decode = HTMLImageElement.prototype.decode;
      HTMLImageElement.prototype.decode = async function () {
        const source = urls.get(this.src);
        if (source) {
          probe.decodes.push(source);
          if (probe.holdDecode)
            await new Promise<void>((resolve) =>
              probe.releaseDecodes.push(resolve),
            );
        }
        return decode.call(this);
      };
      class ObservedWorker extends NativeWorker {
        workerId = probe.created.length + 1;
        handler: ((event: MessageEvent) => void) | null = null;
        pending = new Map<ReturnType<typeof setTimeout>, MessageEvent>();
        stopped = false;
        constructor(url: string | URL, options?: WorkerOptions) {
          super(url, options);
          probe.created.push(this.workerId);
        }
        set onmessage(handler: ((event: MessageEvent) => void) | null) {
          this.handler = handler;
          super.onmessage = (event) => {
            if (event.data.bitmap)
              bitmapScenes.set(event.data.bitmap, {
                worker: this.workerId,
                id: event.data.id,
                trajectoryIds: event.data.trajectoryIds,
              });
            const timer = setTimeout(() => {
              this.pending.delete(timer);
              if (!this.stopped) handler?.call(this, event);
              else event.data.bitmap?.close();
            }, probe.delay);
            this.pending.set(timer, event);
          };
        }
        get onmessage() {
          return this.handler;
        }
        postMessage(message: any, transfer?: Transferable[]) {
          const source = urls.get(message.frame?.image);
          probe.requests.push({
            worker: this.workerId,
            id: message.id,
            index: message.frame?.frame_index,
            run: message.frame?.session_id,
            source,
            showTrajectories: message.showTrajectories,
            history: message.history.map((frame: any) => frame.frame_index),
          });
          if (
            source &&
            (source.run !== message.frame.session_id ||
              source.index !== message.frame.frame_index ||
              message.frame.tracks[0].geometry[0] !== 80 + (source.index % 40))
          )
            probe.pairingErrors.push(
              "Worker received mismatched source, frame or track geometry",
            );
          if (probe.fail) {
            probe.failedFrames.push(message.frame.frame_index);
            queueMicrotask(() =>
              this.handler?.(
                new MessageEvent("message", {
                  data: { id: message.id, error: "Injected render failure" },
                }),
              ),
            );
            return;
          }
          super.postMessage(message, transfer || []);
        }
        terminate() {
          if (!this.stopped) probe.terminated.push(this.workerId);
          this.stopped = true;
          for (const [timer, event] of this.pending) {
            clearTimeout(timer);
            event.data.bitmap?.close();
          }
          this.pending.clear();
          super.terminate();
        }
      }
      window.Worker = ObservedWorker as typeof Worker;
    },
    { failure },
  );
  const run = (id: string) => ({
    id,
    camera_id: camera,
    recording_id: id,
    state: "completed",
    created_at:
      id === "run-new" ? "2026-12-17T12:00:00Z" : "2026-12-16T12:00:00Z",
    finished_at: "2026-12-17T12:00:05Z",
    frame_count: frameCount,
    processed_frames: frameCount,
    fps: 30,
    width: 640,
    height: 480,
    duration_s: 4,
    settings: {},
  });
  await page.route("**/api/**", async (route) => {
    const request = route.request(),
      url = new URL(request.url()),
      path = url.pathname;
    const respond = (json: unknown) => route.fulfill({ json });
    if (request.method() !== "GET") state.writes.push(path);
    if (path === "/api/auth/session") return respond(openSession);
    if (path === "/api/cameras")
      return respond({
        cameras: [
          {
            id: camera,
            name: "Worker recording",
            source_type: "recording",
            recording_id: "run-new",
            status: "offline",
            health: null,
            archive: null,
          },
        ],
      });
    if (path.endsWith("/recording-runs"))
      return respond({ runs: [run("run-new"), run("run-old")] });
    if (path.includes("/recording-runs/") && path.endsWith("/frames")) {
      const id = path.split("/")[5],
        start = Number(url.searchParams.get("start")),
        limit = Number(url.searchParams.get("limit"));
      return respond({
        run: run(id),
        frames: Array.from(
          { length: Math.min(limit, frameCount - start) },
          (_, n) => {
            const index = start + n;
            return {
              id: `${id}-${index}`,
              camera_id: camera,
              session_id: id,
              generation: 1,
              frame_index: index,
              sample_id: String(index),
              timestamp_s: index / 30,
              captured_at_unix_s: 1700000000 + index / 30,
              timestamp_source: "recording_media",
              width: 640,
              height: 480,
              image: `/api/recordings/${id}/frames/${index}`,
              tracks: [42, 84].map((track_id, position) => ({
                track_id,
                class_id: 0,
                class_name: "Person",
                geometry_mode: "aabb",
                geometry: position
                  ? [280, 80, 400, 260]
                  : [80 + (index % 40), 80, 200 + (index % 40), 260],
                detection_index: position,
                score: 0.9,
                attributes: null,
              })),
            };
          },
        ),
      });
    }
    const match = path.match(
      /^\/api\/recordings\/(run-new|run-old)\/frames\/(\d+)$/,
    );
    if (match)
      return route.fulfill({
        contentType: "image/png",
        body: png(match[1], Number(match[2])),
      });
    if (path.endsWith("/status")) return respond({ enabled: false });
    if (path.endsWith("/groups") || path === "/api/camera-groups")
      return respond({ groups: [] });
    if (path.endsWith("/summary"))
      return respond({ needs_review: 0, cameras: {} });
    if (path.endsWith("/events")) return respond({ events: [] });
    if (path.endsWith("/search"))
      return respond({ observations: [], truncated: false });
    return respond({});
  });
  await page.goto("/#recordings");
  await expect(
    card(page).getByRole("group", {
      name: "Tracked objects in frame 1",
      exact: true,
    }),
  ).toBeVisible();
  await card(page).getByText("Playback details", { exact: true }).click();
  await page.evaluate(() => {
    const probe = (window as any).workerProbe;
    const observe = () => {
      const canvas = document.querySelector<HTMLCanvasElement>(
        "canvas.recording-canvas",
      );
      if (!canvas || canvas.dataset.frameIndex === undefined) return;
      const index = Number(canvas.dataset.frameIndex),
        worker = probe.created.at(-1);
      const previous = probe.commits.at(-1);
      if (previous?.worker === worker && previous?.index === index) return;
      const copy = document.createElement("canvas");
      copy.width = canvas.width;
      copy.height = canvas.height;
      const context = copy.getContext("2d")!;
      context.drawImage(canvas, 0, 0);
      const scale = Math.min(canvas.width / 640, canvas.height / 480);
      const x = Math.floor((canvas.width - 640 * scale) / 2 + 20 * scale);
      const y = Math.floor((canvas.height - 480 * scale) / 2 + 20 * scale);
      const color = [...context.getImageData(x, y, 1, 1).data].slice(0, 3);
      const request = probe.requests.findLast(
        (request: any) => request.worker === worker && request.index === index,
      );
      const expected = [20 + index, request?.run === "run-new" ? 100 : 170, 35];
      if (color.some((value, i) => value !== expected[i]))
        probe.pairingErrors.push(
          `Canvas frame ${index}: ${color} instead of ${expected}`,
        );
      probe.commits.push({ worker, index, color });
    };
    new MutationObserver(observe).observe(
      document.querySelector(".camera-grid")!,
      { attributes: true, childList: true, subtree: true },
    );
  });
  return state;
}

const card = (page: Page) =>
  page.getByRole("region", { name: camera, exact: true });
const play = (page: Page) =>
  page.getByRole("button", { name: `Play results for ${camera}`, exact: true });
const pause = (page: Page) =>
  page.getByRole("button", {
    name: `Pause results for ${camera}`,
    exact: true,
  });
const slider = (page: Page) =>
  page.getByRole("slider", {
    name: `Recording frame for ${camera}`,
    exact: true,
  });
const canvas = (page: Page) => card(page).locator("canvas.recording-canvas");
const activeWorkers = (page: Page) =>
  page.evaluate(() => {
    const p = (window as any).workerProbe;
    return p.created.length - p.terminated.length;
  });

test("worker playback presents every frame atomically and preserves selection, exact seeks and run cleanup", async ({
  page,
}) => {
  const state = await fixture(page);
  await page.evaluate(() => {
    (window as any).workerProbe.delay = 60;
  });
  await play(page).click();
  await expect(canvas(page)).toHaveAttribute("data-renderer", "worker");
  await expect
    .poll(() => page.evaluate(() => (window as any).workerProbe.commits.length))
    .toBeGreaterThan(7);
  const commits = await page.evaluate(() =>
    (window as any).workerProbe.commits.map((entry: any) => entry.index),
  );
  expect(commits).toEqual(Array.from({ length: commits.length }, (_, i) => i));
  const bounds = (await canvas(page).boundingBox())!;
  const scale = Math.min(bounds.width / 640, bounds.height / 480);
  await canvas(page).click({
    position: {
      x: (bounds.width - 640 * scale) / 2 + 160 * scale,
      y: (bounds.height - 480 * scale) / 2 + 170 * scale,
    },
  });
  await expect(
    page
      .locator(".inspector")
      .getByRole("heading", { name: "Person T42", exact: true }),
  ).toBeVisible();
  const keyboardTrack = card(page).getByRole("button", {
    name: "Select Person track 84",
    exact: true,
  });
  await keyboardTrack.focus();
  await keyboardTrack.press("Enter");
  await expect(
    page
      .locator(".inspector")
      .getByRole("heading", { name: "Person T84", exact: true }),
  ).toBeVisible();
  await pause(page).click();
  await expect(canvas(page)).toHaveCount(0);
  await expect.poll(() => activeWorkers(page)).toBe(0);
  await expect(
    card(page).getByRole("button", {
      name: "Select Person track 84",
      exact: true,
    }),
  ).toHaveAttribute("aria-pressed", "true");
  await slider(page).fill("51");
  await expect(
    card(page).getByRole("group", {
      name: "Tracked objects in frame 52",
      exact: true,
    }),
  ).toBeVisible();
  await play(page).click();
  await expect
    .poll(async () =>
      Number(await canvas(page).getAttribute("data-frame-index")),
    )
    .toBeGreaterThanOrEqual(51);
  await page
    .getByRole("combobox", { name: `Result run for ${camera}`, exact: true })
    .selectOption("run-old");
  await expect(canvas(page)).toHaveCount(0);
  await expect.poll(() => activeWorkers(page)).toBe(0);
  await expect(
    card(page).getByRole("group", {
      name: "Tracked objects in frame 1",
      exact: true,
    }),
  ).toBeVisible();
  await page.evaluate(() => {
    (window as any).workerProbe.delay = 0;
  });
  await play(page).click();
  await expect(canvas(page)).toHaveAttribute("data-frame-index", /\d+/);
  await openWorkspace(page, "Live view");
  await expect.poll(() => activeWorkers(page)).toBe(0);
  expect(
    await page.evaluate(() => (window as any).workerProbe.pairingErrors),
  ).toEqual([]);
  expect(state.writes).toEqual([]);
  expect(state.errors).toEqual([]);
});

test("worker playback skips main-thread decoding and promotes cached images for pause, seek and fallback", async ({
  page,
}) => {
  const state = await fixture(page);
  const initialDecodes = await page.evaluate(
    () => (window as any).workerProbe.decodes.length,
  );
  await play(page).click();
  await expect
    .poll(() => page.evaluate(() => (window as any).workerProbe.commits.length))
    .toBeGreaterThan(8);
  expect(
    await page.evaluate(() => (window as any).workerProbe.decodes.length),
  ).toBe(initialDecodes);

  await page.evaluate(() => {
    (window as any).workerProbe.holdDecode = true;
  });
  await pause(page).click();
  const pausedIndex = Number(await slider(page).inputValue());
  await expect
    .poll(() => page.evaluate(() => (window as any).workerProbe.decodes.length))
    .toBeGreaterThan(initialDecodes);
  await expect(canvas(page)).toBeVisible();
  await expect(card(page).locator(".camera-image > svg")).toHaveCount(0);
  expect(await activeWorkers(page)).toBe(1);
  const release = () =>
    page.evaluate(() => {
      const probe = (window as any).workerProbe;
      probe.holdDecode = false;
      for (const resolve of probe.releaseDecodes.splice(0)) resolve();
    });
  await release();
  await expect(canvas(page)).toHaveCount(0);
  await expect.poll(() => activeWorkers(page)).toBe(0);
  await expect(
    card(page).getByRole("group", {
      name: `Tracked objects in frame ${pausedIndex + 1}`,
      exact: true,
    }),
  ).toBeVisible();

  await page.evaluate(() => {
    (window as any).workerProbe.holdDecode = true;
  });
  await slider(page).fill("51");
  await expect
    .poll(() =>
      page.evaluate(() => (window as any).workerProbe.decodes.at(-1)?.index),
    )
    .toBe(51);
  await expect(
    card(page).getByRole("group", {
      name: "Tracked objects in frame 52",
      exact: true,
    }),
  ).toHaveCount(0);
  await release();
  await expect(
    card(page).getByRole("group", {
      name: "Tracked objects in frame 52",
      exact: true,
    }),
  ).toBeVisible();

  await play(page).click();
  await expect
    .poll(async () =>
      Number(await canvas(page).getAttribute("data-frame-index")),
    )
    .toBeGreaterThan(55);
  await page.evaluate(() => {
    const probe = (window as any).workerProbe;
    probe.holdDecode = true;
    probe.fail = true;
  });
  await expect
    .poll(() =>
      page.evaluate(() => (window as any).workerProbe.failedFrames.length),
    )
    .toBe(1);
  const failedIndex = await page.evaluate(
    () => (window as any).workerProbe.failedFrames[0],
  );
  await expect
    .poll(() =>
      page.evaluate(
        (index) =>
          (window as any).workerProbe.decodes.some(
            (entry: any) => entry.index === index,
          ),
        failedIndex,
      ),
    )
    .toBe(true);
  await expect(canvas(page)).toHaveCount(0);
  await expect(card(page).locator(".camera-image > svg")).toHaveCount(0);
  await release();
  await expect(card(page).locator(".camera-image > svg")).toBeVisible();
  await expect
    .poll(async () => Number(await slider(page).inputValue()))
    .toBeGreaterThan(failedIndex + 2);
  expect(
    await page.evaluate(
      (index) =>
        (window as any).workerProbe.images.filter(
          (entry: any) => entry.run === "run-new" && entry.index === index,
        ).length,
      failedIndex,
    ),
  ).toBe(1);
  await pause(page).click();
  expect(
    await page.evaluate(() => (window as any).workerProbe.pairingErrors),
  ).toEqual([]);
  expect(state.writes).toEqual([]);
  expect(state.errors).toEqual([]);
});

test("worker playback submits each frame once with its complete cached trajectory history", async ({
  page,
}) => {
  const state = await fixture(page);
  await page
    .getByRole("checkbox", {
      name: `Show trajectories for ${camera}`,
      exact: true,
    })
    .check();
  await expect(
    card(page).getByLabel("Trajectory for track 42", { exact: true }),
  ).toBeVisible();
  await play(page).click();
  await expect
    .poll(() =>
      page.evaluate(
        () => (window as any).workerProbe.requests.at(-1)?.index ?? -1,
      ),
    )
    .toBeGreaterThanOrEqual(10);
  await pause(page).click();
  const requests = await page.evaluate(
    () => (window as any).workerProbe.requests,
  );
  expect(requests.map((request: any) => request.index)).toEqual(
    Array.from({ length: requests.length }, (_, index) => index),
  );
  for (const request of requests) {
    expect(request.showTrajectories).toBe(true);
    expect(request.history).toEqual(
      Array.from(
        { length: Math.min(50, request.index + 1) },
        (_, index) => Math.max(0, request.index - 49) + index,
      ),
    );
  }
  expect(state.writes).toEqual([]);
  expect(state.errors).toEqual([]);
});

test("an obsolete trajectory payload cannot be presented or acknowledged after toggling trails off", async ({
  page,
}) => {
  const state = await fixture(page);
  const trajectories = page.getByRole("checkbox", {
    name: `Show trajectories for ${camera}`,
    exact: true,
  });
  await trajectories.check();
  await page.evaluate(() => {
    (window as any).workerProbe.delay = 250;
  });
  await play(page).click();
  await expect
    .poll(() =>
      page.evaluate(() => (window as any).workerProbe.requests.length),
    )
    .toBe(1);
  await trajectories.uncheck();
  await expect
    .poll(() =>
      page.evaluate(() => (window as any).workerProbe.presentations.length),
    )
    .toBeGreaterThan(0);
  const first = await page.evaluate(() => {
    const probe = (window as any).workerProbe;
    const shown = probe.presentations[0];
    return {
      shown,
      requests: probe.requests.filter((request: any) => request.index === 0),
    };
  });
  expect(
    first.requests.map((request: any) => request.showTrajectories),
  ).toEqual([true, false]);
  expect(first.shown.id).toBe(first.requests[1].id);
  expect(first.shown.trajectoryIds).toEqual([]);
  await pause(page).click();
  expect(state.errors).toEqual([]);
  expect(state.writes).toEqual([]);
});

for (const failure of ["unsupported", "worker-error"] as const)
  test(`${failure} uses the SVG playback fallback without getting stuck`, async ({
    page,
  }) => {
    const state = await fixture(page, failure);
    await play(page).click();
    await expect
      .poll(async () => Number(await slider(page).inputValue()))
      .toBeGreaterThan(10);
    await expect(canvas(page)).toHaveCount(0);
    await expect(card(page).locator(".camera-image > svg")).toBeVisible();
    await pause(page).click();
    await expect.poll(() => activeWorkers(page)).toBe(0);
    const created = await page.evaluate(
      () => (window as any).workerProbe.created.length,
    );
    if (failure === "unsupported") expect(created).toBe(0);
    else expect(created).toBeGreaterThan(0);
    await slider(page).fill("51");
    await expect(
      card(page).getByRole("group", {
        name: "Tracked objects in frame 52",
        exact: true,
      }),
    ).toBeVisible();
    expect(state.writes).toEqual([]);
    expect(state.errors).toEqual([]);
  });
