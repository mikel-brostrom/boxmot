import { expect, test, type Page } from "@playwright/test";
import { openSession } from "./session";

const png = Buffer.from(
  "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=",
  "base64",
);
const cameras = ["north", "south"];
const frameCount = 600;
// Derived materialization timestamps can leave a tiny rounding remainder.
const sourceFps = (camera: string) =>
  camera === "south" ? 30.000000000000107 : 30;
test.use({ viewport: { width: 1920, height: 1600 } });

/** A serial decode queue makes shared browser pressure reproducible without large assets. */
async function fixture(page: Page, cameraIds = cameras) {
  const state = {
    images: [] as { camera: string; index: number }[],
    writes: [] as string[],
    errors: [] as string[],
    hold: null as { camera: string; from: number; ready: Promise<void> } | null,
  };
  page.on("pageerror", (error) => state.errors.push(error.message));
  await page.addInitScript(() => {
    const probe = ((window as any).recordingProbe = {
      decodeDelay: 0,
      pairingErrors: [] as string[],
      blobs: new Map<string, { camera: string; index: number }>(),
    });
    let tail: Promise<unknown> = Promise.resolve();
    const decode = HTMLImageElement.prototype.decode;
    HTMLImageElement.prototype.decode = function () {
      const current = this;
      const pending = tail.then(async () => {
        if (probe.decodeDelay)
          await new Promise((resolve) =>
            setTimeout(resolve, probe.decodeDelay),
          );
        return decode.call(current);
      });
      tail = pending.catch(() => undefined);
      return pending;
    };
    const blobs = new WeakMap<Blob, { camera: string; index: number }>();
    const fetch = window.fetch;
    window.fetch = async (input, options) => {
      const response = await fetch(input, options);
      const match = String(input).match(
        /\/api\/recordings\/source-([^/]+)\/frames\/(\d+)$/,
      );
      if (match) {
        const blob = response.blob.bind(response);
        response.blob = async () => {
          const value = await blob();
          blobs.set(value, { camera: match[1], index: Number(match[2]) });
          return value;
        };
      }
      return response;
    };
    const create = URL.createObjectURL;
    URL.createObjectURL = (blob) => {
      const url = create(blob);
      const frame = blobs.get(blob as Blob);
      if (frame) probe.blobs.set(url, frame);
      return url;
    };
  });
  const run = (camera: string) => ({
    id: `run-${camera}`,
    camera_id: camera,
    recording_id: `source-${camera}`,
    state: "completed",
    created_at: "2026-12-17T12:00:00Z",
    finished_at: "2026-12-17T12:01:00Z",
    frame_count: frameCount,
    processed_frames: frameCount,
    fps: sourceFps(camera),
    width: 1920,
    height: 1080,
    duration_s: frameCount / sourceFps(camera),
    settings: {},
  });
  const frame = (camera: string, index: number) => ({
    id: `${camera}-${index}`,
    camera_id: camera,
    session_id: `run-${camera}`,
    generation: 1,
    frame_index: index,
    sample_id: String(index),
    timestamp_s: index / sourceFps(camera),
    captured_at_unix_s: 1700000000 + index / sourceFps(camera),
    timestamp_source: "recording_media",
    width: 1920,
    height: 1080,
    image: `/api/recordings/source-${camera}/frames/${index}`,
    tracks: [
      {
        track_id: 1,
        class_id: 0,
        class_name: "Person",
        geometry_mode: "aabb",
        geometry: [index, 20, index + 50, 150],
        score: 0.9,
        attributes: null,
      },
    ],
  });
  await page.route("**/api/**", async (route) => {
    const request = route.request();
    const url = new URL(request.url()),
      path = url.pathname;
    const respond = (json: unknown) => route.fulfill({ json });
    if (request.method() !== "GET") state.writes.push(path);
    if (path === "/api/auth/session") return respond(openSession);
    if (path === "/api/cameras")
      return respond({
        cameras: cameraIds.map((id) => ({
          id,
          source_type: "recording",
          recording_id: `source-${id}`,
          status: "offline",
          health: null,
          archive: null,
        })),
      });
    if (path.endsWith("/recording-runs"))
      return respond({ runs: [run(path.split("/")[3])] });
    if (path.includes("/recording-runs/") && path.endsWith("/frames")) {
      const camera = path.split("/")[3],
        start = Number(url.searchParams.get("start")),
        limit = Number(url.searchParams.get("limit"));
      return respond({
        run: run(camera),
        frames: Array.from(
          { length: Math.min(limit, frameCount - start) },
          (_, n) => frame(camera, start + n),
        ),
      });
    }
    const image = path.match(
      /^\/api\/recordings\/source-([^/]+)\/frames\/(\d+)$/,
    );
    if (image) {
      const camera = image[1],
        index = Number(image[2]);
      state.images.push({ camera, index });
      if (state.hold?.camera === camera && index >= state.hold.from)
        await state.hold.ready;
      return route
        .fulfill({ contentType: "image/png", body: png })
        .catch(() => undefined);
    }
    if (path.endsWith("/groups") || path === "/api/camera-groups")
      return respond({ groups: [] });
    if (path.endsWith("/status"))
      return respond({ enabled: false, available: false, groups: [] });
    if (path.endsWith("/summary"))
      return respond({ needs_review: 0, cameras: {} });
    if (path.endsWith("/events")) return respond({ events: [] });
    if (path.endsWith("/search"))
      return respond({ observations: [], truncated: false });
    return route.fulfill({
      status: 404,
      json: { error: "Unexpected fixture request" },
    });
  });
  await page.goto("/#recordings");
  for (const camera of cameraIds) {
    await expect(
      card(page, camera).getByRole("group", {
        name: "Tracked objects in frame 1",
        exact: true,
      }),
    ).toBeVisible();
    await card(page, camera)
      .getByText("Playback details", { exact: true })
      .click();
  }
  await page.evaluate(() => {
    const probe = (window as any).recordingProbe;
    const observer = new MutationObserver(() => {
      for (const card of document.querySelectorAll(".camera-card")) {
        const svg = card.querySelector(".camera-image > svg");
        const frame = probe.blobs.get(
          svg?.querySelector("image")?.getAttribute("href"),
        );
        if (!frame) continue;
        const index =
          Number(svg?.getAttribute("aria-label")?.match(/frame (\d+)/)?.[1]) -
          1;
        const x = Number(
          svg
            ?.querySelector(".track-box polygon")
            ?.getAttribute("points")
            ?.split(",")[0],
        );
        if (
          frame.camera !== card.getAttribute("aria-label") ||
          frame.index !== index ||
          frame.index !== x
        )
          probe.pairingErrors.push(
            `${frame.camera}:${frame.index} image paired with frame ${index} and box ${x}`,
          );
      }
    });
    observer.observe(document.querySelector(".camera-grid")!, {
      subtree: true,
      attributes: true,
      childList: true,
    });
  });
  return state;
}

const card = (page: Page, camera: string) =>
  page.getByRole("region", { name: camera, exact: true });
const preview = (page: Page, camera: string) =>
  page.locator(`[aria-label="Playback preview rate for ${camera}"]`);
const previewFps = async (page: Page, camera: string) =>
  Number(
    (await preview(page, camera).textContent())?.match(
      /Preview:\s*([\d.]+)/,
    )?.[1],
  );
const slider = (page: Page, camera: string) =>
  page.getByRole("slider", {
    name: `Recording frame for ${camera}`,
    exact: true,
  });
const position = (page: Page, camera: string) =>
  card(page, camera).locator(".recording-position");
const startAll = (page: Page) =>
  page.evaluate(() =>
    document
      .querySelectorAll<HTMLButtonElement>('[aria-label^="Play results for "]')
      .forEach((button) => button.click()),
  );

async function sample(page: Page, milliseconds: number, ids = cameras) {
  return page.evaluate(
    async ({ milliseconds, ids }) => {
      const read = () =>
        Object.fromEntries(
          ids.map((id) => [
            id,
            Number(
              (
                document.querySelector(
                  `[aria-label="Recording frame for ${id}"]`,
                ) as HTMLInputElement
              ).value,
            ),
          ]),
        );
      const first = read(),
        start = performance.now();
      const buffering: string[] = [];
      const timer = setInterval(
        () =>
          ids.forEach((id) => {
            if (
              document
                .querySelector(`[aria-label="${id}"] .recording-position`)
                ?.textContent?.includes("Buffering")
            )
              buffering.push(id);
          }),
        25,
      );
      await new Promise((resolve) => setTimeout(resolve, milliseconds));
      clearInterval(timer);
      return {
        first,
        last: read(),
        elapsed: performance.now() - start,
        buffering,
      };
    },
    { milliseconds, ids },
  );
}

test("concurrent recordings adapt preview work while keeping media speed, fair sharing and exact frame selection", async ({
  page,
}) => {
  test.setTimeout(30000);
  const state = await fixture(page);
  await startAll(page);
  for (const camera of cameras) {
    await expect(position(page, camera)).toContainText("Playing");
    await expect(preview(page, camera)).toContainText("Preview: 30 FPS");
  }
  const fullRate = await sample(page, 700);
  for (const camera of cameras)
    expect(
      fullRate.last[camera] - fullRate.first[camera],
    ).toBeGreaterThanOrEqual(Math.floor(fullRate.elapsed * 0.03) - 3);

  // One decode slot at 40 ms can supply 25 images/s, below two full 30 FPS streams.
  await page.evaluate(() => {
    (window as any).recordingProbe.decodeDelay = 40;
  });
  await expect
    .poll(
      async () =>
        Math.max(
          ...(await Promise.all(
            cameras.map((camera) => previewFps(page, camera)),
          )),
        ),
      { timeout: 12000 },
    )
    .toBeLessThanOrEqual(10);
  for (const camera of cameras)
    await expect(position(page, camera)).toContainText("Playing");
  // Let the newly sized lookahead finish warming before measuring steady playback.
  await page.waitForTimeout(600);
  const requestStart = state.images.length;
  const sampled = await sample(page, 1800);
  let mediaAdvance = 0;
  for (const camera of cameras) {
    const advance = sampled.last[camera] - sampled.first[camera];
    mediaAdvance += advance;
    expect(advance).toBeGreaterThanOrEqual(
      Math.floor(sampled.elapsed * 0.03) - 6,
    );
    expect(advance).toBeLessThanOrEqual(Math.ceil(sampled.elapsed * 0.03) + 6);
  }
  expect(sampled.buffering).toEqual([]);
  expect(state.images.length - requestStart).toBeLessThan(mediaAdvance * 0.8);
  for (const camera of cameras) {
    const indices = state.images
      .slice(requestStart)
      .filter((image) => image.camera === camera)
      .map((image) => image.index);
    expect(
      indices.some((index, i) => i > 0 && index - indices[i - 1] > 1),
    ).toBe(true);
  }

  const previousRate = await previewFps(page, "north");
  await page
    .getByRole("button", { name: "Pause results for south", exact: true })
    .click();
  await expect
    .poll(() => previewFps(page, "north"))
    .toBeGreaterThan(previousRate);
  const single = await sample(page, 900, ["north"]);
  expect(single.last.north - single.first.north).toBeGreaterThanOrEqual(
    Math.floor(single.elapsed * 0.03) - 6,
  );
  await page
    .getByRole("button", { name: "Pause results for north", exact: true })
    .click();

  // A paused seek must still request an exact frame outside the sampled lookahead.
  expect(
    state.images.some(
      (image) => image.camera === "north" && image.index === 501,
    ),
  ).toBe(false);
  await slider(page, "north").fill("501");
  await expect(
    card(page, "north").getByRole("group", {
      name: "Tracked objects in frame 502",
      exact: true,
    }),
  ).toBeVisible();
  expect(
    state.images.some(
      (image) => image.camera === "north" && image.index === 501,
    ),
  ).toBe(true);
  await slider(page, "north").fill("597");
  await expect(
    card(page, "north").getByRole("group", {
      name: "Tracked objects in frame 598",
      exact: true,
    }),
  ).toBeVisible();
  await page
    .getByRole("button", { name: "Play results for north", exact: true })
    .click();
  await expect(
    card(page, "north").getByRole("group", {
      name: "Tracked objects in frame 600",
      exact: true,
    }),
  ).toBeVisible();
  await expect(position(page, "north")).toContainText("Paused");
  expect(
    await page.evaluate(() => (window as any).recordingProbe.pairingErrors),
  ).toEqual([]);
  expect(state.writes).toEqual([]);
  expect(state.errors).toEqual([]);
});

test("four visible recordings share preview work while each media clock runs at its source rate", async ({
  page,
}) => {
  const ids = ["north", "south", "east", "west"];
  await page.setViewportSize({ width: 1920, height: 2400 });
  const state = await fixture(page, ids);
  await startAll(page);
  for (const camera of ids) {
    await expect(position(page, camera)).toContainText("Playing");
    await expect(preview(page, camera)).toContainText("Preview: 15 FPS");
  }
  const requestStart = state.images.length;
  const observed = await sample(page, 1200, ids);
  let totalAdvance = 0;
  for (const camera of ids) {
    const advance = observed.last[camera] - observed.first[camera];
    totalAdvance += advance;
    expect(advance).toBeGreaterThanOrEqual(
      Math.floor(observed.elapsed * 0.03) - 4,
    );
    expect(advance).toBeLessThanOrEqual(Math.ceil(observed.elapsed * 0.03) + 4);
  }
  expect(observed.buffering).toEqual([]);
  expect(state.images.length - requestStart).toBeLessThan(totalAdvance * 0.8);
  await page.evaluate(() =>
    document
      .querySelectorAll<HTMLButtonElement>('[aria-label^="Pause results for "]')
      .forEach((button) => button.click()),
  );
  expect(
    await page.evaluate(() => (window as any).recordingProbe.pairingErrors),
  ).toEqual([]);
  expect(state.writes).toEqual([]);
  expect(state.errors).toEqual([]);
});

test("a network stall freezes one recording without slowing another or skipping through the wait", async ({
  page,
}) => {
  const state = await fixture(page);
  let release!: () => void;
  state.hold = {
    camera: "north",
    from: 18,
    ready: new Promise<void>((resolve) => {
      release = resolve;
    }),
  };
  try {
    await startAll(page);
    for (const camera of cameras)
      await expect(position(page, camera)).toContainText("Playing");
    await expect(position(page, "north")).toContainText("Buffering…");
    const before = Number(await slider(page, "north").inputValue());
    const stalled = await sample(page, 500);
    expect(stalled.last.north).toBe(before);
    expect(stalled.last.south - stalled.first.south).toBeGreaterThanOrEqual(
      Math.floor(stalled.elapsed * 0.03) - 3,
    );
    for (const camera of cameras)
      await expect(preview(page, camera)).toContainText("Preview: 30 FPS");
    state.hold = null;
    release();
    await expect(position(page, "north")).toContainText("Playing");
    await page
      .getByRole("button", { name: "Pause results for north", exact: true })
      .click();
    expect(Number(await slider(page, "north").inputValue())).toBeLessThan(
      before + 8,
    );
    await page
      .getByRole("button", { name: "Pause results for south", exact: true })
      .click();
    expect(
      await page.evaluate(() => (window as any).recordingProbe.pairingErrors),
    ).toEqual([]);
    expect(state.writes).toEqual([]);
    expect(state.errors).toEqual([]);
  } finally {
    release();
  }
});
