import { expect, test, type Locator, type Page } from "@playwright/test";
import { openSession } from "./session";
import type { Camera, Track } from "../src/domain";
import type { RecordingRun } from "../src/recordingPlayback";

const png = Buffer.from(
  "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=",
  "base64",
);
const baseRun: RecordingRun = {
  id: "run-new",
  camera_id: "mot17-04",
  recording_id: "recording-new",
  state: "completed",
  created_at: "2026-12-12T12:00:00Z",
  finished_at: "2026-12-12T12:01:00Z",
  frame_count: 242,
  processed_frames: 242,
  fps: 10,
  width: 640,
  height: 480,
  duration_s: 24.2,
  settings: { detector: "yolo26n", tracker: "bytetrack" },
};

async function fixture(
  page: Page,
  initial: RecordingRun[] = [baseRun],
  options: {
    imageDelay?: number;
    pageSize?: number;
    laterPageDelay?: number;
    tracksForFrame?: (index: number, run: RecordingRun) => Track[];
    camera?: Partial<Camera>;
  } = {},
) {
  const state = {
    runs: initial,
    writes: [] as string[],
    pages: [] as { start: number; limit: number; run: string }[],
    images: [] as number[],
    errors: [] as string[],
    history: 0,
    pageSize: options.pageSize ?? 120,
    imageDelay: options.imageDelay ?? 0,
    activeImages: 0,
    maxActiveImages: 0,
  };
  page.on("pageerror", (error) => state.errors.push(error.message));
  await page.route("**/api/**", async (route) => {
    const request = route.request();
    const url = new URL(request.url());
    const path = url.pathname;
    if (request.method() !== "GET") state.writes.push(path);
    const respond = (json: unknown, status = 200) =>
      route.fulfill({ json, status });
    if (path === "/api/auth/session") return respond(openSession);
    if (path === "/api/cameras")
      return respond({
        cameras: [
          {
            id: "mot17-04",
            name: "MOT17-04",
            source_type: "recording",
            recording_id: "recording-new",
            status: "offline",
            enabled: false,
            health: null,
            archive: {
              earliest: 1700000000,
              latest: 1700000100,
              frames: 10,
              fps: 1,
              failures: 0,
              dropped: 0,
            },
            ...options.camera,
          },
        ],
      });
    if (path === "/api/cameras/mot17-04/recording-runs")
      return respond({ runs: state.runs });
    if (path.includes("/recording-runs/") && path.endsWith("/frames")) {
      const run = state.runs.find((run) => run.id === path.split("/")[5]);
      if (!run) return respond({ error: "Not found" }, 404);
      const start = Number(url.searchParams.get("start"));
      const limit = Number(url.searchParams.get("limit"));
      state.pages.push({ start, limit, run: run.id });
      if (start >= 120 && options.laterPageDelay)
        await new Promise((resolve) =>
          setTimeout(resolve, options.laterPageDelay),
        );
      const frames = Array.from(
        {
          length: Math.min(
            state.pageSize,
            limit,
            Math.max(0, run.processed_frames - start),
          ),
        },
        (_, offset) => {
          const index = start + offset;
          return {
            id: `${run.id}-${index}`,
            camera_id: "mot17-04",
            session_id: run.id,
            generation: 1,
            frame_index: index,
            sample_id: String(index),
            timestamp_s: index / run.fps,
            captured_at_unix_s: 1700000000 + index / run.fps,
            timestamp_source: "recording_media",
            width: 640,
            height: 480,
            retained: false,
            image: `/api/recordings/${run.recording_id}/frames/${index}`,
            tracks:
              options.tracksForFrame?.(index, run) ??
              (index === 0
                ? []
                : [
                    {
                      track_id: run.id === "run-old" ? 99 : index,
                      class_id: 0,
                      class_name: "Person",
                      geometry_mode: index === 2 ? "obb" : "aabb",
                      geometry:
                        index === 2
                          ? [100, 100, 40, 60, 0.4]
                          : [10, 20, 100, 140],
                      score: 0.9,
                      attributes: null,
                    },
                  ]),
          };
        },
      );
      return respond({ run, frames });
    }
    if (/\/api\/recordings\/[^/]+\/frames\/\d+$/.test(path)) {
      state.images.push(Number(path.split("/").at(-1)));
      state.activeImages++;
      state.maxActiveImages = Math.max(
        state.maxActiveImages,
        state.activeImages,
      );
      if (state.imageDelay)
        await new Promise((resolve) => setTimeout(resolve, state.imageDelay));
      try {
        return await route.fulfill({ contentType: "image/png", body: png });
      } finally {
        state.activeImages--;
      }
    }
    if (path.endsWith("/frame") || path.endsWith("/live")) {
      state.history++;
      return respond({ frame: null });
    }
    if (path === "/api/camera-groups" || path === "/api/registry/groups")
      return respond({ groups: [] });
    if (path === "/api/association/status")
      return respond({ available: false, status: "disabled", groups: [] });
    if (path.endsWith("/status")) return respond({ enabled: false });
    if (path === "/api/incidents/summary")
      return respond({ needs_review: 0, cameras: {} });
    if (path === "/api/incidents/events") return respond({ events: [] });
    if (path.endsWith("/search"))
      return respond({ observations: [], truncated: false });
    return respond({ error: "Unexpected request" }, 404);
  });
  await page.goto("/#recordings");
  return state;
}

const card = (page: Page) =>
  page.getByRole("region", { name: "mot17-04", exact: true });
// Labels are siblings of the accessible box target within its track wrapper.
const trackLabel = (target: Locator) => target.locator("..").locator("text");
const openPlaybackDetails = async (page: Page) => {
  const summary = card(page).getByText("Playback details", { exact: true });
  if ((await summary.locator("..").getAttribute("open")) === null)
    await summary.click();
};
const next = async (page: Page) => {
  await openPlaybackDetails(page);
  return page.getByRole("button", { name: "Next frame for mot17-04" });
};
const seek = async (page: Page, index: number) => {
  const range = page.getByRole("slider", {
    name: "Recording frame for mot17-04",
  });
  await range.fill(String(index));
};

test("queued newer processing leaves completed results playable without a worker", async ({
  page,
}) => {
  const state = await fixture(
    page,
    [{ ...baseRun, settings: { processing_generation: 1 } }],
    {
      camera: {
        enabled: true,
        status: "queued",
        processing_generation: 2,
        revision: 2,
        provisioning: {
          phase: "queued",
          processing_generation: 2,
          queue_position: 3,
          observed_revision: 2,
          message: "",
        },
      },
    },
  );
  await expect(
    card(page).getByRole("progressbar", {
      name: "Processing progress for mot17-04",
    }),
  ).toHaveAttribute(
    "aria-valuetext",
    "Queued · position 3: 0 of 242 frames, 0%",
  );
  await card(page)
    .getByRole("button", { name: "Play results for mot17-04", exact: true })
    .click();
  await expect(
    card(page).getByRole("button", {
      name: "Pause results for mot17-04",
      exact: true,
    }),
  ).toBeVisible();
  await expect.poll(() => state.images.length).toBeGreaterThan(1);
  expect(state.history).toBe(0);
  expect(state.writes).toEqual([]);
  expect(state.errors).toEqual([]);
});

test("recording trajectories reconstruct bounded saved history across seeks, toggles and run changes", async ({
  page,
}) => {
  const state = await fixture(
    page,
    [
      baseRun,
      {
        ...baseRun,
        id: "run-old",
        recording_id: "recording-old",
        created_at: "2026-12-11T12:00:00Z",
      },
    ],
    {
      tracksForFrame(index, run) {
        const shift = index + (run.id === "run-old" ? 200 : 0);
        const tracks: Track[] = [
          {
            track_id: 0,
            class_id: 0,
            class_name: "Person",
            geometry_mode: "aabb",
            geometry: [10 + shift, 20, 30 + shift, 60],
            score: 0.9,
            attributes: null,
          },
        ];
        if (index !== 100)
          tracks.push({
            track_id: 1,
            class_id: 0,
            class_name: "Person",
            geometry_mode: "obb",
            geometry: [100 + shift, 120, 40, 60, 0.4],
            score: 0.9,
            attributes: null,
          });
        return tracks;
      },
    },
  );
  const toggle = page.getByRole("checkbox", {
    name: "Show trajectories for mot17-04",
    exact: true,
  });
  const trajectory = (id: number) =>
    card(page).locator(
      `.track-trajectory[aria-label="Trajectory for track ${id}"]`,
    );
  const points = async (id: number) =>
    (await trajectory(id).locator("polyline").getAttribute("points"))!
      .split(" ")
      .map((point) => point.split(",").map(Number));
  await expect(toggle).not.toBeChecked();
  await expect(card(page).locator(".track-trajectory")).toHaveCount(0);
  await toggle.check();
  await expect.poll(() => points(0)).toEqual([[20, 40]]);
  await expect.poll(() => points(1)).toEqual([[100, 120]]);
  const imageRequests = state.images.length;
  await seek(page, 125);
  await expect(
    card(page).getByRole("group", {
      name: "Tracked objects in frame 126",
      exact: true,
    }),
  ).toBeVisible();
  await expect
    .poll(() => points(0))
    .toEqual(Array.from({ length: 50 }, (_, offset) => [96 + offset, 40]));
  // The missing OBB on frame 100 breaks its path instead of bridging the gap.
  await expect
    .poll(() => points(1))
    .toEqual(Array.from({ length: 25 }, (_, offset) => [201 + offset, 120]));
  await expect(trajectory(0)).toHaveCSS("pointer-events", "none");
  await expect(trajectory(0).locator("polyline")).toHaveCSS(
    "stroke",
    "rgb(242, 60, 60)",
  );
  await expect(trajectory(1).locator("polyline")).toHaveCSS(
    "stroke",
    "rgb(60, 113, 242)",
  );
  await expect(trajectory(0).locator("circle")).toHaveAttribute("cx", "145");
  await expect(trajectory(0).locator("circle")).toHaveAttribute("cy", "40");
  await expect(trajectory(0).locator("circle")).toHaveCSS(
    "fill",
    "rgb(242, 60, 60)",
  );
  expect(state.images.slice(imageRequests).every((index) => index >= 125)).toBe(
    true,
  );

  await seek(page, 10);
  await expect
    .poll(() => points(0))
    .toEqual(Array.from({ length: 11 }, (_, index) => [20 + index, 40]));
  await expect
    .poll(() => points(1))
    .toEqual(Array.from({ length: 11 }, (_, index) => [100 + index, 120]));
  await toggle.uncheck();
  await expect(card(page).locator(".track-trajectory")).toHaveCount(0);
  const beforeToggle = state.images.length;
  await toggle.check();
  await expect
    .poll(() => points(0))
    .toEqual(Array.from({ length: 11 }, (_, index) => [20 + index, 40]));
  expect(state.images.length).toBe(beforeToggle);

  await openPlaybackDetails(page);
  await page.getByLabel("Result run for mot17-04").selectOption("run-old");
  await expect(toggle).toBeChecked();
  await expect.poll(() => points(0)).toEqual([[220, 40]]);
  await expect.poll(() => points(1)).toEqual([[300, 120]]);
  await expect(card(page)).not.toContainText("Loading trajectories…");
  expect(state.writes).toEqual([]);
  expect(state.errors).toEqual([]);
});

test("track colors follow identity across frames and seeks, including OBB and interaction states", async ({
  page,
}) => {
  const colors = [
    "rgb(242, 60, 60)",
    "rgb(60, 113, 242)",
    "rgb(166, 242, 60)",
    "rgb(242, 60, 219)",
    "rgb(60, 242, 211)",
    "rgb(242, 158, 60)",
  ];
  const state = await fixture(page, [baseRun], {
    tracksForFrame(index) {
      const shift = Math.min(index, 5);
      const tracks: Track[] = colors.map((_, id) => ({
        track_id: id,
        class_id: 0,
        class_name: "Person",
        geometry_mode: id === 2 ? "obb" : "aabb",
        geometry:
          id === 2
            ? [280 + shift, 130, 50, 90, 0.4]
            : [
                30 + (id % 4) * 110 + shift,
                70 + Math.floor(id / 4) * 170,
                95 + (id % 4) * 110 + shift,
                170 + Math.floor(id / 4) * 170,
              ],
        score: 0.9,
        attributes: null,
      }));
      return index % 2 ? tracks.reverse() : tracks;
    },
  });
  const track = (id: number) =>
    card(page).getByRole("button", {
      name: `Select Person track ${id}`,
      exact: true,
    });
  const assertColors = async () => {
    await expect(card(page).locator(".track-box")).toHaveCount(6);
    for (const [id, color] of colors.entries()) {
      await expect(track(id)).toHaveCSS("color", color);
      await expect(track(id).locator("polygon")).toHaveCSS("stroke", color);
      await expect(trackLabel(track(id))).toHaveCSS("fill", color);
      await expect(trackLabel(track(id))).toHaveText(`Person · ${id}`);
    }
  };
  await assertColors();
  const oriented = track(2);
  const points = (await oriented.locator("polygon").getAttribute("points"))!
    .split(" ")
    .map((point) => point.split(",").map(Number));
  expect(points).toHaveLength(4);
  expect(points[0][1]).not.toBe(points[1][1]);

  const normalWidth = await track(0)
    .locator("polygon")
    .evaluate((element) =>
      Number.parseFloat(getComputedStyle(element).strokeWidth),
    );
  await track(0).hover();
  await expect(track(0).locator("polygon")).toHaveCSS("stroke", colors[0]);
  await expect(trackLabel(track(0))).toHaveCSS("fill", colors[0]);
  await expect(track(0).locator("polygon")).toHaveCSS("fill-opacity", "0.12");
  expect(
    await track(0)
      .locator("polygon")
      .evaluate((element) =>
        Number.parseFloat(getComputedStyle(element).strokeWidth),
      ),
  ).toBeGreaterThan(normalWidth);
  await page.mouse.move(0, 0);
  await expect(track(0).locator("polygon")).toHaveCSS("fill-opacity", "0");

  await track(1).focus();
  await page.keyboard.press("Tab");
  await expect(oriented).toBeFocused();
  await expect(oriented.locator("polygon")).not.toHaveCSS(
    "stroke-dasharray",
    "none",
  );
  await expect(oriented.locator("polygon")).toHaveCSS("stroke", colors[2]);
  await expect(trackLabel(oriented)).toHaveCSS("fill", colors[2]);
  await oriented.press("Enter");
  await expect(oriented).toHaveAttribute("aria-pressed", "true");
  await expect(oriented.locator("polygon")).toHaveCSS("fill-opacity", "0.12");
  expect(
    await oriented
      .locator("polygon")
      .evaluate((element) =>
        Number.parseFloat(getComputedStyle(element).strokeWidth),
      ),
  ).toBeGreaterThan(normalWidth);
  await assertColors();

  for (const index of [1, 200, 0]) {
    await seek(page, index);
    await expect(
      card(page).getByRole("group", {
        name: `Tracked objects in frame ${index + 1}`,
        exact: true,
      }),
    ).toBeVisible();
    await assertColors();
  }
  expect(state.writes).toEqual([]);
  expect(state.errors).toEqual([]);
});

test("track labels scale with box size while staying readable in grid, enlarged and mobile views", async ({
  page,
}) => {
  const geometries = [
    [20, 0, 40, 20],
    [90, 90, 210, 240],
    [30, 20, 610, 460],
    [460, 180, 60, 120, 0],
    [460, 350, 60, 120, 0.7],
  ];
  const state = await fixture(page, [baseRun], {
    tracksForFrame: () =>
      geometries.map((geometry, track_id) => ({
        track_id,
        class_id: 0,
        class_name: "Person",
        geometry_mode: track_id >= 3 ? "obb" : "aabb",
        geometry,
        score: 0.9,
        attributes: null,
      })),
  });
  const labels = card(page).locator(".track-box text");
  await expect(labels).toHaveCount(5);
  const measurements = () =>
    labels.evaluateAll((elements) =>
      elements.map((element) => {
        const text = element as SVGTextElement;
        const scale = text.getScreenCTM()!.a;
        const style = getComputedStyle(text);
        const bounds = text.getBoundingClientRect();
        const viewport = text.ownerSVGElement!.getBoundingClientRect();
        return {
          size: Number.parseFloat(style.fontSize) * scale,
          top:
            bounds.top -
            viewport.top -
            (Number.parseFloat(style.strokeWidth) * scale) / 2,
        };
      }),
    );
  const assertLabelSizes = async () => {
    // ResizeObserver updates after layout. Check the rendered screen size,
    // rather than the SVG font size expressed in source-frame coordinates.
    await expect
      .poll(async () =>
        (await measurements()).every(
          (label) =>
            label.size >= 9.9 && label.size <= 14.1 && label.top >= -0.5,
        ),
      )
      .toBe(true);
    const sizes = (await measurements()).map((label) => label.size);
    expect(sizes[0]).toBeLessThan(sizes[2]);
    expect(sizes[1]).toBeGreaterThanOrEqual(sizes[0] - 0.1);
    expect(sizes[1]).toBeLessThanOrEqual(sizes[2] + 0.1);
    expect(sizes[3]).toBeCloseTo(sizes[4], 1);
    await expect(labels).toHaveText([
      "Person · 0",
      "Person · 1",
      "Person · 2",
      "Person · 3",
      "Person · 4",
    ]);
  };

  await assertLabelSizes();
  await page
    .getByRole("button", { name: "Enlarge mot17-04", exact: true })
    .click();
  await expect(card(page)).toHaveClass(/expanded/);
  await assertLabelSizes();
  await page
    .getByRole("button", { name: "Show grid mot17-04", exact: true })
    .click();
  await page.setViewportSize({ width: 390, height: 844 });
  await assertLabelSizes();
  await page
    .getByRole("button", { name: "Enlarge mot17-04", exact: true })
    .click();
  await assertLabelSizes();

  const small = card(page).getByRole("button", {
    name: "Select Person track 0",
    exact: true,
  });
  await small.focus();
  await small.press("Enter");
  await expect(small).toHaveAttribute("aria-pressed", "true");
  await expect(trackLabel(small)).toHaveCSS("fill", "rgb(242, 60, 60)");
  await assertLabelSizes();
  expect(state.writes).toEqual([]);
  expect(state.errors).toEqual([]);
});

test("completed recording plays offline with exact empty, AABB and OBB frames without processing writes", async ({
  page,
}) => {
  const state = await fixture(page);
  await expect(
    card(page).getByRole("group", { name: "Tracked objects in frame 1" }),
  ).toBeVisible();
  await expect(card(page).locator(".track-box")).toHaveCount(0);
  await expect(page.getByText("Shared timeline", { exact: true })).toHaveCount(
    0,
  );
  await (await next(page)).click();
  await expect(
    card(page).getByRole("button", { name: "Select Person track 1" }),
  ).toBeVisible();
  await (await next(page)).click();
  await expect(
    card(page).getByRole("button", { name: "Select Person track 2" }),
  ).toBeVisible();
  await expect(card(page).locator(".track-box polygon")).not.toHaveAttribute(
    "points",
    "10,20 100,20 100,140 10,140",
  );
  await page.getByLabel("Playback speed for mot17-04").selectOption("0.25");
  await page.getByRole("button", { name: "Play results for mot17-04" }).click();
  await expect
    .poll(async () =>
      Number(
        await page
          .getByRole("slider", { name: "Recording frame for mot17-04" })
          .inputValue(),
      ),
    )
    .toBeGreaterThan(2);
  await page
    .getByRole("button", { name: "Pause results for mot17-04" })
    .click();
  expect(state.writes).toEqual([]);
  expect(state.history).toBe(0);
  expect(state.errors).toEqual([]);
  // Pausing promotes the cached source image before replacing the worker canvas.
  await expect(card(page).locator(".camera-image > svg")).toBeVisible();
  await card(page)
    .getByRole("group", { name: /Tracked objects in frame/ })
    .scrollIntoViewIfNeeded();
  await expect(
    card(page).getByRole("group", { name: /Tracked objects in frame/ }),
  ).toBeVisible();
  await expect(card(page)).not.toContainText("Loading recorded frame…");
  await page.screenshot({
    path: test.info().outputPath("recording-player-desktop.png"),
    fullPage: true,
  });
  await page.setViewportSize({ width: 390, height: 844 });
  await expect(page.getByLabel("Playback speed for mot17-04")).toHaveCSS(
    "min-width",
    "82px",
  );
  await expect(page.locator(".summary-strip")).toContainText("Saved results");
  await page.screenshot({
    path: test.info().outputPath("recording-player-mobile.png"),
    fullPage: true,
  });
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= innerWidth,
    ),
  ).toBe(true);
});

test("seeking loads bounded result pages and selecting a run resets to its first frame", async ({
  page,
}) => {
  const state = await fixture(page, [
    baseRun,
    {
      ...baseRun,
      id: "run-old",
      recording_id: "recording-old",
      created_at: "2026-12-11T12:00:00Z",
    },
  ]);
  await expect(
    card(page).getByRole("group", { name: "Tracked objects in frame 1" }),
  ).toBeVisible();
  await seek(page, 241);
  await expect(
    card(page).getByRole("button", { name: "Select Person track 241" }),
  ).toBeVisible();
  await expect(await next(page)).toBeDisabled();
  expect(state.pages.every((page) => page.limit <= 120)).toBe(true);
  expect(state.images.length).toBeLessThan(8);
  await page.getByLabel("Result run for mot17-04").selectOption("run-old");
  await expect(
    card(page).getByRole("group", { name: "Tracked objects in frame 1" }),
  ).toBeVisible();
  await (await next(page)).click();
  await expect(
    card(page).getByRole("button", { name: "Select Person track 99" }),
  ).toBeVisible();
  expect(state.writes).toEqual([]);
});

test("not processed yet explains where to process without starting a worker", async ({
  page,
}) => {
  const state = await fixture(page, []);
  await expect(card(page)).toContainText("No tracking results yet.");
  await expect(
    page.getByRole("link", { name: "Process recording in Cameras" }),
  ).toHaveAttribute("href", "#cameras");
  await expect(
    page.getByRole("button", { name: "Play results for mot17-04" }),
  ).toHaveCount(0);
  expect(state.writes).toEqual([]);
});

test("a processing run gains saved frames and enables playback", async ({
  page,
}) => {
  const state = await fixture(page, [
    { ...baseRun, state: "processing", processed_frames: 0 },
  ]);
  await expect(card(page)).toContainText("Processing the first frame…");
  state.runs[0] = { ...baseRun, state: "processing", processed_frames: 2 };
  await expect(
    card(page).getByRole("group", { name: "Tracked objects in frame 1" }),
  ).toBeVisible({ timeout: 6000 });
  await (await next(page)).click();
  await expect(
    card(page).getByRole("button", { name: "Select Person track 1" }),
  ).toBeVisible();
  await expect(await next(page)).toBeDisabled();
  state.runs[0] = { ...baseRun, state: "processing", processed_frames: 4 };
  await expect(await next(page)).toBeEnabled({ timeout: 6000 });
  await (await next(page)).click();
  await expect(
    card(page).getByRole("button", { name: "Select Person track 2" }),
  ).toBeVisible();
  expect(state.pages.some((value) => value.start === 2)).toBe(true);
});

test("failed source image preserves matching previous image and overlays, retry recovers", async ({
  page,
}) => {
  await fixture(page);
  await expect(
    card(page).getByRole("group", { name: "Tracked objects in frame 1" }),
  ).toBeVisible();
  let fail = true;
  await page.route("**/api/recordings/recording-new/frames/200", (route) =>
    fail
      ? route.fulfill({ status: 503, body: "Unavailable" })
      : route.fulfill({ contentType: "image/png", body: png }),
  );
  await seek(page, 200);
  await expect(card(page).getByRole("alert")).toContainText(
    "recorded image could not be loaded",
  );
  await expect(
    card(page).getByRole("group", { name: "Tracked objects in frame 1" }),
  ).toBeVisible();
  fail = false;
  await page.getByRole("button", { name: "Retry results" }).click();
  await expect(
    card(page).getByRole("button", { name: "Select Person track 200" }),
  ).toBeVisible();
});

test("late images from a previous seek cannot replace the requested frame", async ({
  page,
}) => {
  await fixture(page);
  await expect(
    card(page).getByRole("group", { name: "Tracked objects in frame 1" }),
  ).toBeVisible();
  let release!: () => void;
  const pending = new Promise<void>((resolve) => {
    release = resolve;
  });
  await page.route(
    "**/api/recordings/recording-new/frames/100",
    async (route) => {
      await pending;
      await route
        .fulfill({ contentType: "image/png", body: png })
        .catch(() => undefined);
    },
  );
  await seek(page, 100);
  await seek(page, 200);
  await expect(
    card(page).getByRole("button", { name: "Select Person track 200" }),
  ).toBeVisible();
  release();
  await expect(
    card(page).getByRole("button", { name: "Select Person track 100" }),
  ).toHaveCount(0);
  await expect(
    card(page).getByRole("group", { name: "Tracked objects in frame 201" }),
  ).toBeVisible();
});

test("server byte-limited metadata pages remain seekable", async ({ page }) => {
  const state = await fixture(page);
  state.pageSize = 5;
  await expect(
    card(page).getByRole("group", { name: "Tracked objects in frame 1" }),
  ).toBeVisible();
  await seek(page, 25);
  await expect(
    card(page).getByRole("button", { name: "Select Person track 25" }),
  ).toBeVisible();
  expect(state.pages.some((page) => page.start === 25)).toBe(true);
  await (await next(page)).click();
  await expect(
    card(page).getByRole("button", { name: "Select Person track 26" }),
  ).toBeVisible();
});

test("a newly processing run does not replace the results currently selected", async ({
  page,
}) => {
  const state = await fixture(page, [
    { ...baseRun, id: "run-old", recording_id: "recording-old" },
  ]);
  await expect(page.getByLabel("Result run for mot17-04")).toHaveValue(
    "run-old",
  );
  state.runs.unshift({ ...baseRun, state: "processing", processed_frames: 0 });
  await expect(
    page.getByLabel("Result run for mot17-04").locator("option"),
  ).toHaveCount(2, { timeout: 6000 });
  await expect(page.getByLabel("Result run for mot17-04")).toHaveValue(
    "run-old",
  );
  await (await next(page)).click();
  await expect(
    card(page).getByRole("button", { name: "Select Person track 99" }),
  ).toBeVisible();
});

test("offscreen recording releases its images and resumes at the selected frame", async ({
  page,
}) => {
  const state = await fixture(page);
  await expect(
    card(page).getByRole("group", { name: "Tracked objects in frame 1" }),
  ).toBeVisible();
  await seek(page, 25);
  await expect(
    card(page).getByRole("button", { name: "Select Person track 25" }),
  ).toBeVisible();
  await card(page)
    .locator("..")
    .evaluate((element) => {
      (element as HTMLElement).style.transform = "translateY(2000px)";
    });
  await expect(card(page).locator("image")).toHaveCount(0);
  const count = state.images.length;
  await card(page)
    .locator("..")
    .evaluate((element) => {
      (element as HTMLElement).style.transform = "";
    });
  await expect(
    card(page).getByRole("button", { name: "Select Person track 25" }),
  ).toBeVisible();
  expect(state.images.length).toBeGreaterThan(count);
});

test("30 FPS playback absorbs request latency without per-frame loading flicker or timer drift", async ({
  page,
}) => {
  const state = await fixture(
    page,
    [{ ...baseRun, fps: 30, duration_s: 242 / 30 }],
    { imageDelay: 80 },
  );
  await expect(
    card(page).getByRole("group", { name: "Tracked objects in frame 1" }),
  ).toBeVisible();
  expect(state.images).toEqual([0]);
  await page.getByRole("button", { name: "Play results for mot17-04" }).click();
  await expect(card(page).locator(".recording-position")).toContainText(
    "Playing",
  );
  const observed = await card(page)
    .locator(".recording-position")
    .evaluate(async (element) => {
      const statuses: string[] = [];
      const observer = new MutationObserver(() =>
        statuses.push(element.textContent || ""),
      );
      observer.observe(element, {
        childList: true,
        subtree: true,
        characterData: true,
      });
      const started = performance.now();
      const first = Number(
        (
          document.querySelector(
            '[aria-label="Recording frame for mot17-04"]',
          ) as HTMLInputElement
        ).value,
      );
      await new Promise((resolve) => setTimeout(resolve, 1200));
      const last = Number(
        (
          document.querySelector(
            '[aria-label="Recording frame for mot17-04"]',
          ) as HTMLInputElement
        ).value,
      );
      observer.disconnect();
      return { statuses, first, last, elapsed: performance.now() - started };
    });
  await page
    .getByRole("button", { name: "Pause results for mot17-04" })
    .click();
  expect(observed.last - observed.first).toBeGreaterThanOrEqual(
    Math.floor((observed.elapsed * 30) / 1000) - 3,
  );
  expect(observed.last - observed.first).toBeLessThanOrEqual(
    Math.ceil((observed.elapsed * 30) / 1000) + 3,
  );
  expect(
    observed.statuses.filter((text) => /Loading|Buffering/.test(text)),
  ).toEqual([]);
  expect(state.maxActiveImages).toBeLessThanOrEqual(4);
  expect(state.images.length).toBeLessThan(observed.last + 52);
  expect(state.pages.map((value) => value.start)).toEqual([0, 120]);
  expect(state.writes).toEqual([]);
  expect(state.errors).toEqual([]);
});

test("short completed pages stay cached throughout playback", async ({
  page,
}) => {
  const state = await fixture(page, [
    { ...baseRun, frame_count: 12, processed_frames: 12, duration_s: 1.2 },
  ]);
  await expect(
    card(page).getByRole("group", { name: "Tracked objects in frame 1" }),
  ).toBeVisible();
  await page.getByRole("button", { name: "Play results for mot17-04" }).click();
  await expect(
    card(page).getByRole("group", { name: "Tracked objects in frame 12" }),
  ).toBeVisible();
  await expect(card(page).locator(".recording-position")).toContainText(
    "Paused",
  );
  expect(state.pages).toHaveLength(1);
  expect(new Set(state.images).size).toBe(12);
  expect(state.writes).toEqual([]);
});

test("a real underrun buffers once, keeps the displayed pair and resumes without advancing through the wait", async ({
  page,
}) => {
  const state = await fixture(page, [
    { ...baseRun, fps: 30, duration_s: 242 / 30 },
  ]);
  await expect(
    card(page).getByRole("group", { name: "Tracked objects in frame 1" }),
  ).toBeVisible();
  let release!: () => void;
  const pending = new Promise<void>((resolve) => {
    release = resolve;
  });
  await page.route(
    "**/api/recordings/recording-new/frames/*",
    async (route) => {
      const index = Number(
        new URL(route.request().url()).pathname.split("/").at(-1),
      );
      if (index >= 12) await pending;
      await route
        .fulfill({ contentType: "image/png", body: png })
        .catch(() => undefined);
    },
  );
  await page.getByRole("button", { name: "Play results for mot17-04" }).click();
  await expect(card(page).locator(".recording-position")).toContainText(
    "Buffering…",
  );
  await expect(
    card(page).getByRole("group", { name: "Tracked objects in frame 12" }),
  ).toBeVisible();
  const before = await page
    .getByRole("slider", { name: "Recording frame for mot17-04" })
    .inputValue();
  await page.waitForTimeout(300);
  expect(
    await page
      .getByRole("slider", { name: "Recording frame for mot17-04" })
      .inputValue(),
  ).toBe(before);
  release();
  await expect(card(page).locator(".recording-position")).toContainText(
    "Playing",
  );
  await page
    .getByRole("button", { name: "Pause results for mot17-04" })
    .click();
  const after = Number(
    await page
      .getByRole("slider", { name: "Recording frame for mot17-04" })
      .inputValue(),
  );
  expect(after).toBeLessThan(25);
  expect(state.errors).toEqual([]);
});

test("large source images keep a small bounded lookahead", async ({ page }) => {
  const state = await fixture(
    page,
    [{ ...baseRun, width: 4096, height: 2048 }],
    { imageDelay: 40 },
  );
  await expect(
    card(page).getByRole("group", { name: "Tracked objects in frame 1" }),
  ).toBeVisible();
  await page.getByRole("button", { name: "Play results for mot17-04" }).click();
  await expect(card(page).locator(".recording-position")).toContainText(
    "Playing",
  );
  await page.waitForTimeout(500);
  const displayed = Number(
    await page
      .getByRole("slider", { name: "Recording frame for mot17-04" })
      .inputValue(),
  );
  expect(state.images.length).toBeLessThanOrEqual(displayed + 3);
  expect(state.maxActiveImages).toBeLessThanOrEqual(2);
  await page
    .getByRole("button", { name: "Pause results for mot17-04" })
    .click();
  expect(state.errors).toEqual([]);
});

test("lookahead fetches slow metadata pages before playback reaches their boundary", async ({
  page,
}) => {
  const state = await fixture(
    page,
    [{ ...baseRun, fps: 30, width: 1920, height: 1080, duration_s: 242 / 30 }],
    { laterPageDelay: 600 },
  );
  await expect(
    card(page).getByRole("group", { name: "Tracked objects in frame 1" }),
  ).toBeVisible();
  await seek(page, 95);
  await expect(
    card(page).getByRole("group", { name: "Tracked objects in frame 96" }),
  ).toBeVisible();
  expect(state.pages.map((value) => value.start)).toEqual([0]);
  await page.getByRole("button", { name: "Play results for mot17-04" }).click();
  await expect(card(page).locator(".recording-position")).toContainText(
    "Playing",
  );
  const statuses = await card(page)
    .locator(".recording-position")
    .evaluate(async (element) => {
      const result: string[] = [];
      const observer = new MutationObserver(() =>
        result.push(element.textContent || ""),
      );
      observer.observe(element, {
        childList: true,
        subtree: true,
        characterData: true,
      });
      await new Promise((resolve) => setTimeout(resolve, 1200));
      observer.disconnect();
      return result;
    });
  await page
    .getByRole("button", { name: "Pause results for mot17-04" })
    .click();
  const position = Number(
    await page
      .getByRole("slider", { name: "Recording frame for mot17-04" })
      .inputValue(),
  );
  expect(position).toBeGreaterThan(125);
  expect(statuses.filter((text) => /Buffering|Loading/.test(text))).toEqual([]);
  expect(state.pages.filter((value) => value.start === 120)).toHaveLength(1);
  expect(state.pages.length).toBeLessThanOrEqual(3);
  expect(state.errors).toEqual([]);
});
