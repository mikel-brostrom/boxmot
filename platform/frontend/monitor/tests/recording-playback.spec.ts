import { expect, test, type Page } from "@playwright/test";
import { openSession } from "./session";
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

async function fixture(page: Page, initial: RecordingRun[] = [baseRun]) {
  const state = {
    runs: initial,
    writes: [] as string[],
    pages: [] as { start: number; limit: number; run: string }[],
    images: [] as number[],
    errors: [] as string[],
    history: 0,
    pageSize: 120,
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
              index === 0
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
                  ],
          };
        },
      );
      return respond({ run, frames });
    }
    if (/\/api\/recordings\/[^/]+\/frames\/\d+$/.test(path)) {
      state.images.push(Number(path.split("/").at(-1)));
      return route.fulfill({ contentType: "image/png", body: png });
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
  await page.goto("/");
  return state;
}

const card = (page: Page) =>
  page.getByRole("region", { name: "mot17-04", exact: true });
const next = (page: Page) =>
  page.getByRole("button", { name: "Next frame for mot17-04" });
const seek = async (page: Page, index: number) => {
  const range = page.getByRole("slider", {
    name: "Recording frame for mot17-04",
  });
  await range.fill(String(index));
};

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
  await next(page).click();
  await expect(
    card(page).getByRole("button", { name: "Select Person track 1" }),
  ).toBeVisible();
  await next(page).click();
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
  await expect(next(page)).toBeDisabled();
  expect(state.pages.every((page) => page.limit <= 120)).toBe(true);
  expect(state.images.length).toBeLessThan(8);
  await page.getByLabel("Result run for mot17-04").selectOption("run-old");
  await expect(
    card(page).getByRole("group", { name: "Tracked objects in frame 1" }),
  ).toBeVisible();
  await next(page).click();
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
  await next(page).click();
  await expect(
    card(page).getByRole("button", { name: "Select Person track 1" }),
  ).toBeVisible();
  await expect(next(page)).toBeDisabled();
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
  await seek(page, 200);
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
  await next(page).click();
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
  await next(page).click();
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
