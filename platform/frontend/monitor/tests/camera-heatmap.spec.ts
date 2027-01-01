import { expect, test, type Page } from "@playwright/test";
import type { Frame, Track } from "../src/domain";
import type { RecordingRun } from "../src/recordingPlayback";
import { openSession } from "./session";

const png = Buffer.from(
  "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=",
  "base64",
);
const image = `data:image/png;base64,${png.toString("base64")}`;
const frameCount = 12;
const fps = 10;

function track(id: number, geometry: number[], oriented = false): Track {
  return {
    track_id: id,
    class_id: 0,
    class_name: "Person",
    geometry_mode: oriented ? "obb" : "aabb",
    geometry,
    detection_index: id,
    score: 0.9,
    attributes: null,
  };
}

function frame(
  camera: string,
  index = 0,
  timestamp = index / fps,
  runId = "saved-run",
): Frame {
  const saved = camera === "archive";
  return {
    id: `${camera}-${runId}-${index}`,
    camera_id: camera,
    session_id: saved ? runId : "live-session",
    generation: 1,
    frame_index: index,
    sample_id: String(index),
    timestamp_s: timestamp,
    captured_at_unix_s: Date.now() / 1000,
    timestamp_source: saved ? "recording_media" : "capture",
    width: 640,
    height: 360,
    retained: false,
    image: saved ? `/api/recordings/${runId}/frames/${index}` : image,
    tracks: [
      track(1, [100, 80, 180, 200]),
      track(2, [420, 230, 80, 40, Math.PI / 4], true),
    ],
  };
}

function run(id: string): RecordingRun {
  return {
    id,
    camera_id: "archive",
    recording_id: id,
    state: "completed",
    created_at:
      id === "saved-run" ? "2026-12-17T12:00:00Z" : "2026-12-16T12:00:00Z",
    finished_at: "2026-12-17T12:00:02Z",
    frame_count: frameCount,
    processed_frames: frameCount,
    fps,
    width: 640,
    height: 360,
    duration_s: frameCount / fps,
    settings: {},
  };
}

async function fixture(page: Page, workspace = "live", worker = false) {
  const state = {
    frames: new Map<string, Frame | null>(
      ["north", "south"].map((camera) => [camera, frame(camera)]),
    ),
    errors: [] as string[],
    writes: [] as string[],
  };
  page.on("pageerror", (error) => state.errors.push(error.message));
  await page.addInitScript(
    ({ worker }) => {
      if (!worker) {
        Object.defineProperty(window, "Worker", {
          value: undefined,
          configurable: true,
        });
        return;
      }
      const requests = ((window as any).heatmapRequests = [] as any[]);
      const samples = ((window as any).heatmapSamples = [] as any[]);
      const NativeWorker = window.Worker;
      window.Worker = class extends NativeWorker {
        payloads = new Map<number, any>();
        constructor(url: string | URL, options?: WorkerOptions) {
          super(url, options);
          // Inspect the finished bitmap before RecordingCanvas transfers it.
          // Paused viewing may already have promoted the final frame to SVG.
          this.addEventListener("message", ({ data }) => {
            if (!data.bitmap) return;
            const copy = document.createElement("canvas");
            copy.width = data.bitmap.width;
            copy.height = data.bitmap.height;
            const context = copy.getContext("2d")!;
            context.drawImage(data.bitmap, 0, 0);
            const scale = Math.min(copy.width / 640, copy.height / 360);
            const x = Math.floor((copy.width - 640 * scale) / 2 + 150 * scale);
            const y = Math.floor(
              (copy.height - 360 * scale) / 2 + 142.5 * scale,
            );
            samples.push({
              ...this.payloads.get(data.id),
              pixel: [...context.getImageData(x, y, 1, 1).data],
            });
            this.payloads.delete(data.id);
          });
        }
        postMessage(message: any, transfer?: Transferable[]) {
          const payload = {
            index: message.frame.frame_index,
            heatmap: message.heatmap,
          };
          requests.push(payload);
          this.payloads.set(message.id, payload);
          super.postMessage(message, transfer || []);
        }
      } as typeof Worker;
    },
    { worker },
  );
  await page.route("**/api/**", async (route) => {
    const request = route.request();
    const url = new URL(request.url());
    const path = url.pathname;
    const respond = (json: unknown) => route.fulfill({ json });
    if (request.method() !== "GET") state.writes.push(path);
    if (path === "/api/auth/session") return respond(openSession);
    if (path === "/api/cameras")
      return respond({
        cameras: [
          ...["north", "south"].map((id) => ({
            id,
            source_type: "network",
            status: "live",
            health: null,
            archive: null,
            live: { enabled: false, fps: 1, width: 640, max_age_s: 5 },
          })),
          {
            id: "archive",
            source_type: "recording",
            recording_id: "saved-run",
            status: "offline",
            health: null,
            archive: null,
          },
        ],
      });
    if (path === "/api/camera-groups" || path === "/api/registry/groups")
      return respond({ groups: [] });
    if (path === "/api/association/status")
      return respond({ available: false, status: "disabled", groups: [] });
    if (path.endsWith("/status")) return respond({ enabled: false });
    if (path === "/api/incidents/summary")
      return respond({ needs_review: 0, cameras: {} });
    if (path.endsWith("/events")) return respond({ events: [] });
    if (path.endsWith("/search"))
      return respond({ observations: [], truncated: false });
    if (path.endsWith("/frame"))
      return respond({ frame: state.frames.get(path.split("/")[3]) || null });
    if (path === "/api/cameras/archive/recording-runs")
      return respond({ runs: [run("saved-run"), run("older-run")] });
    if (path.includes("/recording-runs/") && path.endsWith("/frames")) {
      const id = path.split("/")[5];
      const start = Number(url.searchParams.get("start"));
      const limit = Number(url.searchParams.get("limit"));
      return respond({
        run: run(id),
        frames: Array.from(
          { length: Math.min(limit, Math.max(0, frameCount - start)) },
          (_, offset) =>
            frame("archive", start + offset, (start + offset) / fps, id),
        ),
      });
    }
    if (path.startsWith("/api/recordings/"))
      return route.fulfill({ contentType: "image/png", body: png });
    return route.fulfill({
      status: 404,
      json: { error: "Unexpected fixture request" },
    });
  });
  await page.goto(`/#${workspace}`);
  return state;
}

const card = (page: Page, camera = "north") =>
  page.getByRole("region", { name: camera, exact: true });
const toggle = (page: Page, camera = "north") =>
  card(page, camera).getByRole("checkbox", {
    name: `Show heatmap for ${camera}`,
    exact: true,
  });
const overlay = (page: Page, camera = "north") =>
  card(page, camera).getByRole("img", {
    name: `${camera} activity heatmap`,
    exact: true,
  });
const cells = (page: Page, camera = "north") =>
  overlay(page, camera).locator("rect");
const seconds = (page: Page, camera = "north") =>
  cells(page, camera).evaluateAll((elements) =>
    elements.map((element) => Number(element.getAttribute("data-seconds"))),
  );
const object = (page: Page, id: number, camera = "north") =>
  card(page, camera).getByRole("button", {
    name: `Select Person track ${id}`,
    exact: true,
  });
const slider = (page: Page) =>
  card(page, "archive").getByRole("slider", {
    name: "Recording frame for archive",
    exact: true,
  });
const play = (page: Page) =>
  card(page, "archive").getByRole("button", {
    name: "Play results for archive",
    exact: true,
  });

test("camera heatmaps use source-time box centroids and keep toggles and selection independent", async ({
  page,
}) => {
  const state = await fixture(page);
  await expect(object(page, 1)).toBeVisible();
  await expect(toggle(page)).not.toBeChecked();
  await expect(toggle(page, "south")).not.toBeChecked();
  await expect(page.locator(".camera-heatmap")).toHaveCount(0);
  await toggle(page).check();
  await expect(cells(page)).toHaveCount(0);
  state.frames.set("north", frame("north", 1, 0.25));
  await expect.poll(() => seconds(page)).toEqual([0.25, 0.25]);
  expect(
    await cells(page).evaluateAll((elements) =>
      elements.map((element) =>
        ["x", "y"].map((name) => Number(element.getAttribute(name))),
      ),
    ),
  ).toEqual([
    [140, 135],
    [420, 225],
  ]);
  state.frames.set("north", frame("north", 2, 1));
  await expect.poll(() => seconds(page)).toEqual([1, 1]);
  await expect(overlay(page)).toHaveCSS("pointer-events", "none");
  await card(page).screenshot({ path: "/tmp/boxmot-camera-heatmap.png" });
  await object(page, 1).click();
  await expect(object(page, 1)).toHaveAttribute("aria-pressed", "true");
  await object(page, 2).focus();
  await object(page, 2).press("Enter");
  await expect(object(page, 2)).toHaveAttribute("aria-pressed", "true");
  expect(await seconds(page)).toEqual([1, 1]);
  await toggle(page, "south").check();
  state.frames.set("south", frame("south", 1, 0.5));
  await expect.poll(() => seconds(page, "south")).toEqual([0.5, 0.5]);
  expect(await seconds(page)).toEqual([1, 1]);
  await toggle(page).uncheck();
  await expect(overlay(page)).toHaveCount(0);
  expect(await seconds(page, "south")).toEqual([0.5, 0.5]);
  await toggle(page).check();
  await expect(cells(page)).toHaveCount(0);
  state.frames.set("north", frame("north", 3, 1.5));
  await expect.poll(() => seconds(page)).toEqual([0.5, 0.5]);
  expect(state.writes).toEqual([]);
  expect(state.errors).toEqual([]);
});

test("camera heatmaps reset after session, generation, image-size and feed interruptions", async ({
  page,
}) => {
  const state = await fixture(page);
  await expect(object(page, 1)).toBeVisible();
  await toggle(page).check();
  let index = 0;
  let scope: Partial<Frame> = {};
  async function publish() {
    index += 1;
    const next = { ...frame("north", index, index), ...scope };
    state.frames.set("north", next);
    await expect(card(page).locator("svg[data-frame-id]")).toHaveAttribute(
      "data-frame-id",
      next.id,
    );
  }
  await publish();
  await expect.poll(() => seconds(page)).toEqual([1, 1]);
  for (const change of [
    { session_id: "replacement-session" },
    { generation: 2 },
    { width: 1280, height: 720 },
  ]) {
    scope = { ...scope, ...change };
    await publish();
    await expect(cells(page)).toHaveCount(0);
    await publish();
    await expect.poll(() => seconds(page)).toEqual([1, 1]);
  }
  state.frames.set("north", null);
  await expect(card(page).locator("svg[data-frame-id]")).toHaveCount(0);
  await publish();
  await expect(cells(page)).toHaveCount(0);
  await publish();
  await expect.poll(() => seconds(page)).toEqual([1, 1]);
  expect(state.writes).toEqual([]);
  expect(state.errors).toEqual([]);
});

test("recording heatmaps collect playback time, stay frozen while paused and reset on seeks and run changes", async ({
  page,
}) => {
  const state = await fixture(page, "recordings");
  await expect(object(page, 1, "archive")).toBeVisible();
  await toggle(page, "archive").check();
  await expect(cells(page, "archive")).toHaveCount(0);
  await play(page).click();
  await expect(slider(page)).toHaveValue(String(frameCount - 1));
  await expect(play(page)).toBeVisible();
  const total = await seconds(page, "archive");
  expect(total).toHaveLength(2);
  total.forEach((value) =>
    expect(value).toBeCloseTo((frameCount - 1) / fps, 6),
  );
  // Receipt-age renders and wall time while paused must not create object-time.
  await page.waitForTimeout(350);
  expect(await seconds(page, "archive")).toEqual(total);
  await slider(page).fill("5");
  await expect(
    card(page, "archive").getByRole("group", {
      name: "Tracked objects in frame 6",
      exact: true,
    }),
  ).toBeVisible();
  await expect(cells(page, "archive")).toHaveCount(0);
  await slider(page).fill("0");
  await expect(
    card(page, "archive").getByRole("group", {
      name: "Tracked objects in frame 1",
      exact: true,
    }),
  ).toBeVisible();
  await expect(cells(page, "archive")).toHaveCount(0);
  await play(page).click();
  await expect(slider(page)).toHaveValue(String(frameCount - 1));
  await expect(play(page)).toBeVisible();
  (await seconds(page, "archive")).forEach((value) =>
    expect(value).toBeCloseTo((frameCount - 1) / fps, 6),
  );
  await card(page, "archive")
    .getByText("Playback details", { exact: true })
    .click();
  await page
    .getByRole("combobox", { name: "Result run for archive", exact: true })
    .selectOption("older-run");
  await expect(
    card(page, "archive").getByRole("group", {
      name: "Tracked objects in frame 1",
      exact: true,
    }),
  ).toBeVisible();
  await expect(cells(page, "archive")).toHaveCount(0);
  expect(state.writes).toEqual([]);
  expect(state.errors).toEqual([]);
});

test("recording heatmaps remain on the worker renderer and color the source without blocking object selection", async ({
  page,
}) => {
  const state = await fixture(page, "recordings", true);
  const canvas = card(page, "archive").locator("canvas.recording-canvas");
  const sample = () =>
    page.evaluate(() => (window as any).heatmapSamples.at(-1));
  // The initial paused frame uses SVG. Only active playback creates the worker.
  await play(page).click();
  await expect(canvas).toHaveAttribute("data-renderer", "worker");
  await expect(play(page)).toBeVisible();
  const before = await sample();
  expect(before.index).toBe(frameCount - 1);
  expect(before.heatmap).toBeUndefined();
  await toggle(page, "archive").check();
  await play(page).click();
  await expect(canvas).toHaveAttribute("data-renderer", "worker");
  await expect(play(page)).toBeVisible();
  const hot = await sample();
  expect(hot.index).toBe(frameCount - 1);
  expect(hot.pixel).not.toEqual(before.pixel);
  expect(hot.pixel[0]).toBeGreaterThan(hot.pixel[2]);
  expect(hot.heatmap.cells).toHaveLength(2);
  hot.heatmap.cells.forEach((cell: { seconds: number }) =>
    expect(cell.seconds).toBeCloseTo((frameCount - 1) / fps, 6),
  );
  // Paused results retain the same heat and remain selectable in the SVG view.
  await expect(cells(page, "archive")).toHaveCount(2);
  await object(page, 1, "archive").click();
  await expect(object(page, 1, "archive")).toHaveAttribute(
    "aria-pressed",
    "true",
  );
  await object(page, 2, "archive").focus();
  await object(page, 2, "archive").press("Space");
  await expect(object(page, 2, "archive")).toHaveAttribute(
    "aria-pressed",
    "true",
  );
  await page
    .getByRole("button", { name: "Clear selected object", exact: true })
    .click();
  await toggle(page, "archive").uncheck();
  await expect(overlay(page, "archive")).toHaveCount(0);
  await play(page).click();
  await expect(canvas).toHaveAttribute("data-renderer", "worker");
  await expect(play(page)).toBeVisible();
  const cleared = await sample();
  expect(cleared.index).toBe(frameCount - 1);
  expect(cleared.heatmap).toBeUndefined();
  expect(cleared.pixel).toEqual(before.pixel);
  expect(state.writes).toEqual([]);
  expect(state.errors).toEqual([]);
});
