import { expect, test, type Locator, type Page } from "@playwright/test";
import type { Frame, Track } from "../src/domain";
import type { RecordingRun } from "../src/recordingPlayback";
import { openSession } from "./session";

const png = Buffer.from(
  "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=",
  "base64",
);
const image = `data:image/png;base64,${png.toString("base64")}`;
const run: RecordingRun = {
  id: "saved-run",
  camera_id: "archive",
  recording_id: "saved-source",
  state: "completed",
  created_at: "2026-12-17T12:00:00Z",
  finished_at: "2026-12-17T12:00:01Z",
  frame_count: 3,
  processed_frames: 3,
  fps: 3,
  width: 640,
  height: 360,
  duration_s: 1,
  settings: {},
};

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

function frame(camera: string, index = 0): Frame {
  const saved = camera === "archive";
  return {
    id: `${camera}-${index}`,
    camera_id: camera,
    session_id: saved ? run.id : "live-session",
    generation: 1,
    frame_index: index,
    sample_id: String(index),
    timestamp_s: index / 3,
    captured_at_unix_s: Date.now() / 1000,
    timestamp_source: saved ? "recording_media" : "capture",
    width: 640,
    height: 360,
    retained: false,
    image: saved
      ? `/api/recordings/${run.recording_id}/frames/${index}`
      : image,
    tracks: [
      track(1, [100, 80, 180, 200]),
      // The first box's right guide passes through this box's center.
      track(2, [260, 110, 340, 170]),
      ...(index === 2
        ? []
        : [track(3, [420 - index * 40, 230, 80, 40, Math.PI / 4], true)]),
    ],
  };
}

async function fixture(page: Page, workspace = "live") {
  const state = {
    frames: new Map(
      ["north", "south"].map((camera) => [camera, frame(camera)]),
    ),
    writes: [] as string[],
    errors: [] as string[],
  };
  page.on("pageerror", (error) => state.errors.push(error.message));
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
            recording_id: run.recording_id,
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
      return respond({ runs: [run] });
    if (path === "/api/cameras/archive/recording-runs/saved-run/frames") {
      const start = Number(url.searchParams.get("start"));
      const limit = Number(url.searchParams.get("limit"));
      return respond({
        run,
        frames: Array.from(
          { length: Math.min(limit, Math.max(0, run.frame_count - start)) },
          (_, offset) => frame("archive", start + offset),
        ),
      });
    }
    if (path.startsWith(`/api/recordings/${run.recording_id}/frames/`))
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
const object = (page: Page, id: number, camera = "north") =>
  card(page, camera).getByRole("button", {
    name: `Select Person track ${id}`,
    exact: true,
  });
const guides = (page: Page, camera = "north") =>
  card(page, camera).locator(".track-selection-guides");
const segments = (group: Locator) =>
  group
    .locator("line")
    .evaluateAll((lines) =>
      lines.map((line) =>
        ["x1", "y1", "x2", "y2"].map((name) => Number(line.getAttribute(name))),
      ),
    );
const rounded = (values: number[][]) =>
  values
    .map((value) => value.map((number) => Math.round(number * 1e5) / 1e5))
    .sort((left, right) => left[0] - right[0] || left[1] - right[1]);

test("selected guides are decorative and preserve pointer, keyboard and clear actions", async ({
  page,
}) => {
  const state = await fixture(page);
  await expect(object(page, 1)).toBeVisible();
  await expect(page.locator(".track-selection-guides")).toHaveCount(0);
  await object(page, 1).click();
  const group = guides(page);
  await expect(group.locator("line")).toHaveCount(4);
  expect(rounded(await segments(group))).toEqual(
    rounded([
      [140, 80, 140, 0],
      [180, 140, 640, 140],
      [140, 200, 140, 360],
      [100, 140, 0, 140],
    ]),
  );
  await expect(group).toHaveAttribute("aria-hidden", "true");
  await expect(group).toHaveCSS("pointer-events", "none");
  expect(
    await group.evaluate((element) => element.closest(".track-box")),
  ).toBeNull();
  const selectedColor = await object(page, 1).evaluate(
    (element) => getComputedStyle(element).color,
  );
  await expect(group.locator("line").first()).toHaveCSS(
    "stroke",
    selectedColor,
  );
  await expect(guides(page, "south")).toHaveCount(0);
  // Click exactly where a guide crosses another box, using image coordinates.
  const target = await object(page, 2)
    .locator("polygon")
    .evaluate((element) => {
      const point = new DOMPoint(300, 140).matrixTransform(
        (element as SVGGraphicsElement).getScreenCTM()!,
      );
      return { x: point.x, y: point.y };
    });
  await page.mouse.click(target.x, target.y);
  await expect(object(page, 2)).toHaveAttribute("aria-pressed", "true");
  await expect(object(page, 1)).toHaveAttribute("aria-pressed", "false");
  await object(page, 1).focus();
  await object(page, 1).press("Enter");
  await expect(object(page, 1)).toHaveAttribute("aria-pressed", "true");
  await expect(group.locator("line")).toHaveCount(4);
  await page
    .getByRole("button", { name: "Clear selected object", exact: true })
    .click();
  await expect(page.locator(".track-selection-guides")).toHaveCount(0);
  expect(state.writes).toEqual([]);
  expect(state.errors).toEqual([]);
});

test("live guides follow current geometry and isolate camera, session, generation and removed tracks", async ({
  page,
}) => {
  const state = await fixture(page);
  await object(page, 1).click();
  const moved = frame("north", 1);
  moved.tracks[0].geometry = [200, 100, 280, 220];
  state.frames.set("north", moved);
  await expect
    .poll(async () => rounded(await segments(guides(page))))
    .toEqual(
      rounded([
        [240, 100, 240, 0],
        [280, 160, 640, 160],
        [240, 220, 240, 360],
        [200, 160, 0, 160],
      ]),
    );
  await object(page, 1, "south").click();
  await expect(guides(page)).toHaveCount(0);
  await expect(guides(page, "south").locator("line")).toHaveCount(4);
  await object(page, 1).click();
  const restarted = {
    ...moved,
    id: "new-session",
    session_id: "replacement-session",
  };
  state.frames.set("north", restarted);
  await expect(guides(page)).toHaveCount(0);
  await expect(object(page, 1)).toHaveAttribute("aria-pressed", "false");
  await object(page, 1).click();
  await expect(guides(page).locator("line")).toHaveCount(4);
  state.frames.set("north", {
    ...restarted,
    id: "new-generation",
    generation: 2,
  });
  await expect(guides(page)).toHaveCount(0);
  await object(page, 1).click();
  await expect(guides(page).locator("line")).toHaveCount(4);
  state.frames.set("north", {
    ...restarted,
    id: "track-removed",
    generation: 2,
    tracks: [track(2, [260, 110, 340, 170])],
  });
  await expect(object(page, 1)).toHaveCount(0);
  await expect(guides(page)).toHaveCount(0);
  await expect(
    page.locator(".inspector").getByRole("heading", { name: "Person T1" }),
  ).toBeVisible();
  expect(state.errors).toEqual([]);
});

test("guides stay one pixel wide and end at image edges through letterboxing, enlargement and mobile layout", async ({
  page,
}) => {
  const state = await fixture(page);
  await object(page, 1).click();
  async function checkBounds(letterboxed = false) {
    const group = guides(page);
    await expect(group.locator("line")).toHaveCount(4);
    for (const line of await group.locator("line").all()) {
      await expect(line).toHaveAttribute("vector-effect", "non-scaling-stroke");
      await expect(line).toHaveCSS("stroke-width", "1px");
    }
    const bounds = await group.evaluate((element) => {
      const svg = (element as SVGGraphicsElement).ownerSVGElement!;
      const box = svg.getBoundingClientRect();
      const scale = Math.min(box.width / 640, box.height / 360);
      const image = {
        x: box.x + (box.width - 640 * scale) / 2,
        y: box.y + (box.height - 360 * scale) / 2,
        width: 640 * scale,
        height: 360 * scale,
      };
      const points = [...element.querySelectorAll("line")].map((line) => {
        const point = new DOMPoint(
          Number(line.getAttribute("x2")),
          Number(line.getAttribute("y2")),
        ).matrixTransform(line.getScreenCTM()!);
        return { x: point.x, y: point.y };
      });
      return { image, points, letterbox: image.y - box.y };
    });
    for (const point of bounds.points) {
      const { x, y, width, height } = bounds.image;
      expect(point.x).toBeGreaterThanOrEqual(x - 0.01);
      expect(point.x).toBeLessThanOrEqual(x + width + 0.01);
      expect(point.y).toBeGreaterThanOrEqual(y - 0.01);
      expect(point.y).toBeLessThanOrEqual(y + height + 0.01);
      expect(
        Math.min(
          Math.abs(point.x - x),
          Math.abs(point.x - x - width),
          Math.abs(point.y - y),
          Math.abs(point.y - y - height),
        ),
      ).toBeLessThan(0.01);
    }
    if (letterboxed) expect(bounds.letterbox).toBeGreaterThan(1);
  }
  await checkBounds(true);
  await page
    .getByRole("button", { name: "Enlarge north", exact: true })
    .click();
  await checkBounds();
  await page.setViewportSize({ width: 390, height: 844 });
  await checkBounds();
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= window.innerWidth,
    ),
  ).toBe(true);
  expect(state.errors).toEqual([]);
});

test("saved-frame oriented guides start at rotated side midpoints and update when seeking", async ({
  page,
}) => {
  const state = await fixture(page, "recordings");
  await object(page, 3, "archive").focus();
  await object(page, 3, "archive").press("Space");
  const group = guides(page, "archive");
  await expect(group.locator("line")).toHaveCount(4);
  const small = 20 / Math.sqrt(2);
  const large = 40 / Math.sqrt(2);
  expect(rounded(await segments(group))).toEqual(
    rounded([
      [420 + small, 230 - small, 640, 10],
      [420 + large, 230 + large, 550, 360],
      [420 - small, 230 + small, 290, 360],
      [420 - large, 230 - large, 190, 0],
    ]),
  );
  await page
    .getByRole("slider", { name: "Recording frame for archive", exact: true })
    .fill("1");
  await expect
    .poll(async () => rounded(await segments(group)))
    .toEqual(
      rounded([
        [380 + small, 230 - small, 610, 0],
        [380 + large, 230 + large, 510, 360],
        [380 - small, 230 + small, 250, 360],
        [380 - large, 230 - large, 150, 0],
      ]),
    );
  await page
    .getByRole("slider", { name: "Recording frame for archive", exact: true })
    .fill("2");
  await expect(object(page, 3, "archive")).toHaveCount(0);
  await expect(group).toHaveCount(0);
  expect(state.writes).toEqual([]);
  expect(state.errors).toEqual([]);
});
