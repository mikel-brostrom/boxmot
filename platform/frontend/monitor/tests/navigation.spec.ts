import { expect, test } from "@playwright/test";
import { openWorkspace } from "./navigation";
import { openSession } from "./session";

test.beforeEach(async ({ page }) => {
  await page.route("**/api/**", async (route) => {
    const path = new URL(route.request().url()).pathname;
    if (path === "/api/auth/session")
      return route.fulfill({ json: openSession });
    if (path.endsWith("/status"))
      return route.fulfill({ json: { enabled: false } });
    return route.fulfill({ json: { cameras: [], groups: [] } });
  });
});

test("navigation separates the workspace, setup and advanced tools", async ({
  page,
}) => {
  await page.goto("/");
  const nav = page.getByRole("navigation", { name: "Main navigation" });
  await expect(
    nav.getByRole("group", { name: "Workspace" }).getByRole("link"),
  ).toHaveText(["Live view", "Recordings", "Alerts", "Search"]);
  await expect(
    nav.getByRole("group", { name: "Setup" }).getByRole("link"),
  ).toHaveText(["Cameras", "Rules"]);
  await expect(nav.getByRole("link", { name: "Live view" })).toHaveAttribute(
    "aria-current",
    "page",
  );
  await expect(page.getByRole("heading", { level: 1 })).toHaveText("Live view");
  await expect(nav.getByRole("link", { name: "Calibration" })).toBeHidden();
  await expect(page.locator(".inspector")).toHaveCount(0);
  await expect(page.getByRole("button", { name: "Live monitor" })).toHaveCount(
    0,
  );
  await nav.getByRole("link", { name: "Rules" }).click();
  await expect(page.getByRole("heading", { level: 1 })).toHaveText("Rules");
  await expect(nav.locator('[aria-current="page"]')).toHaveText("Rules");
  await expect(page.getByRole("heading", { level: 1 })).toBeFocused();
});

test("page URLs survive reload and browser back and forward", async ({
  page,
}) => {
  await page.goto("/#recordings");
  const nav = page.getByRole("navigation", { name: "Main navigation" });
  await expect(page.getByRole("heading", { level: 1 })).toHaveText(
    "Recordings",
  );
  await expect(nav.locator('[aria-current="page"]')).toHaveText("Recordings");
  await page.reload();
  await expect(page.getByRole("heading", { level: 1 })).toHaveText(
    "Recordings",
  );
  await nav.getByRole("link", { name: "Cameras", exact: true }).click();
  await expect(page).toHaveURL(/#cameras$/);
  await nav.getByRole("link", { name: "Alerts", exact: true }).click();
  await expect(page).toHaveURL(/#incidents$/);
  await page.goBack();
  await expect(page.getByRole("heading", { level: 1 })).toHaveText("Cameras");
  await expect(nav.locator('[aria-current="page"]')).toHaveText("Cameras");
  await page.goBack();
  await expect(page.getByRole("heading", { level: 1 })).toHaveText(
    "Recordings",
  );
  await page.goForward();
  await page.goForward();
  await expect(page.getByRole("heading", { level: 1 })).toHaveText("Alerts");
  await page.reload();
  await expect(page.getByRole("heading", { level: 1 })).toHaveText("Alerts");
});

test("advanced tools can be opened with a keyboard and linked directly", async ({
  page,
}) => {
  await page.goto("/");
  const nav = page.getByRole("navigation", { name: "Main navigation" });
  const advanced = nav.locator("summary", { hasText: "Advanced" });
  await advanced.focus();
  await page.keyboard.press("Enter");
  const calibration = nav.getByRole("link", { name: "Calibration" });
  await expect(calibration).toBeVisible();
  await page.keyboard.press("Tab");
  await expect(calibration).toBeFocused();
  await page.keyboard.press("Enter");
  await expect(page).toHaveURL(/#calibration$/);
  await expect(page.getByRole("heading", { level: 1 })).toHaveText(
    "Calibration",
  );
  await page.reload();
  await expect(calibration).toBeVisible();
  await expect(calibration).toHaveAttribute("aria-current", "page");
});

test("mobile menu opens, closes on Escape and follows the selected workflow", async ({
  page,
}) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto("/");
  const nav = page.getByRole("navigation", { name: "Main navigation" });
  const menu = page.getByRole("button", { name: "Menu", exact: true });
  await expect(menu).toHaveAttribute("aria-expanded", "false");
  await expect(nav).toBeHidden();
  await menu.click();
  await expect(nav).toBeVisible();
  await nav.getByRole("link", { name: "Cameras", exact: true }).focus();
  await page.keyboard.press("Escape");
  await expect(nav).toBeHidden();
  await expect(menu).toBeFocused();
  await page.keyboard.press("Enter");
  await nav.getByRole("link", { name: "Recordings" }).click();
  await expect(nav).toBeHidden();
  await expect(page).toHaveURL(/#recordings$/);
  await expect(page.getByRole("heading", { level: 1 })).toHaveText(
    "Recordings",
  );
  await expect(page.getByRole("heading", { level: 1 })).toBeFocused();
  await page.reload();
  await expect(page.getByRole("heading", { level: 1 })).toHaveText(
    "Recordings",
  );
  await expect(nav).toBeHidden();
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= window.innerWidth,
    ),
  ).toBe(true);
});

test("skip link goes to the current page without changing its URL", async ({
  page,
}) => {
  await page.goto("/#incidents");
  const skip = page.getByRole("link", { name: "Skip to content" });
  await skip.focus();
  await page.keyboard.press("Enter");
  await expect(page.getByRole("heading", { level: 1 })).toBeFocused();
  await expect(page).toHaveURL(/#incidents$/);
});

test("Live and Recordings isolate sources, requests and selected objects", async ({
  page,
}) => {
  const jpeg = Buffer.from(
    "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAgGBgcGBQgHBwcJCQgKDBQNDAsLDBkSEw8UHRofHh0aHBwgJC4nICIsIxwcKDcpLDAxNDQ0Hyc5PTgyPC4zNDL/2wBDAQkJCQwLDBgNDRgyIRwhMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjL/wAARCAABAAEDASIAAhEBAxEB/8QAHwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUFBAQAAAF9AQIDAAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAkM2JyggkKFhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKTlJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/8QAHwEAAwEBAQEBAQEBAQAAAAAAAAECAwQFBgcICQoL/8QAtREAAgECBAQDBAcFBAQAAQJ3AAECAxEEBSExBhJBUQdhcRMiMoEIFEKRobHBCSMzUvAVYnLRChYkNOEl8RcYGRomJygpKjU2Nzg5OkNERUZHSElKU1RVVldYWVpjZGVmZ2hpanN0dXZ3eHl6goOEhYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0tba3uLm6wsPExcbHyMnK0tPU1dbX2Nna4uPk5ebn6Onq8vP09fb3+Pn6/9oADAMBAAIRAxEAPwD3+iiigD//2Q==",
    "base64",
  );
  const sourceFrame = {
    session_id: "live-session",
    generation: 1,
    sample_id: "live-sample",
    timestamp_s: 0,
    timestamp_source: "capture",
    width: 640,
    height: 480,
  };
  const requests = { live: 0, offline: 0, saved: 0 };
  const errors: string[] = [];
  page.on("pageerror", (error) => errors.push(error.message));
  const track = (id: number) => ({
    track_id: id,
    class_id: 0,
    class_name: "Person",
    geometry_mode: "aabb",
    geometry: [10, 20, 100, 140],
    score: 0.9,
    attributes: null,
  });
  const run = {
    id: "saved-run",
    camera_id: "saved-camera",
    recording_id: "uploaded-sequence",
    state: "completed",
    created_at: "2026-12-12T12:00:00Z",
    finished_at: "2026-12-12T12:00:01Z",
    frame_count: 2,
    processed_frames: 2,
    fps: 2,
    width: 640,
    height: 480,
    duration_s: 1,
    settings: {},
  };
  await page.route("**/api/**", async (route) => {
    const url = new URL(route.request().url());
    const path = url.pathname;
    const respond = (json: unknown) => route.fulfill({ json });
    if (path === "/api/cameras")
      return respond({
        cameras: [
          {
            id: "live-camera",
            source_type: "network",
            status: "live",
            health: null,
            archive: null,
            live: { enabled: true, fps: 10, width: 640, max_age_s: 5 },
          },
          // Legacy network cameras can omit source_type; offline is a status,
          // not an indication that this is an uploaded recording.
          {
            id: "offline-camera",
            status: "offline",
            health: null,
            archive: null,
          },
          {
            id: "saved-camera",
            source_type: "recording",
            recording_id: run.recording_id,
            status: "offline",
            health: null,
            archive: null,
          },
        ],
      });
    if (path === "/api/cameras/live-camera/live") {
      requests.live++;
      const metadata = Buffer.from(
        JSON.stringify({
          ...sourceFrame,
          image: undefined,
          id: `live-${requests.live}`,
          camera_id: "live-camera",
          frame_index: requests.live,
          retained: false,
          captured_at_unix_s: Date.now() / 1000,
          tracks: [track(42)],
        }),
      );
      const length = Buffer.alloc(4);
      length.writeUInt32BE(metadata.length);
      return route.fulfill({
        contentType: "application/octet-stream",
        body: Buffer.concat([length, metadata, jpeg]),
      });
    }
    if (path === "/api/cameras/offline-camera/frame") {
      requests.offline++;
      return respond({ frame: null });
    }
    if (path === "/api/cameras/saved-camera/recording-runs") {
      requests.saved++;
      return respond({ runs: [run] });
    }
    if (path === "/api/cameras/saved-camera/recording-runs/saved-run/frames") {
      requests.saved++;
      const start = Number(url.searchParams.get("start"));
      return respond({
        run,
        frames: Array.from({ length: Math.max(0, 2 - start) }, (_, offset) => {
          const index = start + offset;
          return {
            id: `saved-${index}`,
            camera_id: run.camera_id,
            session_id: run.id,
            generation: 1,
            frame_index: index,
            sample_id: String(index),
            timestamp_s: index / run.fps,
            captured_at_unix_s: 1700000000 + index / run.fps,
            timestamp_source: "recording_media",
            width: run.width,
            height: run.height,
            retained: false,
            image: `/api/recordings/uploaded-sequence/frames/${index}`,
            tracks: [track(99)],
          };
        }),
      });
    }
    if (path.startsWith("/api/recordings/uploaded-sequence/frames/")) {
      requests.saved++;
      return route.fulfill({ contentType: "image/jpeg", body: jpeg });
    }
    if (path.endsWith("/search"))
      return respond({ observations: [], truncated: false });
    return route.fallback();
  });
  const live = page.getByRole("region", { name: "live-camera", exact: true });
  const offline = page.getByRole("region", {
    name: "offline-camera",
    exact: true,
  });
  const saved = page.getByRole("region", { name: "saved-camera", exact: true });
  await page.goto("/#live");
  await expect(
    live.getByRole("button", { name: "Select Person track 42" }),
  ).toBeVisible();
  await expect(offline).toBeVisible();
  await expect(offline).toContainText("Offline");
  await expect(saved).toHaveCount(0);
  expect(requests.saved).toBe(0);
  await live.getByRole("button", { name: "Select Person track 42" }).click();
  await expect(page.locator(".inspector")).toBeVisible();
  await live.getByRole("button", { name: "Enlarge live-camera" }).click();
  await expect(offline).toHaveCount(0);

  await openWorkspace(page, "Recordings");
  await expect(
    saved.getByRole("button", { name: "Select Person track 99" }),
  ).toBeVisible();
  await expect(live).toHaveCount(0);
  await expect(offline).toHaveCount(0);
  await expect(page.locator(".inspector")).toHaveCount(0);
  await expect(page.locator(".object-section tbody tr")).toHaveCount(1);
  await expect(page.locator(".object-section tbody")).toContainText(
    "saved-camera",
  );
  await expect(page.locator(".object-section tbody")).not.toContainText(
    "live-camera",
  );
  const pausedLive = requests.live;
  const pausedOffline = requests.offline;
  await page.waitForTimeout(350);
  expect(requests.live).toBe(pausedLive);
  expect(requests.offline).toBe(pausedOffline);
  expect(requests.saved).toBeGreaterThan(0);
  await saved.getByRole("button", { name: "Select Person track 99" }).click();
  await expect(page.locator(".inspector")).toBeVisible();
  await saved.getByRole("button", { name: "Enlarge saved-camera" }).click();

  await openWorkspace(page, "Live view");
  await expect(
    live.getByRole("button", { name: "Select Person track 42" }),
  ).toBeVisible();
  await expect(offline).toBeVisible();
  await expect(saved).toHaveCount(0);
  await expect(page.locator(".inspector")).toHaveCount(0);
  await expect(page.locator(".object-section tbody tr")).toHaveCount(1);
  await expect(page.locator(".object-section tbody")).not.toContainText(
    "saved-camera",
  );
  const pausedSaved = requests.saved;
  await expect.poll(() => requests.live).toBeGreaterThan(pausedLive + 1);
  expect(requests.saved).toBe(pausedSaved);
  expect(errors).toEqual([]);
});
