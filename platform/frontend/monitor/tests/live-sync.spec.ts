import { expect, test, type Page } from "@playwright/test";
import { openSession } from "./session";

async function fixture(page: Page) {
  const response = await page.request.get("/api/cameras/north-gate/frame");
  const source = (await response.json()).frame;
  const jpeg = Buffer.from(source.image.split(",")[1], "base64");
  const epoch = Date.now() / 1000;
  const frames = new Map([
    ["sync-a", { index: 1, seconds: 0 }],
    ["sync-b", { index: 1, seconds: 0.04 }],
  ]);
  const requests = new Map<string, number>();
  const errors: string[] = [];
  const writes: string[] = [];
  page.on("pageerror", (error) => errors.push(error.message));
  await page.route("**/api/**", async (route) => {
    const request = route.request();
    const url = new URL(request.url());
    const path = url.pathname;
    if (request.method() !== "GET") writes.push(path);
    const respond = (json: unknown) => route.fulfill({ json });
    if (path === "/api/auth/session") return respond(openSession);
    if (path === "/api/cameras")
      return respond({
        cameras: [...frames.keys()].map((id) => ({
          id,
          source_type: "network",
          status: "live",
          health: null,
          archive: null,
          live: { enabled: true, fps: 10, width: 360, max_age_s: 5 },
        })),
      });
    if (path === "/api/camera-groups" || path === "/api/registry/groups")
      return respond({
        groups: [
          {
            id: "synchronized-demo",
            name: "Synchronized demo",
            camera_ids: [...frames.keys()],
            mode: "overlapping",
            active_version: "calibration-1",
            status: "calibrated",
            invalidated_reason: null,
          },
        ],
      });
    if (path === "/api/association/status")
      return respond({ available: false, status: "disabled", groups: [] });
    if (path.endsWith("/status")) return respond({ enabled: false });
    if (path === "/api/incidents/summary")
      return respond({ needs_review: 0, cameras: {} });
    if (path.endsWith("/events")) return respond({ events: [] });
    if (path.endsWith("/search"))
      return respond({ observations: [], truncated: false });
    if (path.endsWith("/live")) {
      const camera = path.split("/")[3];
      requests.set(camera, (requests.get(camera) || 0) + 1);
      const current = frames.get(camera)!;
      const id = `${camera}-${current.index}`;
      if (url.searchParams.get("after") === id)
        return route.fulfill({ status: 204 });
      const metadata = Buffer.from(
        JSON.stringify({
          ...source,
          id,
          camera_id: camera,
          session_id: `session-${camera}`,
          generation: 1,
          frame_index: current.index,
          sample_id: id,
          timestamp_s: current.seconds,
          captured_at_unix_s: epoch + current.seconds,
          timestamp_source: "capture",
          retained: false,
          image: undefined,
          tracks: [{ ...source.tracks[0], track_id: current.index }],
        }),
      );
      const length = Buffer.alloc(4);
      length.writeUInt32BE(metadata.length);
      return route.fulfill({
        contentType: "application/octet-stream",
        body: Buffer.concat([length, metadata, jpeg]),
      });
    }
    return route.fulfill({ status: 404, json: { error: "Not in fixture" } });
  });
  await page.goto("/#live");
  return { frames, requests, errors, writes };
}

const card = (page: Page, camera: string) =>
  page.getByRole("region", { name: camera, exact: true });
const overlay = (page: Page, camera: string, index: number) =>
  card(page, camera).getByRole("button", {
    name: `Select Person track ${index}`,
    exact: true,
  });

test("overlapping live views hold a fast camera until both decoded frames match, then commit together", async ({
  page,
}) => {
  const state = await fixture(page);
  for (const camera of ["sync-a", "sync-b"]) {
    await expect(overlay(page, camera, 1)).toBeVisible();
    await expect(card(page, camera)).toContainText("Receipt-aligned · 40 ms");
  }
  await page.evaluate(() => {
    const pairs: (string | null)[][] = [];
    (window as any).alignedPairs = pairs;
    new MutationObserver(() => {
      const labels = ["sync-a", "sync-b"].map(
        (camera) =>
          document
            .querySelector(
              `[aria-label="${camera}"] [role="button"][aria-label^="Select Person track"]`,
            )
            ?.getAttribute("aria-label") || null,
      );
      if (labels.every(Boolean)) pairs.push(labels);
    }).observe(document.querySelector(".camera-grid")!, {
      subtree: true,
      attributes: true,
      childList: true,
    });
  });
  const before = state.requests.get("sync-a") || 0;
  state.frames.set("sync-a", { index: 2, seconds: 1 });
  await expect
    .poll(() => state.requests.get("sync-a") || 0)
    .toBeGreaterThan(before + 1);
  await expect(overlay(page, "sync-a", 1)).toBeVisible();
  await expect(overlay(page, "sync-b", 1)).toBeVisible();
  state.frames.set("sync-b", { index: 2, seconds: 1.06 });
  await expect(overlay(page, "sync-a", 2)).toBeVisible();
  await expect(overlay(page, "sync-b", 2)).toBeVisible();
  const pairs = await page.evaluate(
    () => (window as any).alignedPairs as string[][],
  );
  expect(pairs.length).toBeGreaterThan(0);
  expect(pairs.every(([left, right]) => left === right)).toBe(true);
  expect(state.errors).toEqual([]);
  expect(state.writes).toEqual([]);
});

test("a stalled member expires both views; enlarging the healthy camera releases the synchronization wait", async ({
  page,
}) => {
  const state = await fixture(page);
  await expect(overlay(page, "sync-a", 1)).toBeVisible();
  await expect(overlay(page, "sync-b", 1)).toBeVisible();
  state.frames.set("sync-a", { index: 2, seconds: 1 });
  for (const camera of ["sync-a", "sync-b"]) {
    await expect(card(page, camera)).toContainText(
      "Waiting for aligned frames",
      { timeout: 3500 },
    );
    await expect(
      card(page, camera).locator("svg[aria-label^='Tracked objects at']"),
    ).toHaveCount(0);
  }
  await page
    .getByRole("button", { name: "Enlarge sync-a", exact: true })
    .click();
  await expect(overlay(page, "sync-a", 2)).toBeVisible();
  await expect(card(page, "sync-a")).not.toContainText("Receipt-aligned");
  await expect(card(page, "sync-b")).toHaveCount(0);
  expect(state.errors).toEqual([]);
  expect(state.writes).toEqual([]);
});
