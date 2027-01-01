import { expect, test, type Page } from "@playwright/test";
import type { IncidentEvent, IncidentType } from "../src/incidents";
import { openWorkspace } from "./navigation";
import { openSession } from "./session";

function alertEvent(
  id: string,
  cameraId: string,
  type: IncidentType = "dwell",
  reviewed = false,
): IncidentEvent {
  const now = Date.now() / 1000;
  return {
    id,
    camera_id: cameraId,
    type,
    zone_id: id,
    zone_name: id,
    zone_revision: 1,
    zone: {
      id,
      camera_id: cameraId,
      name: id,
      type,
      polygon: [
        [0, 0],
        [1, 0],
        [1, 1],
        [0, 1],
      ],
      dwell_seconds: 30,
      count_threshold: 2,
      class_ids: [0],
      enabled: true,
      notification_sound: false,
      revision: 1,
    },
    session_id: "alerts-session",
    generation: 1,
    track_id: 1,
    class_id: 0,
    count: 2,
    count_threshold: 2,
    started_at_unix_s: now - 30,
    captured_at_unix_s: now,
    dwell_seconds: 30,
    timestamp_s: 30,
    frame_index: 1,
    sample_id: id,
    width: 800,
    height: 450,
    encoded_width: 800,
    encoded_height: 450,
    track: null,
    acknowledged_at: reviewed ? new Date().toISOString() : null,
    created_at: new Date().toISOString(),
  };
}

async function mockAlerts(page: Page, initial: IncidentEvent[]) {
  const state = {
    events: initial,
    summaryUnavailable: false,
    summaryQueries: [] as string[],
    eventQueries: [] as {
      camera: string | null;
      state: string | null;
      type: string | null;
    }[],
    errors: [] as string[],
  };
  page.on("pageerror", (error) => state.errors.push(error.message));
  await page.route("**/api/**", async (route) => {
    const url = new URL(route.request().url());
    const respond = (json: unknown, status = 200) =>
      route.fulfill({ json, status });
    if (url.pathname === "/api/auth/session") return respond(openSession);
    if (url.pathname === "/api/camera-groups")
      return respond({
        groups: [
          {
            id: "north-only",
            name: "North entrance",
            camera_ids: ["north"],
            mode: "independent",
          },
        ],
      });
    if (url.pathname === "/api/cameras")
      return respond({
        cameras: ["north", "south"].map((id) => ({
          id,
          name: `${id} camera`,
          status: "offline",
          health: null,
          archive: null,
        })),
      });
    if (url.pathname === "/api/incidents/status")
      return respond({ enabled: true });
    if (url.pathname === "/api/incidents/summary") {
      state.summaryQueries.push(url.search);
      if (state.summaryUnavailable)
        return respond({ error: "Unavailable" }, 503);
      const needsReview = state.events.filter(
        (event) => !event.acknowledged_at,
      );
      return respond({
        needs_review: needsReview.length,
        cameras: Object.fromEntries(
          ["north", "south"].map((id) => [
            id,
            needsReview.filter((event) => event.camera_id === id).length,
          ]),
        ),
      });
    }
    if (url.pathname === "/api/incidents/events") {
      const query = {
        camera: url.searchParams.get("camera"),
        state: url.searchParams.get("state"),
        type: url.searchParams.get("type"),
      };
      state.eventQueries.push(query);
      return respond({
        events: state.events
          .filter(
            (event) =>
              event.camera_id === query.camera &&
              (query.state === "all" ||
                (query.state === "reviewed"
                  ? Boolean(event.acknowledged_at)
                  : !event.acknowledged_at)) &&
              (!query.type || event.type === query.type),
          )
          .slice(0, 100),
      });
    }
    if (url.pathname === "/api/incidents/zones") return respond({ zones: [] });
    if (url.pathname.endsWith("/frame")) return respond({ frame: null });
    if (url.pathname.endsWith("/status")) return respond({ enabled: false });
    return respond({});
  });
  return state;
}

test("the all-camera review badge keeps the exact count across groups and navigation", async ({
  page,
}) => {
  await page.clock.install();
  const state = await mockAlerts(
    page,
    Array.from({ length: 121 }, (_, index) =>
      alertEvent(`south-${index}`, "south"),
    ),
  );
  await page.goto("/");
  const alerts = page.getByRole("link", { name: "Alerts", exact: true });
  const badge = alerts.locator(".nav-alert-count");
  await expect(badge).toHaveText("99+");
  await expect(alerts).toHaveAccessibleDescription(
    "121 alerts need review across cameras and groups.",
  );
  await page
    .getByLabel("Camera group", { exact: true })
    .selectOption("group:north-only");
  for (const workspace of ["Search", "Rules", "Alerts"]) {
    await openWorkspace(page, workspace);
    await expect(badge).toHaveText("99+");
    await expect(alerts).toHaveAccessibleDescription(
      "121 alerts need review across cameras and groups.",
    );
  }
  await page
    .getByRole("combobox", { name: "Camera", exact: true })
    .selectOption("south");
  await expect(page.locator(".incident-list button")).toHaveCount(100);
  await expect(alerts).toHaveAccessibleDescription(
    "121 alerts need review across cameras and groups.",
  );
  state.events = [];
  const polls = state.summaryQueries.length;
  await page.clock.runFor(5100);
  await expect.poll(() => state.summaryQueries.length).toBeGreaterThan(polls);
  await expect(badge).toHaveCount(0);
  await expect(alerts).toHaveAccessibleDescription(
    "0 alerts need review across cameras and groups.",
  );
  expect(state.summaryQueries.every((query) => query === "")).toBe(true);
  expect(state.errors).toEqual([]);
});

test("an unavailable review count is explicit and recovers on the next poll", async ({
  page,
}) => {
  await page.clock.install();
  const state = await mockAlerts(page, [alertEvent("retained", "south")]);
  await page.goto("/");
  const alerts = page.getByRole("link", { name: "Alerts", exact: true });
  const badge = alerts.locator(".nav-alert-count");
  await expect(badge).toHaveText("1");
  state.summaryUnavailable = true;
  await page.clock.runFor(5100);
  await expect(badge).toHaveText("?");
  await expect(alerts).toHaveAccessibleDescription(
    "The number of alerts needing review is unavailable. Retrying.",
  );
  state.summaryUnavailable = false;
  await page.clock.runFor(5100);
  await expect(badge).toHaveText("1");
  await expect(alerts).toHaveAccessibleDescription(
    "1 alerts need review across cameras and groups.",
  );
  expect(state.errors).toEqual([]);
});

test("camera, review status and alert rule type filter the server inbox", async ({
  page,
}) => {
  const state = await mockAlerts(page, [
    alertEvent("north-dwell-open", "north"),
    alertEvent("north-occupancy-open", "north", "occupancy"),
    alertEvent("north-dwell-reviewed", "north", "dwell", true),
    alertEvent("south-dwell-open", "south"),
  ]);
  await page.goto("/#incidents");
  const inbox = page.getByRole("region", { name: "Alert inbox", exact: true });
  const entries = inbox.locator(".incident-list button");
  const review = page.getByRole("combobox", {
    name: "Review status",
    exact: true,
  });
  const rule = page.getByRole("combobox", { name: "Rule type", exact: true });
  await expect(review).toHaveValue("open");
  await expect(entries).toHaveCount(2);
  await expect(rule.locator("option")).toHaveText([
    "All rule types",
    "Dwell",
    "Region entry",
    "Region exit",
    "Line crossing",
    "Occupancy / queue",
  ]);
  await rule.selectOption("dwell");
  await expect(entries).toHaveCount(1);
  await expect(entries).toContainText("north-dwell-open");
  await review.selectOption("reviewed");
  await expect(entries).toHaveCount(1);
  await expect(entries).toContainText("north-dwell-reviewed");
  await review.selectOption("all");
  await expect(entries).toHaveCount(2);
  await rule.selectOption("all");
  await expect(entries).toHaveCount(3);
  await page
    .getByRole("combobox", { name: "Camera", exact: true })
    .selectOption("south");
  await expect(entries).toHaveCount(1);
  await expect(entries).toContainText("south-dwell-open");
  expect(state.eventQueries).toEqual(
    expect.arrayContaining([
      { camera: "north", state: "open", type: "dwell" },
      { camera: "north", state: "reviewed", type: "dwell" },
      { camera: "north", state: "all", type: "dwell" },
      { camera: "north", state: "all", type: null },
    ]),
  );
  expect(state.errors).toEqual([]);
});
