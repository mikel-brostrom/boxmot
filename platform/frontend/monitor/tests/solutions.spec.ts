import { openSession } from "./session";
import { expect, test, type Page } from "@playwright/test";
import type { IncidentAnalytics } from "../src/analytics";
import type { IncidentEvent, RuleType, IncidentZone } from "../src/incidents";

const image =
  "data:image/svg+xml," +
  encodeURIComponent(
    '<svg xmlns="http://www.w3.org/2000/svg" width="800" height="450"><rect width="800" height="450" fill="#23463e"/></svg>',
  );
const track = {
  track_id: 42,
  class_id: 0,
  class_name: "Person",
  geometry_mode: "aabb",
  geometry: [200, 80, 320, 300],
  score: 0.9,
  attributes: null,
};
const polygon: [number, number][] = [
  [0.1, 0.1],
  [0.9, 0.1],
  [0.9, 0.9],
  [0.1, 0.9],
];

function zone(type: RuleType, id = "rule"): IncidentZone {
  return {
    id,
    camera_id: "north",
    name: type === "line_crossing" ? "Door line" : "Queue area",
    type,
    polygon:
      type === "line_crossing"
        ? [
            [0.1, 0.5],
            [0.9, 0.5],
          ]
        : polygon,
    dwell_seconds: type === "dwell" ? 3 : type === "occupancy" ? 2 : 0,
    ...(type === "occupancy" ? { count_threshold: 2 } : {}),
    ...(type === "line_crossing" ? { direction: "a_to_b" as const } : {}),
    class_ids: [0],
    enabled: true,
    notification_sound: false,
    revision: 1,
  };
}
function event(rule: IncidentZone, now: number): IncidentEvent {
  if (rule.type === "region_count")
    throw new Error("Counting does not create incidents.");
  return {
    id: "incident-1",
    camera_id: "north",
    type: rule.type!,
    zone_id: rule.id,
    zone_name: rule.name,
    zone_revision: rule.revision,
    zone: structuredClone(rule),
    session_id: "session",
    generation: 1,
    track_id: rule.type === "occupancy" ? null : 42,
    class_id: rule.type === "occupancy" ? null : 0,
    track: rule.type === "occupancy" ? null : track,
    ...(rule.type === "occupancy"
      ? {
          count: 40,
          count_threshold: 2,
          tracks: Array.from({ length: 32 }, (_, index) => ({
            ...track,
            track_id: index + 42,
          })),
          evidence_truncated: true,
        }
      : {}),
    ...(rule.type === "line_crossing" ? { direction: "a_to_b" as const } : {}),
    ...(rule.type === "occupancy" || rule.type === "dwell"
      ? {
          visit_dwell_seconds: 12,
          visit_last_seen_at_unix_s: now,
          visit_status: "active" as const,
        }
      : {}),
    started_at_unix_s: now - 12,
    captured_at_unix_s: now,
    dwell_seconds: rule.dwell_seconds,
    timestamp_s: 12,
    frame_index: 42,
    sample_id: "sample",
    width: 800,
    height: 450,
    encoded_width: 800,
    encoded_height: 450,
    acknowledged_at: null,
    created_at: new Date(now * 1000).toISOString(),
  };
}

async function mockPlatform(page: Page, initial: IncidentZone[] = []) {
  const now = Date.now() / 1000;
  const state = {
    zones: initial,
    events: [] as IncidentEvent[],
    saved: [] as Record<string, unknown>[],
    errors: [] as string[],
    cameraPolls: 0,
    ready: true,
    analytics: {
      session_id: "session",
      generation: 1,
      started_at_unix_s: now - 30,
      captured_at_unix_s: now,
      rules: [],
      heatmap: {
        width: 32,
        height: 18,
        window_seconds: 60,
        bucket_seconds: 1,
        values: Array.from({ length: 576 }, (_, i) => (i === 100 ? 4 : 0)),
      },
    } as IncidentAnalytics,
  };
  page.on("pageerror", (error) => state.errors.push(error.message));
  await page.route("**/api/**", async (route) => {
    const request = route.request(),
      path = new URL(request.url()).pathname;
    const respond = (json: unknown, status = 200) =>
      route.fulfill({ json, status });
    if (path === "/api/auth/session") return respond(openSession);
    if (path === "/api/camera-groups") return respond({ groups: [] });
    if (path === "/api/cameras") {
      state.cameraPolls++;
      return respond({
        cameras: [
          {
            id: "north",
            name: "North camera",
            status: state.ready ? "live" : "offline",
            archive: null,
            health: {
              ready: state.ready,
              frames: 10,
              dropped_frames: 0,
              mean_frame_ms: 10,
              frame_age_s: 0,
              incidents: { analytics: state.analytics },
            },
          },
        ],
      });
    }
    if (path.endsWith("/frame"))
      return respond({
        frame: {
          id: "frame",
          camera_id: "north",
          session_id: "session",
          generation: 1,
          frame_index: 42,
          sample_id: "sample",
          timestamp_s: 12,
          captured_at_unix_s: now,
          timestamp_source: "capture",
          width: 800,
          height: 450,
          image,
          tracks: [track],
        },
      });
    if (path === "/api/incidents/status") return respond({ enabled: true });
    if (path === "/api/incidents/summary") {
      const needsReview = state.events.filter(
        (event) => !event.acknowledged_at,
      );
      return respond({
        needs_review: needsReview.length,
        cameras: { north: needsReview.length },
      });
    }
    if (path === "/api/incidents/zones" && request.method() === "GET")
      return respond({ zones: state.zones });
    if (path === "/api/incidents/zones" && request.method() === "POST") {
      const body = request.postDataJSON();
      state.saved.push(body);
      const existing = state.zones.find((rule) => rule.id === body.id);
      const saved = {
        ...body,
        id: existing?.id || "rule",
        revision: (existing?.revision || 0) + 1,
      };
      state.zones = [
        ...state.zones.filter((rule) => rule.id !== saved.id),
        saved,
      ];
      if (!state.events.length && body.type !== "region_count")
        state.events = [
          event(saved, await page.evaluate(() => Date.now() / 1000)),
        ];
      return respond({ zone: saved });
    }
    if (path === "/api/incidents/events")
      return respond({
        events: state.events.filter(
          (event) =>
            new URL(request.url()).searchParams.get("state") === "all" ||
            !event.acknowledged_at,
        ),
      });
    if (path === "/api/incidents/events/incident-1")
      return respond({ event: { ...state.events[0], image } });
    if (path === "/api/incidents/events/incident-1/ack") {
      state.events[0].acknowledged_at = new Date().toISOString();
      return respond({ event: state.events[0] });
    }
    return respond({});
  });
  return state;
}

for (const type of [
  "region_count",
  "dwell",
  "region_entry",
  "region_exit",
  "line_crossing",
  "occupancy",
] as const) {
  test(`${type}: create, inspect evidence and notification, edit, disable and acknowledge`, async ({
    page,
  }) => {
    await page.clock.install();
    const state = await mockPlatform(page);
    await page.goto("/");
    await expect.poll(() => state.cameraPolls).toBeGreaterThan(1);
    await page.getByRole("link", { name: "Rules", exact: true }).click();
    await page.getByRole("button", { name: "New rule", exact: true }).click();
    const names = {
      region_count: "Region counting",
      dwell: "Dwell",
      region_entry: "Region entry",
      region_exit: "Region exit",
      line_crossing: "Line crossing",
      occupancy: "Occupancy / queue",
    };
    await page.getByRole("radio", { name: names[type], exact: true }).check();
    const canvas = page.getByRole("img", {
      name: "Draw a zone on north",
      exact: true,
    });
    await expect(canvas).toBeVisible();
    const bounds = (await canvas.boundingBox())!;
    const points =
      type === "line_crossing"
        ? [
            [0.1, 0.5],
            [0.9, 0.5],
          ]
        : polygon;
    for (const [x, y] of points)
      await canvas.click({
        position: { x: bounds.width * x, y: bounds.height * y },
      });
    if (type === "line_crossing") {
      await expect(
        page.getByText("2 / 2 points", { exact: true }),
      ).toBeVisible();
      await expect(canvas.locator("polyline")).toHaveCount(1);
      await expect(canvas.locator(".incident-line-side")).toHaveText([
        "A",
        "B",
      ]);
      await page.getByLabel("Crossing direction").selectOption("a_to_b");
      await expect(page.getByLabel("Dwell time (seconds)")).toHaveCount(0);
    } else if (type === "occupancy") {
      await page.getByLabel("Occupancy threshold (objects)").fill("2");
      await page.getByLabel("Hold time (seconds)").fill("2");
    } else if (type === "dwell")
      await page.getByLabel("Dwell time (seconds)").fill("3");
    else await expect(page.getByLabel("Dwell time (seconds)")).toHaveCount(0);
    await page.getByLabel("Rule name", { exact: true }).fill("Test rule");
    await page.getByRole("button", { name: "Save rule", exact: true }).click();
    await expect(
      page.getByText('Rule "Test rule" created', { exact: true }),
    ).toBeVisible();
    expect(state.saved[0].type).toBe(type);
    expect(state.saved[0].dwell_seconds).toBe(
      type === "dwell" ? 3 : type === "occupancy" ? 2 : 0,
    );
    expect(state.saved[0].polygon).toHaveLength(points.length);
    expect(state.saved[0].direction).toBe(
      type === "line_crossing" ? "a_to_b" : undefined,
    );
    expect(state.saved[0].count_threshold).toBe(
      type === "occupancy" ? 2 : undefined,
    );
    if (type !== "region_count") {
      await page.getByRole("link", { name: "Alerts", exact: true }).click();
      const title = `${type === "dwell" ? "Dwell alert" : type === "region_entry" ? "Region entry" : type === "region_exit" ? "Region exit" : type === "line_crossing" ? "Line crossing" : "Occupancy alert"} — Test rule`;
      await page.locator(".incident-list button").click();
      const detail = page.getByRole("region", { name: "Selected alert" });
      await expect(detail.getByRole("heading", { name: title })).toBeVisible();
      await expect(detail.locator(".incident-track-overlay")).toHaveCount(
        type === "occupancy" ? 32 : 1,
      );
      if (type === "occupancy") {
        await expect(
          detail.getByText("40 objects", { exact: true }),
        ).toBeVisible();
        await expect(
          detail.getByText(/Only the first 32 objects/),
        ).toBeVisible();
        await expect(detail.locator(".incident-summary")).toContainText(
          "Observed count has stayed at or above 2 for 12s.",
        );
      } else if (type === "line_crossing") {
        await expect(detail.locator(".incident-summary")).toHaveText(
          "Person #42 crossed the line A → B.",
        );
        await expect(
          detail.locator("polyline.incident-zone-overlay"),
        ).toHaveCount(1);
      } else if (type !== "dwell")
        await expect(detail.locator(".incident-summary")).toHaveText(
          `Person #42 ${type === "region_entry" ? "entered" : "left"} the region.`,
        );
      await page.clock.runFor(5100);
      const notification = page.getByRole("article", {
        name: title,
        exact: true,
      });
      await expect(notification).toBeVisible();
      await expect(notification).toContainText(title);
      await expect(notification.getByRole("img")).toHaveCount(0);
      await expect(
        notification.getByRole("button", { name: "View alert", exact: true }),
      ).toBeVisible();
      await expect(
        notification.getByRole("button", {
          name: "Mark as reviewed",
          exact: true,
        }),
      ).toHaveCount(0);
      await notification
        .getByRole("button", { name: "Dismiss notification" })
        .click();
      await page.getByRole("link", { name: "Rules", exact: true }).click();
    } else {
      await expect(
        page.getByRole("checkbox", { name: "Play notification sound" }),
      ).toHaveCount(0);
      expect(state.events).toEqual([]);
      expect(state.saved[0].notification_sound).toBe(false);
    }
    await page
      .getByRole("button", { name: "Edit Test rule", exact: true })
      .click();
    await expect(
      page.getByRole("radio", { name: names[type], exact: true }),
    ).toBeChecked();
    await page.getByText("Advanced: object classes", { exact: true }).click();
    await page.getByLabel("Class IDs", { exact: true }).fill("0, 2");
    await page
      .getByRole("button", { name: "Save rule changes", exact: true })
      .click();
    await expect.poll(() => state.zones[0].revision).toBe(2);
    expect(state.saved[1].type).toBe(type);
    expect(state.saved[1].revision).toBe(1);
    expect(state.saved[1].class_ids).toEqual([0, 2]);
    await page
      .getByRole("button", { name: "Disable Test rule", exact: true })
      .click();
    await expect(
      page.getByRole("button", { name: "Enable Test rule", exact: true }),
    ).toBeVisible();
    expect(state.saved[2].type).toBe(type);
    expect(state.saved[2].revision).toBe(2);
    expect(state.saved[2].enabled).toBe(false);
    if (type !== "region_count") {
      expect(state.events[0].zone.revision).toBe(1);
      await page.getByRole("link", { name: "Alerts", exact: true }).click();
      await page.locator(".incident-list button").click();
      const detail = page.getByRole("region", { name: "Selected alert" });
      await detail
        .getByRole("button", { name: "Mark as reviewed", exact: true })
        .click();
      await expect(
        detail.getByRole("button", { name: "Reviewed", exact: true }),
      ).toBeDisabled();
      await expect(
        page.getByText("No alerts need review.", { exact: true }),
      ).toBeVisible();
    }
    expect(state.errors).toEqual([]);
  });
}

test("live region counts, directional totals and weighted heatmap distinguish zero from unavailable", async ({
  page,
}) => {
  await page.clock.install();
  const rules = [zone("occupancy", "queue"), zone("line_crossing", "line")];
  const state = await mockPlatform(page, rules);
  state.analytics.rules = rules.map((rule) => ({
    id: rule.id,
    revision: 1,
    type: rule.type!,
    count: rule.type === "line_crossing" ? null : 3,
    peak_count: 7,
    entries: 8,
    exits: 5,
    crossings_a_to_b: 6,
    crossings_b_to_a: 2,
    max_dwell_seconds: 20,
    mean_dwell_seconds: 10,
    threshold_active: rule.type === "occupancy",
    condition_dwell_seconds: 12,
  }));
  await page.goto("/");
  await page.getByRole("link", { name: "Rules", exact: true }).click();
  const analytics = page.getByRole("region", { name: "Camera analytics" });
  await expect(analytics.getByText("Live", { exact: true })).toBeVisible();
  const queue = analytics.getByRole("row", { name: /Queue area/ });
  const line = analytics.getByRole("row", { name: /Door line/ });
  await expect(queue.locator("td").nth(0)).toHaveText("3");
  await expect(queue).toContainText("8 / 5");
  await expect(queue).toContainText("20s / 10s");
  await expect(queue).toContainText("Reached · 12s");
  await expect(line.locator("td").nth(0)).toHaveText("—");
  await expect(line).toContainText("6 / 2");
  await analytics
    .getByText("Activity heatmap · last 60 seconds", { exact: true })
    .click();
  const heatmap = analytics.getByRole("img", {
    name: "Centroid activity heatmap for North camera",
  });
  await expect(heatmap.locator("rect")).toHaveCount(1);
  await expect(heatmap.locator("rect")).toHaveAttribute("x", "4");
  await expect(heatmap.locator("rect")).toHaveAttribute("y", "3");
  await expect(heatmap.locator("rect title")).toHaveText("4.00 object-seconds");
  state.analytics.rules[0].count = 0;
  state.analytics.rules[0].threshold_active = false;
  state.analytics.rules[0].max_dwell_seconds =
    state.analytics.rules[0].mean_dwell_seconds = 0;
  await page.clock.runFor(4100);
  await expect(queue.locator("td").nth(0)).toHaveText("0");
  await expect(queue).toContainText("Below threshold");
  await page.clock.runFor(16000);
  await expect(
    analytics.getByText("Last known results", { exact: true }),
  ).toBeVisible();
  await expect(queue.locator("td").nth(0)).toHaveText("—");
  await expect(analytics.getByText(/Current counts are unknown/)).toBeVisible();
  await expect(analytics.getByText(/Heatmap is frozen/)).toBeVisible();
  state.ready = false;
  await page.clock.runFor(4100);
  await expect(analytics.locator(".section-heading .tag")).toHaveText(
    "Unavailable",
  );
  await page.setViewportSize({ width: 760, height: 1000 });
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= window.innerWidth,
    ),
  ).toBe(true);
  expect(state.errors).toEqual([]);
});

test("changing between region and line drawings clears incompatible geometry and supports keyboard editing", async ({
  page,
}) => {
  const state = await mockPlatform(page);
  await page.goto("/");
  await page.getByRole("link", { name: "Rules", exact: true }).click();
  await page.getByRole("button", { name: "New rule", exact: true }).click();
  await page.getByText("Edit point coordinates", { exact: true }).click();
  await page
    .getByRole("button", { name: "Add point at centre", exact: true })
    .click();
  await expect(page.getByText("1 / 32 points", { exact: true })).toBeVisible();
  await page.getByRole("radio", { name: "Line crossing", exact: true }).check();
  await expect(page.getByText("0 / 2 points", { exact: true })).toBeVisible();
  await page
    .getByRole("button", { name: "Add point at centre", exact: true })
    .click();
  await page
    .getByRole("button", { name: "Add point at centre", exact: true })
    .click();
  await expect(
    page.getByRole("button", { name: "Add point at centre", exact: true }),
  ).toBeDisabled();
  await page.getByLabel("Rule name", { exact: true }).fill("Line");
  await page.getByRole("button", { name: "Save rule", exact: true }).click();
  await expect(
    page.getByRole("alert").filter({ hasText: "two distinct points" }),
  ).toBeVisible();
  expect(state.saved).toHaveLength(0);
  await page.getByLabel("Point 2 horizontal (%)").fill("80");
  await page.getByRole("button", { name: "Save rule", exact: true }).click();
  await expect(
    page.getByText('Rule "Line" created', { exact: true }),
  ).toBeVisible();
  await expect.poll(() => state.saved.length).toBe(1);
  expect(state.saved[0].polygon).toEqual([
    [0.5, 0.5],
    [0.8, 0.5],
  ]);
  expect(state.errors).toEqual([]);
});
