import { openWorkspace } from "./navigation";
import { openSession } from "./session";
import { expect, test } from "@playwright/test";
import type { IncidentEvent, IncidentZone } from "../src/incidents";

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

test("draw a zone, inspect retained incident evidence, acknowledge and update the rule", async ({
  page,
}) => {
  const errors: string[] = [];
  page.on("pageerror", (error) => errors.push(error.message));
  let zones: IncidentZone[] = [];
  let incidents: IncidentEvent[] = [];
  await page.route("**/api/**", async (route) => {
    const request = route.request();
    const url = new URL(request.url());
    const path = url.pathname;
    const respond = (json: unknown, status = 200) =>
      route.fulfill({ json, status });
    if (path === "/api/auth/session") return respond(openSession);
    if (path === "/api/camera-groups")
      return respond({
        groups: [
          {
            id: "north-only",
            name: "North entrance",
            camera_ids: ["north-gate"],
            mode: "independent",
          },
        ],
      });
    if (path === "/api/cameras")
      return respond({
        cameras: ["north-gate", "south-gate"].map((id) => ({
          id,
          name:
            id === "north-gate"
              ? "North entrance camera"
              : "South entrance camera",
          status: "live",
          health: null,
          archive: null,
        })),
      });
    if (path.endsWith("/frame"))
      return respond({
        frame: {
          id: "frame-1",
          camera_id: path.split("/")[3],
          session_id: "session-1",
          generation: 1,
          frame_index: 42,
          sample_id: "sample-1",
          timestamp_s: 125,
          captured_at_unix_s: 1800000125,
          timestamp_source: "capture",
          width: 1920,
          height: 1080,
          image,
          tracks: [track],
        },
      });
    if (path === "/api/incidents/status") return respond({ enabled: true });
    if (path === "/api/incidents/summary") {
      const needsReview = incidents.filter((event) => !event.acknowledged_at);
      return respond({
        needs_review: needsReview.length,
        cameras: {
          "north-gate": needsReview.filter(
            (event) => event.camera_id === "north-gate",
          ).length,
          "south-gate": needsReview.filter(
            (event) => event.camera_id === "south-gate",
          ).length,
        },
      });
    }
    if (!path.startsWith("/api/incidents/")) return respond({});
    expect(request.headers().authorization).toBeUndefined();
    if (path === "/api/incidents/zones" && request.method() === "GET") {
      expect(url.searchParams.get("camera")).toBe("north-gate");
      return respond({ zones });
    }
    if (path === "/api/incidents/zones" && request.method() === "POST") {
      const body = request.postDataJSON();
      expect(body.camera_id).toBe("north-gate");
      if (body.id) expect(body.revision).toBe(zones[0].revision);
      const zone = {
        ...body,
        id: "zone-1",
        revision: (zones[0]?.revision || 0) + 1,
      };
      zones = [zone];
      if (!incidents.length)
        incidents = [
          {
            id: "event-1",
            camera_id: "north-gate",
            type: "dwell",
            zone_id: zone.id,
            zone_name: zone.name,
            zone_revision: zone.revision,
            zone: structuredClone(zone),
            session_id: "session-1",
            generation: 1,
            track_id: 42,
            class_id: 0,
            started_at_unix_s: 1800000000,
            captured_at_unix_s: 1800000125,
            dwell_seconds: 125,
            timestamp_s: 125,
            frame_index: 42,
            sample_id: "sample-1",
            width: 1920,
            height: 1080,
            encoded_width: 800,
            encoded_height: 450,
            track,
            acknowledged_at: null,
            created_at: "2027-01-15T08:02:05Z",
          },
        ];
      return respond({ zone });
    }
    if (path === "/api/incidents/events") {
      const camera = url.searchParams.get("camera");
      return respond({
        events: incidents.filter(
          (event) =>
            (!camera || event.camera_id === camera) &&
            (url.searchParams.get("state") === "all" || !event.acknowledged_at),
        ),
      });
    }
    if (path === "/api/incidents/events/event-1") {
      expect(url.searchParams.get("camera")).toBe("north-gate");
      return respond({ event: { ...incidents[0], image } });
    }
    if (path === "/api/incidents/events/event-1/ack") {
      expect(request.postDataJSON()).toEqual({ camera_id: "north-gate" });
      incidents[0] = {
        ...incidents[0],
        acknowledged_at: "2027-01-15T08:03:00Z",
      };
      return respond({ event: incidents[0] });
    }
    if (path === "/api/incidents/zones/zone-1/delete") {
      expect(request.postDataJSON()).toEqual({
        camera_id: "north-gate",
        revision: zones[0].revision,
      });
      zones = [];
      return respond({ deleted: true });
    }
    return respond({ error: "Unexpected test endpoint" }, 404);
  });
  await page.goto("/");
  await page
    .getByLabel("Camera group", { exact: true })
    .selectOption("group:north-only");
  await page.getByRole("link", { name: "Rules", exact: true }).click();
  await expect(
    page
      .getByRole("combobox", { name: "Camera", exact: true })
      .locator("option"),
  ).toHaveCount(2);
  await page.getByRole("button", { name: "New rule", exact: true }).click();
  await page.getByRole("radio", { name: "Dwell", exact: true }).check();
  await expect(page.locator(".inspector")).toHaveCount(0);
  await expect(
    page.getByLabel("Incident operator token", { exact: true }),
  ).toHaveCount(0);
  const canvas = page.getByRole("img", { name: "Draw a zone on north-gate" });
  await expect(canvas).toBeVisible();
  const bounds = (await canvas.boundingBox())!;
  for (const [x, y] of [
    [0.1, 0.1],
    [0.9, 0.1],
    [0.9, 0.9],
    [0.1, 0.9],
  ])
    await canvas.click({
      position: { x: bounds.width * x, y: bounds.height * y },
    });
  await page.getByRole("button", { name: "Undo point" }).click();
  await expect(page.getByText("3 / 32 points")).toBeVisible();
  await page.getByText("Edit point coordinates", { exact: true }).click();
  await page.getByRole("button", { name: "Add point at centre" }).click();
  await page.getByLabel("Point 4 horizontal (%)").fill("10");
  await page.getByLabel("Point 4 vertical (%)").fill("90");
  await page.getByLabel("Rule name", { exact: true }).fill("Loading area");
  await page.getByLabel("Dwell time (seconds)").fill("120");
  const sound = page.getByRole("checkbox", { name: "Play notification sound" });
  await expect(sound).not.toBeChecked();
  await sound.check();
  await expect(
    page.getByRole("button", { name: "Test sound", exact: true }),
  ).toBeVisible();
  await page.getByRole("button", { name: "Save rule", exact: true }).click();
  await expect(
    page.getByText('Rule "Loading area" created', { exact: true }),
  ).toBeVisible();
  await expect(
    page.getByText(
      "North entrance camera (north-gate) · Notify when a person stays for at least 2 minutes.",
      { exact: true },
    ),
  ).toBeVisible();
  expect(zones[0].notification_sound).toBe(true);
  expect(zones[0].polygon).toHaveLength(4);
  for (let index = 0; index < 4; index++) {
    expect(zones[0].polygon[index][0]).toBeCloseTo(
      [0.1, 0.9, 0.9, 0.1][index],
      2,
    );
    expect(zones[0].polygon[index][1]).toBeCloseTo(
      [0.1, 0.1, 0.9, 0.9][index],
      2,
    );
  }
  expect(zones[0].class_ids).toEqual([0]);
  await page.getByRole("link", { name: "Alerts", exact: true }).click();
  await expect(
    page
      .getByRole("combobox", { name: "Camera", exact: true })
      .locator("option"),
  ).toHaveCount(2);
  await expect(page.getByRole("radio")).toHaveCount(0);
  await page.locator(".incident-list button").click();
  const evidence = page.getByRole("img", {
    name: "Alert evidence for Loading area, track 42",
  });
  await expect(evidence).toBeVisible();
  await expect(
    page.getByRole("heading", { name: "Dwell alert — Loading area" }),
  ).toBeVisible();
  await expect(
    page.locator(".incident-detail").getByText("2m 05s", { exact: true }),
  ).toHaveCount(1);
  await expect(page.locator(".incident-summary")).toHaveText(
    "Person #42 · 2m 05s at alert.",
  );
  await expect(
    page.getByText("Time in region at alert", { exact: true }),
  ).toBeVisible();
  await expect(evidence.locator(".incident-track-overlay")).toHaveAttribute(
    "points",
    "200,80 320,80 320,300 200,300",
  );
  const originalRegion = await evidence
    .locator(".incident-zone-overlay")
    .getAttribute("points");
  await page
    .getByRole("button", { name: "Mark as reviewed", exact: true })
    .click();
  await expect(
    page.getByRole("button", { name: "Reviewed", exact: true }),
  ).toBeDisabled();
  await expect(evidence).toBeVisible();
  await expect(
    page.getByText("No alerts need review.", { exact: true }),
  ).toBeVisible();
  await page.getByLabel("Review status").selectOption("all");
  await expect(page.locator(".incident-list button")).toHaveCount(1);
  await page.getByRole("link", { name: "Rules", exact: true }).click();
  await page
    .getByRole("button", { name: "Edit Loading area", exact: true })
    .click();
  await expect(sound).toBeChecked();
  await sound.uncheck();
  await page.getByLabel("Dwell time (seconds)").fill("60");
  await page.getByText("Edit point coordinates", { exact: true }).click();
  await page.getByLabel("Point 1 horizontal (%)").fill("20");
  await page
    .getByRole("button", { name: "Save rule changes", exact: true })
    .click();
  await expect(
    page.getByText('Rule "Loading area" updated', { exact: true }),
  ).toBeVisible();
  expect(zones[0].notification_sound).toBe(false);
  expect(zones[0].dwell_seconds).toBe(60);
  expect(zones[0].polygon[0][0]).toBe(0.2);
  await page
    .getByRole("button", { name: "Disable Loading area", exact: true })
    .click();
  await expect(
    page.getByRole("button", { name: "Enable Loading area", exact: true }),
  ).toBeVisible();
  expect(zones[0].revision).toBe(3);
  expect(zones[0].notification_sound).toBe(false);
  await page
    .getByRole("button", { name: "Delete Loading area", exact: true })
    .click();
  await expect(
    page.getByText(
      "No rules yet. Create a rule or reuse settings from another camera.",
    ),
  ).toBeVisible();
  await page.getByRole("link", { name: "Alerts", exact: true }).click();
  await page.getByLabel("Review status").selectOption("all");
  await page.locator(".incident-list button").click();
  await expect(
    page.locator(".incident-detail").getByText("120 seconds", { exact: true }),
  ).toBeVisible();
  await expect(evidence).toBeVisible();
  await expect(evidence.locator(".incident-zone-overlay")).toHaveAttribute(
    "points",
    originalRegion!,
  );
  await page.setViewportSize({ width: 760, height: 1000 });
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= window.innerWidth,
    ),
  ).toBe(true);
  await openWorkspace(page, "Live view");
  await openWorkspace(page, "Rules");
  await expect(
    page.getByLabel("Incident operator token", { exact: true }),
  ).toHaveCount(0);
  await expect(canvas).toHaveCount(0);
  await expect(
    page.getByRole("button", { name: "New rule", exact: true }),
  ).toBeVisible();
  await expect(
    page.getByText(
      "No rules yet. Create a rule or reuse settings from another camera.",
    ),
  ).toBeVisible();
  expect(errors).toEqual([]);
});

test("an unavailable incident feature shows its deployment state without token prompts", async ({
  page,
}) => {
  await page.route("**/api/**", (route) =>
    route.fulfill({
      json: route.request().url().endsWith("/auth/session")
        ? openSession
        : route.request().url().endsWith("/incidents/status")
          ? { enabled: false }
          : { cameras: [], groups: [] },
    }),
  );
  await page.goto("/");
  await page.getByRole("link", { name: "Alerts", exact: true }).click();
  await expect(
    page.getByRole("heading", { name: "Counting and alerts are not enabled" }),
  ).toBeVisible();
  await expect(
    page.getByLabel("Incident operator token", { exact: true }),
  ).toHaveCount(0);
});
