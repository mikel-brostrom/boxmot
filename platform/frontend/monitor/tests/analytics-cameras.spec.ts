import { openSession } from "./session";
import { expect, test, type Page } from "@playwright/test";
import type { IncidentZone } from "../src/incidents";

const image =
  "data:image/svg+xml," +
  encodeURIComponent(
    '<svg xmlns="http://www.w3.org/2000/svg" width="800" height="450"><rect width="800" height="450" fill="#23463e"/></svg>',
  );
const square: [number, number][] = [
  [0.1, 0.1],
  [0.8, 0.1],
  [0.8, 0.8],
  [0.1, 0.8],
];

async function mockCameras(page: Page) {
  const state = {
    zones: [] as IncidentZone[],
    saved: [] as IncidentZone[],
    ready: { north: true, south: false },
    images: { north: true, south: true },
    delayNorth: false,
    pendingNorth: false,
    releaseNorth: () => {},
    errors: [] as string[],
  };
  page.on("pageerror", (error) => state.errors.push(error.message));
  await page.route("**/api/**", async (route) => {
    const request = route.request(),
      url = new URL(request.url()),
      path = url.pathname;
    const respond = (json: unknown) => route.fulfill({ json });
    if (path === "/api/auth/session") return respond(openSession);
    if (path === "/api/camera-groups")
      return respond({
        groups: [
          {
            id: "north-only",
            name: "North group",
            camera_ids: ["north"],
            mode: "independent",
          },
        ],
      });
    if (path === "/api/registry/status" || path === "/api/calibration/status")
      return respond({ enabled: false });
    if (path === "/api/cameras") {
      const now = await page.evaluate(() => Date.now() / 1000);
      return respond({
        cameras: (["south", "north"] as const).map((id) => ({
          id,
          name: id === "north" ? "North entrance" : "South parking",
          status: state.ready[id] ? "live" : "offline",
          archive: null,
          health: {
            ready: state.ready[id],
            frames: 20,
            dropped_frames: 0,
            mean_frame_ms: 10,
            incidents: {
              analytics: {
                session_id: `session-${id}`,
                generation: 1,
                started_at_unix_s: now - 60,
                captured_at_unix_s: now,
                rules: state.zones
                  .filter((zone) => zone.camera_id === id && zone.enabled)
                  .map((zone) => ({
                    id: zone.id,
                    revision: zone.revision,
                    type: zone.type,
                    count:
                      zone.type === "line_crossing"
                        ? null
                        : id === "north"
                          ? 2
                          : 9,
                    peak_count: id === "north" ? 3 : 10,
                    entries: 4,
                    exits: 2,
                    crossings_a_to_b: id === "north" ? 1 : 7,
                    crossings_b_to_a: id === "north" ? 2 : 3,
                    max_dwell_seconds: 10,
                    mean_dwell_seconds: 5,
                    threshold_active: false,
                    condition_dwell_seconds: 0,
                  })),
                heatmap: {
                  width: 32,
                  height: 18,
                  window_seconds: 60,
                  bucket_seconds: 1,
                  values: Array(576).fill(0),
                },
              },
            },
          },
        })),
      });
    }
    if (path.endsWith("/frame")) {
      const id = path.split("/")[3] as "north" | "south";
      return respond({
        frame: state.images[id]
          ? {
              id: `frame-${id}`,
              camera_id: id,
              session_id: `session-${id}`,
              generation: 1,
              frame_index: 20,
              sample_id: `sample-${id}`,
              timestamp_s: 20,
              captured_at_unix_s: Date.now() / 1000,
              timestamp_source: "capture",
              width: 800,
              height: 450,
              image,
              tracks: [],
            }
          : null,
      });
    }
    if (path === "/api/incidents/status") return respond({ enabled: true });
    if (path === "/api/incidents/events") return respond({ events: [] });
    if (path === "/api/incidents/zones" && request.method() === "GET") {
      const id = url.searchParams.get("camera"),
        zones = structuredClone(
          state.zones.filter((zone) => zone.camera_id === id),
        );
      if (id === "north" && state.delayNorth) {
        state.pendingNorth = true;
        await new Promise<void>((resolve) => {
          state.releaseNorth = resolve;
        });
      }
      return respond({ zones });
    }
    if (path === "/api/incidents/zones" && request.method() === "POST") {
      const body = request.postDataJSON(),
        previous = state.zones.find((zone) => zone.id === body.id);
      if (previous) expect(previous.camera_id).toBe(body.camera_id);
      state.saved.push(body);
      const zone = {
        ...body,
        id: previous?.id || `${body.camera_id}-${state.saved.length}`,
        revision: (previous?.revision || 0) + 1,
      };
      state.zones = [
        ...state.zones.filter((item) => item.id !== zone.id),
        zone,
      ];
      return respond({ zone });
    }
    return respond({});
  });
  return state;
}

async function draw(page: Page, cameraId: string, points: number[][]) {
  const canvas = page.getByRole("img", {
    name: `Draw a zone on ${cameraId}`,
    exact: true,
  });
  await expect(canvas).toBeVisible();
  const bounds = (await canvas.boundingBox())!;
  for (const [x, y] of points)
    await canvas.click({
      position: { x: bounds.width * x, y: bounds.height * y },
    });
}

async function save(page: Page, name: string) {
  await page.getByLabel("Rule name", { exact: true }).fill(name);
  await page.getByRole("button", { name: "Save rule", exact: true }).click();
  await expect(
    page.getByRole("button", { name: `Edit ${name}`, exact: true }),
  ).toBeVisible();
}

test("different cameras retain independent counting and line rules, geometry, classes and live results", async ({
  page,
}) => {
  await page.clock.install();
  const state = await mockCameras(page);
  state.ready.south = true;
  await page.goto("/");
  await page
    .getByLabel("Camera group", { exact: true })
    .selectOption("group:north-only");
  await page.getByRole("button", { name: "Analytics", exact: true }).click();
  const camera = page.getByRole("combobox", {
    name: "Analytics camera",
    exact: true,
  });
  await expect(camera.locator("option")).toHaveCount(2);
  await camera.selectOption("north");
  await expect(
    page.getByRole("radio", { name: "Region counting", exact: true }),
  ).toBeChecked();
  await expect(page.getByRole("radio")).toHaveCount(6);
  await expect(
    page.getByText("Notifications: all cameras", { exact: true }),
  ).toBeVisible();
  await expect(page.getByLabel("Dwell time (seconds)")).toHaveCount(0);
  await expect(page.getByLabel("Play notification sound")).toHaveCount(0);
  await draw(page, "north", square);
  await save(page, "Entrance count");
  expect(state.saved[0]).toMatchObject({
    camera_id: "north",
    type: "region_count",
    class_ids: [0],
    dwell_seconds: 0,
    notification_sound: false,
  });
  const northGeometry = structuredClone(state.saved[0].polygon);
  await page.clock.runFor(4100);
  const analytics = page.getByRole("region", {
    name: "Camera analytics",
    exact: true,
  });
  await expect(
    analytics
      .getByRole("row", { name: /Entrance count/ })
      .locator("td")
      .first(),
  ).toHaveText("2");
  await camera.selectOption("south");
  await expect(
    page.getByRole("button", { name: "Edit Entrance count", exact: true }),
  ).toHaveCount(0);
  await expect(page.getByText("0 / 32 points", { exact: true })).toBeVisible();
  await page.getByRole("radio", { name: "Line crossing", exact: true }).check();
  await draw(page, "south", [
    [0.2, 0.5],
    [0.9, 0.5],
  ]);
  await page.getByLabel("Class IDs", { exact: true }).fill("2, 7");
  await page.getByLabel("Crossing direction").selectOption("b_to_a");
  await save(page, "Parking crossings");
  expect(state.saved[1]).toMatchObject({
    camera_id: "south",
    type: "line_crossing",
    direction: "b_to_a",
    class_ids: [2, 7],
  });
  const southGeometry = structuredClone(state.saved[1].polygon);
  await page.clock.runFor(4100);
  await expect(
    analytics.getByRole("row", { name: /Parking crossings/ }),
  ).toContainText("7 / 3");
  await expect(
    analytics.getByRole("row", { name: /Entrance count/ }),
  ).toHaveCount(0);
  await camera.selectOption("north");
  await page
    .getByRole("button", { name: "Edit Entrance count", exact: true })
    .click();
  await expect(
    page.getByRole("radio", { name: "Region counting", exact: true }),
  ).toBeChecked();
  await expect(page.getByLabel("Class IDs", { exact: true })).toHaveValue("0");
  await expect(page.getByText("4 / 32 points", { exact: true })).toBeVisible();
  await page.getByLabel("Rule name", { exact: true }).fill("North count");
  await page
    .getByRole("button", { name: "Save rule changes", exact: true })
    .click();
  await expect.poll(() => state.saved.length).toBe(3);
  expect(state.saved[2]).toMatchObject({
    camera_id: "north",
    revision: 1,
    polygon: northGeometry,
  });
  expect(
    state.zones.find((zone) => zone.camera_id === "south")?.polygon,
  ).toEqual(southGeometry);
  await camera.selectOption("south");
  await page
    .getByRole("button", { name: "Edit Parking crossings", exact: true })
    .click();
  await expect(page.getByLabel("Crossing direction")).toHaveValue("b_to_a");
  await expect(page.getByLabel("Class IDs", { exact: true })).toHaveValue(
    "2, 7",
  );
  await expect(page.getByText("2 / 2 points", { exact: true })).toBeVisible();
  expect(state.errors).toEqual([]);
});

test("initial live camera and Cameras shortcut remain explicit when another camera is disabled", async ({
  page,
}) => {
  const state = await mockCameras(page);
  await page.goto("/");
  await page.getByRole("button", { name: "Analytics", exact: true }).click();
  await expect(
    page.getByRole("combobox", { name: "Analytics camera", exact: true }),
  ).toHaveValue("north");
  await page.getByRole("button", { name: "Cameras", exact: true }).click();
  await page
    .getByRole("region", { name: "Registered cameras" })
    .getByRole("button", { name: /South parking/ })
    .click();
  await page
    .getByRole("button", { name: "Configure analytics", exact: true })
    .click();
  await expect(
    page.getByRole("combobox", { name: "Analytics camera", exact: true }),
  ).toHaveValue("south");
  await expect(page.getByText(/This camera is offline/)).toBeVisible();
  await expect(
    page.getByText(/Current occupancy is unknown, not zero/),
  ).toBeVisible();
  await draw(page, "south", square);
  await save(page, "Offline parking count");
  expect(state.saved[0].camera_id).toBe("south");
  expect(state.ready.south).toBe(false);
  expect(state.errors).toEqual([]);
});

test("switching cameras discards drafts and ignores a late previous-camera response", async ({
  page,
}) => {
  const state = await mockCameras(page);
  state.delayNorth = true;
  state.zones = [
    {
      id: "old-north",
      camera_id: "north",
      name: "North saved",
      type: "region_count",
      polygon: square,
      dwell_seconds: 0,
      class_ids: [0],
      enabled: true,
      notification_sound: false,
      revision: 1,
    },
  ];
  await page.goto("/");
  await page.getByRole("button", { name: "Analytics", exact: true }).click();
  await expect.poll(() => state.pendingNorth).toBe(true);
  await page
    .getByLabel("Rule name", { exact: true })
    .fill("Unsaved north draft");
  await draw(page, "north", square);
  await page
    .getByRole("combobox", { name: "Analytics camera", exact: true })
    .selectOption("south");
  await expect(page.getByLabel("Rule name", { exact: true })).toHaveValue("");
  await expect(page.getByText("0 / 32 points", { exact: true })).toBeVisible();
  state.delayNorth = false;
  state.releaseNorth();
  await expect(
    page.getByRole("button", { name: "Edit North saved", exact: true }),
  ).toHaveCount(0);
  await draw(page, "south", square);
  await save(page, "South only");
  expect(state.saved).toHaveLength(1);
  expect(state.saved[0]).toMatchObject({
    camera_id: "south",
    name: "South only",
  });
  await page
    .getByRole("combobox", { name: "Analytics camera", exact: true })
    .selectOption("north");
  await expect(
    page.getByRole("button", { name: "Edit North saved", exact: true }),
  ).toBeVisible();
  await expect(
    page.getByRole("button", { name: "Edit South only", exact: true }),
  ).toHaveCount(0);
  expect(state.errors).toEqual([]);
});

test("changing an alert draft to counting removes sound and duration, and no image blocks drawing", async ({
  page,
}) => {
  const state = await mockCameras(page);
  state.images.south = false;
  await page.goto("/");
  await page.getByRole("button", { name: "Analytics", exact: true }).click();
  await page.getByRole("radio", { name: "Dwell", exact: true }).check();
  await page
    .getByRole("checkbox", { name: "Play notification sound", exact: true })
    .check();
  await draw(page, "north", square);
  await page
    .getByRole("radio", { name: "Region counting", exact: true })
    .check();
  await expect(
    page.getByRole("checkbox", {
      name: "Play notification sound",
      exact: true,
    }),
  ).toHaveCount(0);
  await expect(page.getByLabel("Dwell time (seconds)")).toHaveCount(0);
  await save(page, "Count without alerts");
  expect(state.saved[0]).toMatchObject({
    type: "region_count",
    dwell_seconds: 0,
    notification_sound: false,
  });
  expect(state.saved[0].direction).toBeUndefined();
  expect(state.saved[0].count_threshold).toBeUndefined();
  await page
    .getByRole("combobox", { name: "Analytics camera", exact: true })
    .selectOption("south");
  await expect(
    page.getByText(/Enable tracking in Cameras, then refresh/),
  ).toBeVisible();
  await expect(
    page.getByRole("button", { name: "Save rule", exact: true }),
  ).toBeDisabled();
  await expect(
    page.getByRole("img", { name: "Draw a zone on north", exact: true }),
  ).toHaveCount(0);
  expect(state.errors).toEqual([]);
});
