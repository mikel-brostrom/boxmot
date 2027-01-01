import { openConnectionSettings, openWorkspace } from "./navigation";
import { openSession } from "./session";
import { expect, test } from "@playwright/test";
import type { Page } from "@playwright/test";
import type { CameraGroup } from "../src/groups";

type RecordCamera = {
  id: string;
  name: string;
  location: string;
  source_type?: "network" | "recording";
  recording_id?: string | null;
  source_secret: { name: string; key: string } | null;
  capture_backend: "ffmpeg" | "gstreamer";
  enabled: boolean;
  revision: number;
  status: { phase: string; message: string; observed_revision: number };
};
const north = {
  id: "north-gate",
  name: "North entrance",
  location: "Ground floor",
  source_secret: { name: "camera-streams", key: "NORTH_GATE_URL" },
  capture_backend: "ffmpeg",
  enabled: false,
  revision: 1,
  status: {
    phase: "disabled",
    message: "Tracking is disabled.",
    observed_revision: 1,
  },
} satisfies RecordCamera;

async function fixture(page: Page, enabled = true, calibration = false) {
  const state = {
    cameras: [] as RecordCamera[],
    groups: [] as CameraGroup[],
    writes: [] as { path: string; body: Record<string, unknown> }[],
    frames: 0,
  };
  await page.route("**/api/**", async (route) => {
    const request = route.request();
    const path = new URL(request.url()).pathname;
    const post = request.method() === "POST";
    const body = post ? request.postDataJSON() : undefined;
    const respond = (json: unknown, status = 200) =>
      route.fulfill({ json, status });
    if (path === "/api/auth/session") return respond(openSession);
    if (path === "/api/registry/status") return respond({ enabled });
    if (path === "/api/calibration/status")
      return respond({ enabled: calibration });
    if (path === "/api/incidents/status") return respond({ enabled: false });
    if (path.startsWith("/api/registry/")) {
      expect(request.headers().authorization).toBeUndefined();
      if (post) state.writes.push({ path, body });
      if (
        post &&
        path.startsWith("/api/registry/cameras") &&
        Object.keys(body).some(
          (key) =>
            ![
              "id",
              "name",
              "location",
              "source_secret",
              "capture_backend",
              "enabled",
              "revision",
              "source_type",
              "recording_id",
            ].includes(key),
        )
      )
        return respond(
          { error: "Camera updates accept editable fields only." },
          400,
        );
      if (path === "/api/registry/cameras" && !post)
        return respond({ cameras: state.cameras });
      if (path === "/api/registry/cameras" && post) {
        const camera: RecordCamera = {
          ...body,
          revision: 1,
          status: {
            phase: "disabled",
            message: "Tracking is disabled.",
            observed_revision: 1,
          },
        };
        state.cameras.push(camera);
        return respond({ camera });
      }
      if (path.startsWith("/api/registry/cameras/") && post) {
        const camera = state.cameras.find(
          (item) => item.id === path.split("/").at(-1),
        )!;
        if (body.revision !== camera.revision)
          return respond(
            { error: "Camera configuration changed; reload before saving." },
            409,
          );
        Object.assign(camera, body, { revision: camera.revision + 1 });
        camera.status = {
          phase: camera.enabled ? "ready" : "disabled",
          message: camera.enabled
            ? "Camera workload is ready."
            : "Tracking is disabled.",
          observed_revision: camera.revision,
        };
        return respond({ camera });
      }
      if (path === "/api/registry/groups" && !post)
        return respond({ groups: state.groups });
      if (path === "/api/registry/groups" && post) {
        const group: CameraGroup = {
          ...body,
          active_version: null,
          invalidated_reason: null,
          status: "uncalibrated",
        };
        state.groups.push(group);
        return respond({ group });
      }
      if (path.endsWith("/mode") && post) {
        const group = state.groups.find(
          (item) => item.id === path.split("/").at(-2),
        )!;
        if (body.expected_active_version !== group.active_version)
          return respond(
            {
              error:
                "The active calibration changed; refresh before applying this action.",
            },
            409,
          );
        if (group.active_version && body.mode !== group.mode)
          return respond(
            {
              error:
                "Invalidate the active calibration before changing this group's mode.",
            },
            409,
          );
        group.mode = body.mode;
        group.active_version = null;
        group.status = "uncalibrated";
        return respond({ group });
      }
    }
    if (path === "/api/cameras") {
      state.frames += 10;
      return respond({
        cameras: state.cameras.map(
          ({ source_secret: _, status: provisioning, ...camera }) => ({
            ...camera,
            provisioning,
            status: camera.enabled ? "live" : "offline",
            health: camera.enabled
              ? {
                  ready: true,
                  frames: state.frames,
                  dropped_frames: 0,
                  mean_frame_ms: 20,
                  frame_age_s: 0.1,
                }
              : null,
            archive: null,
          }),
        ),
      });
    }
    if (path === "/api/camera-groups") return respond({ groups: state.groups });
    if (path === "/api/association/status")
      return respond({ available: false, status: "disabled", groups: [] });
    if (path.endsWith("/recording-runs")) return respond({ runs: [] });
    if (path.endsWith("/frame")) {
      const camera = state.cameras.find(
        (item) => item.id === path.split("/").at(-2),
      );
      return respond({
        frame: camera?.enabled
          ? {
              id: "fixture-frame",
              camera_id: camera.id,
              session_id: "fixture",
              generation: 1,
              frame_index: 1,
              sample_id: "fixture",
              timestamp_s: 1,
              timestamp_source: "fixture",
              captured_at_unix_s: Date.now() / 1000,
              width: 1280,
              height: 720,
              tracks: [],
              image:
                "data:image/svg+xml," +
                encodeURIComponent(
                  '<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="720"><rect width="1280" height="720" fill="#d2eddf"/><text x="80" y="100" font-size="40">Synthetic camera preview</text></svg>',
                ),
            }
          : null,
      });
    }
    return respond({ error: "Unexpected fixture request" }, 404);
  });
  return state;
}

async function expectOpenCameraManagement(page: Page) {
  await expect(
    page.getByRole("button", { name: "Register camera", exact: true }),
  ).toBeVisible();
  await expect(page.getByLabel("Registry operator token")).toHaveCount(0);
  await expect(
    page.getByRole("button", { name: /Unlock|Lock camera management/ }),
  ).toHaveCount(0);
}

test("register, verify and group a camera without calibration", async ({
  page,
}) => {
  const errors: string[] = [];
  page.on("pageerror", (error) => errors.push(error.message));
  const state = await fixture(page);
  let finishInitialLoad: () => void = () => {};
  const initialLoad = new Promise<void>((resolve) => {
    finishInitialLoad = resolve;
  });
  await page.route("**/api/registry/cameras", async (route) => {
    if (route.request().method() === "GET") await initialLoad;
    await route.fallback();
  });
  await page.goto("/");
  await openWorkspace(page, "Cameras");
  await expect(
    page.getByText("Checking camera management…", { exact: true }),
  ).toBeVisible();
  await expect(page.getByRole("form", { name: "Camera settings" })).toHaveCount(
    0,
  );
  finishInitialLoad();
  await expectOpenCameraManagement(page);
  await page
    .getByRole("button", { name: "Register camera", exact: true })
    .click();
  await page.getByLabel("Camera ID", { exact: true }).fill(north.id);
  await page.getByLabel("Display name").fill(north.name);
  await page.getByLabel("Location", { exact: true }).fill(north.location);
  await page.getByLabel("Stream Secret name").fill(north.source_secret.name);
  await page.getByLabel("Stream Secret key").fill(north.source_secret.key);
  await page.getByText("Advanced capture settings", { exact: true }).click();
  await expect(page.getByLabel("Capture backend", { exact: true })).toHaveValue(
    "ffmpeg",
  );
  await page.getByRole("button", { name: "Save camera", exact: true }).click();
  await expect(page.getByRole("status")).toContainText("tracking disabled");
  expect(state.writes[0].body).toEqual({
    id: north.id,
    name: north.name,
    location: north.location,
    source_secret: north.source_secret,
    capture_backend: "ffmpeg",
    enabled: false,
  });
  await page
    .getByRole("button", { name: "Enable tracking", exact: true })
    .click();
  await expect(
    page.getByRole("button", { name: "Disable tracking", exact: true }),
  ).toBeVisible();
  expect(state.writes[1].body.revision).toBe(1);
  const check = page.getByRole("region", { name: `Feed check ${north.id}` });
  await expect(
    check.getByRole("img", { name: `Latest retained frame from ${north.id}` }),
  ).toBeVisible({ timeout: 10000 });
  await expect(check).toContainText("1280 × 720");
  await expect(check.locator("dd").nth(2)).toHaveText(/\d+\.\d/, {
    timeout: 10000,
  });
  await page.getByText("Create camera group", { exact: true }).click();
  await page.getByLabel("Group ID", { exact: true }).fill("ground-floor");
  await page.getByLabel("Group name", { exact: true }).fill("Ground floor");
  await page
    .getByRole("checkbox", { name: "North entrance (north-gate)" })
    .check();
  await page.getByRole("button", { name: "Create group", exact: true }).click();
  const group = page.getByRole("article", { name: "Group Ground floor" });
  await expect(group).toContainText("Calibration not required");
  expect(state.groups[0].mode).toBe("independent");
  await page
    .getByLabel("Tracking mode for Ground floor")
    .selectOption("overlapping");
  await expect(group).toContainText("Needs calibration");
  await expect(
    group.getByRole("button", { name: "Calibrate Ground floor" }),
  ).toBeDisabled();
  await page
    .getByLabel("Tracking mode for Ground floor")
    .selectOption("independent");
  await page.evaluate(() => window.scrollTo(0, 0));
  await page.screenshot({
    path: "/tmp/boxmot-camera-registry-desktop.png",
    fullPage: true,
  });
  await page.setViewportSize({ width: 390, height: 844 });
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= innerWidth,
    ),
  ).toBe(true);
  await page.evaluate(() => window.scrollTo(0, 0));
  await page.screenshot({
    path: "/tmp/boxmot-camera-registry-mobile.png",
    fullPage: true,
  });
  await page
    .getByRole("button", { name: "Disable tracking", exact: true })
    .click();
  await expect(page.getByRole("status")).toContainText(
    "Retained history remains available",
  );
  await openWorkspace(page, "Live view");
  await page
    .getByRole("combobox", { name: "Camera group", exact: true })
    .selectOption("group:ground-floor");
  await expect(
    page.getByLabel("Cross-camera association status"),
  ).toContainText("Independent tracking");
  await page
    .getByRole("button", { name: "Manage groups", exact: true })
    .click();
  await expectOpenCameraManagement(page);
  // Only display preferences may persist; camera settings and credentials must not.
  expect(
    await page.evaluate(() => ({
      local: Object.keys(localStorage),
      session: Object.keys(sessionStorage),
    })),
  ).toEqual({ local: ["boxmot.live-layout"], session: [] });
  expect(
    await page.evaluate(() =>
      JSON.parse(localStorage.getItem("boxmot.live-layout")!),
    ),
  ).toEqual({ showMap: false, camerasPerRow: "auto" });
  expect(errors).toEqual([]);
});

test("capture backend is saved per camera and changes require stopped tracking", async ({
  page,
}) => {
  const state = await fixture(page);
  state.cameras.push(structuredClone(north));
  await page.goto("/");
  await openWorkspace(page, "Cameras");
  await expectOpenCameraManagement(page);
  await page
    .getByRole("button", { name: "Register camera", exact: true })
    .click();
  await page.getByLabel("Camera ID", { exact: true }).fill("south-gate");
  await page.getByLabel("Display name").fill("South entrance");
  await page.getByLabel("Stream Secret name").fill("camera-streams");
  await page.getByLabel("Stream Secret key").fill("SOUTH_GATE_URL");
  await page.getByText("Advanced capture settings", { exact: true }).click();
  const selector = page.getByLabel("Capture backend", { exact: true });
  await selector.selectOption("gstreamer");
  await page.getByRole("button", { name: "Save camera", exact: true }).click();
  await expect(page.getByRole("status")).toContainText("tracking disabled");
  expect(state.writes.at(-1)?.body.capture_backend).toBe("gstreamer");
  const connection = page.getByRole("region", { name: "Camera details" });
  await expect(connection).toContainText("GStreamer");

  await page.reload();
  await openWorkspace(page, "Cameras");
  await expectOpenCameraManagement(page);
  const cameras = page.getByRole("region", { name: "Registered cameras" });
  await cameras.getByRole("button", { name: /North entrance/ }).click();
  await openConnectionSettings(page);
  await expect(selector).toHaveValue("ffmpeg");
  await cameras.getByRole("button", { name: /South entrance/ }).click();
  await expect(
    page.getByRole("heading", { name: "Connection", exact: true }),
  ).toHaveCount(1);
  await openConnectionSettings(page);
  await expect(selector).toHaveValue("gstreamer");
  await page.getByRole("button", { name: "Cancel", exact: true }).click();
  await page
    .getByRole("button", { name: "Enable tracking", exact: true })
    .click();
  await openConnectionSettings(page);
  await expect(selector).toBeDisabled();
  await expect(
    page.getByText("Stop tracking to change the capture backend.", {
      exact: true,
    }),
  ).toBeVisible();
  expect(state.writes.at(-1)?.body.capture_backend).toBe("gstreamer");
  await page.getByRole("button", { name: "Cancel", exact: true }).click();
  await page
    .getByRole("button", { name: "Disable tracking", exact: true })
    .click();
  await openConnectionSettings(page);
  await expect(selector).toBeEnabled();
  expect(state.writes.at(-1)?.body.capture_backend).toBe("gstreamer");
  await selector.selectOption("ffmpeg");
  await page
    .getByRole("button", { name: "Save camera settings", exact: true })
    .click();
  await expect(page.getByRole("status")).toContainText("Camera settings saved");
  expect(state.writes.at(-1)?.body.capture_backend).toBe("ffmpeg");
  await expect(connection).toContainText("FFmpeg");
  await openConnectionSettings(page);
  await page
    .getByRole("button", { name: "Reload camera settings", exact: true })
    .click();
  await expect(selector).toHaveValue("ffmpeg");
});

test("stale camera edits require reload and management stays open after navigation", async ({
  page,
}) => {
  const state = await fixture(page);
  state.cameras.push(structuredClone(north));
  state.groups.push({
    id: "active-group",
    name: "Active floor",
    camera_ids: [north.id],
    mode: "overlapping",
    active_version: "version-1",
    invalidated_reason: null,
    status: "calibrated",
  });
  await page.goto("/");
  await openWorkspace(page, "Cameras");
  await expectOpenCameraManagement(page);
  await page
    .getByRole("region", { name: "Registered cameras" })
    .getByRole("button", { name: /North entrance/ })
    .click();
  await openConnectionSettings(page);
  await page.getByLabel("Display name").fill("Edited entrance");
  state.cameras[0].revision = 2;
  state.cameras[0].location = "Updated by another user";
  await page
    .getByRole("button", { name: "Save camera settings", exact: true })
    .click();
  await expect(page.getByRole("alert")).toContainText(
    "Camera configuration changed; reload before saving.",
  );
  await page
    .getByRole("button", { name: "Reload camera settings", exact: true })
    .click();
  await expect(page.getByLabel("Location", { exact: true })).toHaveValue(
    "Updated by another user",
  );
  await page.getByLabel("Display name").fill("Edited entrance");
  await page
    .getByRole("button", { name: "Save camera settings", exact: true })
    .click();
  await expect(page.getByRole("status")).toContainText("Camera settings saved");
  expect(state.writes.at(-1)?.body.revision).toBe(2);
  await page
    .getByLabel("Tracking mode for Active floor")
    .selectOption("independent");
  await expect(page.getByRole("alert")).toContainText(
    "Invalidate the active calibration",
  );
  expect(state.writes.at(-1)?.body.expected_active_version).toBe("version-1");
  expect(state.groups[0].mode).toBe("overlapping");
  await openWorkspace(page, "Live view");
  await openWorkspace(page, "Cameras");
  await expectOpenCameraManagement(page);
  await page
    .getByRole("region", { name: "Registered cameras" })
    .getByRole("button", { name: /Edited entrance/ })
    .click();
  await openConnectionSettings(page);
  await expect(page.getByLabel("Stream Secret name")).toHaveValue(
    north.source_secret.name,
  );
});

test("connection details belong to the selected camera and cancelled edits do not persist", async ({
  page,
}) => {
  const state = await fixture(page);
  state.cameras.push(structuredClone(north), {
    ...structuredClone(north),
    id: "south-gate",
    name: "South entrance",
    source_secret: { name: "other-streams", key: "SOUTH_URL" },
    capture_backend: "gstreamer",
  });
  await page.goto("/");
  await openWorkspace(page, "Cameras");
  await expectOpenCameraManagement(page);
  await expect(page.getByRole("form", { name: "Camera settings" })).toHaveCount(
    0,
  );
  const cameras = page.getByRole("region", { name: "Registered cameras" });
  await cameras.getByRole("button", { name: /North entrance/ }).click();
  const details = page.getByRole("region", { name: "Camera details" });
  await expect(
    details.getByRole("heading", { name: "North entrance", exact: true }),
  ).toBeVisible();
  await expect(
    details.getByRole("heading", { name: "Connection", exact: true }),
  ).toBeVisible();
  await expect(details).toContainText("NORTH_GATE_URL");
  await expect(page.getByLabel("Stream Secret name")).toHaveCount(0);
  await openConnectionSettings(page);
  await page.getByLabel("Display name").fill("Discard this name");
  await page.getByLabel("Stream Secret key").fill("DISCARD_URL");
  await page
    .getByLabel("Capture backend", { exact: true })
    .selectOption("gstreamer");
  await expect(
    page.getByRole("button", { name: "Enable tracking", exact: true }),
  ).toBeDisabled();
  await page.getByRole("button", { name: "Cancel", exact: true }).click();
  await expect(details).toContainText("NORTH_GATE_URL");
  await expect(details).not.toContainText("Discard this name");
  expect(state.writes).toEqual([]);
  await openConnectionSettings(page);
  await expect(page.getByLabel("Display name")).toHaveValue(north.name);
  await expect(page.getByLabel("Capture backend", { exact: true })).toHaveValue(
    "ffmpeg",
  );
  await cameras.getByRole("button", { name: /South entrance/ }).click();
  await expect(page.getByRole("form", { name: "Camera settings" })).toHaveCount(
    0,
  );
  await expect(details).toContainText("other-streams");
  await expect(details).not.toContainText("NORTH_GATE_URL");
  await openConnectionSettings(page);
  await page.getByLabel("Stream Secret key").fill("SOUTH_UPDATED_URL");
  await page
    .getByRole("button", { name: "Save camera settings", exact: true })
    .click();
  await expect(details).toContainText("SOUTH_UPDATED_URL");
  await expect(page.getByRole("form", { name: "Camera settings" })).toHaveCount(
    0,
  );
  expect(state.writes).toHaveLength(1);
  expect(state.writes[0].path).toBe("/api/registry/cameras/south-gate");
  expect(state.writes[0].body).toMatchObject({
    revision: 1,
    capture_backend: "gstreamer",
  });

  await page
    .getByRole("button", { name: "Register camera", exact: true })
    .click();
  await page.getByLabel("Camera ID", { exact: true }).fill("unused-camera");
  await page.getByRole("button", { name: "Cancel", exact: true }).click();
  await expect(page.getByRole("form", { name: "Camera settings" })).toHaveCount(
    0,
  );
  expect(state.writes).toHaveLength(1);
});

test("recording details omit network connection fields and preserve the saved source", async ({
  page,
}) => {
  const state = await fixture(page);
  state.cameras.push({
    ...structuredClone(north),
    id: "mot17-02",
    name: "MOT17-02",
    source_type: "recording",
    recording_id: "saved-sequence-id",
    source_secret: null,
  });
  await page.goto("/");
  await openWorkspace(page, "Cameras");
  await page
    .getByRole("region", { name: "Registered cameras" })
    .getByRole("button", { name: /MOT17-02/ })
    .click();
  const details = page.getByRole("region", { name: "Camera details" });
  await expect(details).toContainText("Image sequence");
  await expect(
    details.getByRole("heading", { name: "Connection", exact: true }),
  ).toHaveCount(0);
  await details
    .getByRole("button", { name: "Edit details", exact: true })
    .click();
  await expect(page.getByLabel("Stream Secret name")).toHaveCount(0);
  await expect(page.getByLabel("Capture backend", { exact: true })).toHaveCount(
    0,
  );
  await page.getByLabel("Display name").fill("Station sequence");
  await page
    .getByRole("button", { name: "Save camera settings", exact: true })
    .click();
  await expect(
    details.getByRole("heading", { name: "Station sequence", exact: true }),
  ).toBeVisible();
  expect(state.writes.at(-1)?.body).toMatchObject({
    source_type: "recording",
    recording_id: "saved-sequence-id",
    source_secret: null,
    capture_backend: "ffmpeg",
    enabled: false,
    revision: 1,
  });
});

test("Helm cameras remain inspectable without registry provisioning", async ({
  page,
}) => {
  const state = await fixture(page, false);
  state.cameras.push(structuredClone(north));
  state.groups.push({
    id: "independent",
    name: "Independent views",
    camera_ids: [north.id],
    mode: "independent",
    active_version: null,
    invalidated_reason: null,
    status: "uncalibrated",
  });
  await page.goto("/");
  await openWorkspace(page, "Cameras");
  await expect(
    page.getByRole("heading", { name: "Cameras managed by your deployment" }),
  ).toBeVisible();
  await expect(page.getByLabel("Registry operator token")).toHaveCount(0);
  await page
    .getByRole("region", { name: "Registered cameras" })
    .getByRole("button", { name: /North entrance/ })
    .click();
  await expect(
    page.getByRole("region", { name: `Feed check ${north.id}` }),
  ).toBeVisible();
  await expect(
    page.getByRole("article", { name: "Group Independent views" }),
  ).toContainText("Calibration not required");
  expect(state.writes).toEqual([]);
});
