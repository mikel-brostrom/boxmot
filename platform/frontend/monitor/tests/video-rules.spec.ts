import { expect, test, type Page } from "@playwright/test";
import type { Frame, Track } from "../src/domain";
import type { IncidentZone } from "../src/incidents";
import type { RecordingRun } from "../src/recordingPlayback";
import { openWorkspace } from "./navigation";
import { openSession } from "./session";

const png = Buffer.from(
  "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=",
  "base64",
);
const image = `data:image/png;base64,${png.toString("base64")}`;
const region: IncidentZone["polygon"] = [
  [0.05, 0.05],
  [0.4, 0.05],
  [0.4, 0.6],
  [0.05, 0.6],
];

function zone(
  camera: string,
  name: string,
  overrides: Partial<IncidentZone> = {},
): IncidentZone {
  return {
    id: `${camera}-${name}`,
    camera_id: camera,
    name,
    type: "region_count",
    polygon: region,
    dwell_seconds: 3,
    class_ids: [0],
    enabled: true,
    notification_sound: false,
    revision: 1,
    ...overrides,
  };
}

function track(id: number, overrides: Partial<Track> = {}): Track {
  return {
    track_id: id,
    class_id: 0,
    class_name: "Person",
    geometry_mode: "aabb",
    // Its centroid is inside although its left edge is outside the region.
    geometry: [0, 20, 100, 100],
    detection_index: id,
    score: 0.9,
    attributes: null,
    ...overrides,
  };
}

const run: RecordingRun = {
  id: "saved-run",
  camera_id: "archive",
  recording_id: "uploaded-sequence",
  state: "completed",
  created_at: "2026-12-12T12:00:00Z",
  finished_at: "2026-12-12T12:00:01Z",
  frame_count: 3,
  processed_frames: 3,
  fps: 4,
  width: 640,
  height: 480,
  duration_s: 0.75,
  settings: {},
};

function frame(camera: string, index = 0): Frame {
  const saved = camera === "archive";
  const tracks = [
    track(1, index === 1 ? { geometry: [400, 300, 500, 400] } : {}),
    track(3, { class_id: 2, class_name: "Car" }),
    track(4, { detection_index: -1 }),
    track(5, { detection_index: undefined }),
  ];
  if (camera === "south" || index === 2)
    tracks.push(
      track(2, { geometry_mode: "obb", geometry: [200, 150, 30, 50, 0.4] }),
    );
  return {
    id: `${camera}-${index}`,
    camera_id: camera,
    session_id: saved ? run.id : "live-session",
    generation: 1,
    frame_index: index,
    sample_id: String(index),
    timestamp_s: index / run.fps,
    captured_at_unix_s: saved
      ? 1700000000 + index / run.fps
      : Date.now() / 1000,
    timestamp_source: saved ? "recording_media" : "capture",
    width: 640,
    height: 480,
    retained: false,
    image: saved
      ? `/api/recordings/${run.recording_id}/frames/${index}`
      : image,
    tracks,
  };
}

async function fixture(page: Page, workspace = "live", enabled = true) {
  const state = {
    zones: [
      zone("north", "North room"),
      zone("south", "South room"),
      zone("archive", "Archive room"),
      zone("archive", "Vehicles", { class_ids: [2] }),
      zone("archive", "Disabled region", { enabled: false }),
      zone("unrelated", "Foreign region"),
      ...["north", "archive"].map((camera) =>
        zone(camera, "Gate", {
          type: "line_crossing",
          polygon: [
            [0.5, 0.1],
            [0.5, 0.9],
          ],
          direction: "both",
        }),
      ),
    ],
    failedCameras: new Set<string>(),
    ruleRequests: [] as string[],
    writes: [] as string[],
    errors: [] as string[],
  };
  page.on("pageerror", (error) => state.errors.push(error.message));
  await page.addInitScript(() => {
    window.RTCPeerConnection = class extends EventTarget {
      iceGatheringState = "complete";
      connectionState = "new";
      localDescription?: RTCSessionDescriptionInit;
      onconnectionstatechange?: () => void;
      addTransceiver() {}
      async createOffer() {
        return { type: "offer", sdp: "fixture-offer" };
      }
      async setLocalDescription(description: RTCSessionDescriptionInit) {
        this.localDescription = description;
      }
      async setRemoteDescription() {
        this.connectionState = "connected";
        this.onconnectionstatechange?.();
      }
      close() {
        this.connectionState = "closed";
      }
    } as unknown as typeof RTCPeerConnection;
  });
  await page.route("**/media/**", (route) =>
    route.request().method() === "DELETE"
      ? route.fulfill({ status: 204 })
      : route.fulfill({
          status: 201,
          contentType: "application/sdp",
          headers: { Location: "/media/north/session/fixture" },
          body: "fixture-answer",
        }),
  );
  await page.route("**/api/**", async (route) => {
    const request = route.request();
    const url = new URL(request.url());
    const path = url.pathname;
    const respond = (json: unknown, status = 200) =>
      route.fulfill({ json, status });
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
            live: {
              enabled: false,
              fps: 1,
              width: 640,
              max_age_s: 5,
              ...(id === "north" ? { whep_url: "/media/north/whep" } : {}),
            },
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
    if (path === "/api/incidents/status") return respond({ enabled });
    if (path === "/api/incidents/summary")
      return respond({ needs_review: 0, cameras: {} });
    if (path === "/api/incidents/events") return respond({ events: [] });
    if (path === "/api/incidents/zones") {
      const camera = url.searchParams.get("camera") || "";
      state.ruleRequests.push(camera);
      if (state.failedCameras.has(camera))
        return respond({ error: "Rules unavailable" }, 503);
      // Include other cameras deliberately: the overlay must enforce its scope.
      return respond({ zones: state.zones });
    }
    if (path.endsWith("/status")) return respond({ enabled: false });
    if (path.endsWith("/frame"))
      return respond({ frame: frame(path.split("/")[3]) });
    if (path.endsWith("/search"))
      return respond({ observations: [], truncated: false });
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
    return respond({ error: "Unexpected fixture request" }, 404);
  });
  await page.goto(`/#${workspace}`);
  return state;
}

const card = (page: Page, camera: string) =>
  page.getByRole("region", { name: camera, exact: true });
const rule = (page: Page, camera: string, label: string) =>
  card(page, camera).locator(`.video-rule[aria-label="Rule ${label}"]`);
const toggle = (page: Page, camera: string) =>
  card(page, camera).getByRole("checkbox", {
    name: `Show rules for ${camera}`,
    exact: true,
  });

test("deployments without incident rules keep video free of unavailable-rule controls and requests", async ({
  page,
}) => {
  const state = await fixture(page, "recordings", false);
  const recording = card(page, "archive");
  await expect(
    recording.getByRole("group", {
      name: "Tracked objects in frame 1",
      exact: true,
    }),
  ).toBeVisible();
  await expect(toggle(page, "archive")).toHaveCount(0);
  await expect(
    recording.getByRole("button", { name: "Edit rules", exact: true }),
  ).toHaveCount(0);
  await expect(recording.locator(".camera-rule-status")).toHaveCount(0);
  expect(state.ruleRequests).toEqual([]);
  expect(state.errors).toEqual([]);
});

test("rules stay camera-specific and visibility preferences survive navigation and enlarged views", async ({
  page,
}) => {
  const state = await fixture(page);
  await expect(toggle(page, "north")).toBeChecked();
  await expect(toggle(page, "south")).toBeChecked();
  await expect(rule(page, "north", "North room: 1 inside")).toBeVisible();
  await expect(rule(page, "north", "Gate: line crossing")).toBeVisible();
  await expect(rule(page, "south", "South room: 2 inside")).toBeVisible();
  await expect(card(page, "north").locator(".video-rule")).toHaveCount(2);
  await expect(card(page, "south").locator(".video-rule")).toHaveCount(1);
  await expect(
    card(page, "north").getByText("Inside counts use this frame", {
      exact: true,
    }),
  ).toBeVisible();
  expect(state.ruleRequests).toContain("north");
  expect(state.ruleRequests).toContain("south");

  await card(page, "north")
    .getByRole("button", { name: "Live video", exact: true })
    .click();
  await expect(toggle(page, "north")).toBeDisabled();
  await expect(toggle(page, "north")).toBeChecked();
  await expect(card(page, "north").locator(".video-rule")).toHaveCount(0);
  await card(page, "north")
    .getByRole("button", { name: "Tracked frames", exact: true })
    .click();
  await expect(toggle(page, "north")).toBeEnabled();
  await expect(rule(page, "north", "North room: 1 inside")).toBeVisible();
  await toggle(page, "north").uncheck();
  await expect(card(page, "north").locator(".video-rule")).toHaveCount(0);
  await expect(rule(page, "south", "South room: 2 inside")).toBeVisible();

  await card(page, "south")
    .getByRole("button", { name: "Enlarge south", exact: true })
    .click();
  await expect(card(page, "north")).toHaveCount(0);
  await card(page, "south")
    .getByRole("button", { name: "Show grid south", exact: true })
    .click();
  await expect(toggle(page, "north")).not.toBeChecked();
  await openWorkspace(page, "Recordings");
  await expect(toggle(page, "archive")).toBeChecked();
  await openWorkspace(page, "Live view");
  await expect(toggle(page, "north")).not.toBeChecked();
  await expect(card(page, "north").locator(".video-rule")).toHaveCount(0);
  await expect(toggle(page, "south")).toBeChecked();
  await expect(rule(page, "south", "South room: 2 inside")).toBeVisible();
  expect(state.writes).toEqual([]);
  expect(state.errors).toEqual([]);
});

test("rule refreshes apply edits and remove stale geometry after a failed request", async ({
  page,
}) => {
  const state = await fixture(page);
  await expect(rule(page, "north", "North room: 1 inside")).toBeVisible();
  state.zones = state.zones.map((value) =>
    value.name === "North room"
      ? {
          ...value,
          name: "Moved room",
          polygon: [
            [0.6, 0.6],
            [0.9, 0.6],
            [0.9, 0.9],
            [0.6, 0.9],
          ],
          revision: 2,
        }
      : value,
  );
  await expect(rule(page, "north", "Moved room: 0 inside")).toBeVisible({
    timeout: 7000,
  });
  await expect(rule(page, "north", "North room: 1 inside")).toHaveCount(0);
  state.failedCameras.add("north");
  await expect(
    card(page, "north").getByText("Rules unavailable", { exact: true }),
  ).toBeVisible({ timeout: 7000 });
  await expect(card(page, "north").locator(".video-rule")).toHaveCount(0);
  await expect(rule(page, "south", "South room: 2 inside")).toBeVisible();
  state.failedCameras.clear();
  state.zones = state.zones.map((value) =>
    value.camera_id === "north" ? { ...value, enabled: false } : value,
  );
  await expect(
    card(page, "north").getByText("No enabled rules", { exact: true }),
  ).toBeVisible({ timeout: 7000 });
  await expect(card(page, "north").locator(".video-rule")).toHaveCount(0);
  expect(state.writes).toEqual([]);
  expect(state.errors).toEqual([]);
});

test("recording rule previews count observed centroids in the displayed frame without generating alerts", async ({
  page,
}) => {
  const state = await fixture(page, "recordings");
  const recording = card(page, "archive");
  const seek = recording.getByRole("slider", {
    name: "Recording frame for archive",
    exact: true,
  });
  await expect(rule(page, "archive", "Archive room: 1 inside")).toBeVisible();
  await expect(rule(page, "archive", "Vehicles: 1 inside")).toBeVisible();
  await expect(rule(page, "archive", "Gate: line crossing")).toBeVisible();
  await expect(recording.locator(".video-rule")).toHaveCount(3);
  await expect(
    recording.getByText("Current rules · preview on saved tracks", {
      exact: true,
    }),
  ).toBeVisible();
  await recording.getByText("About rule previews", { exact: true }).click();
  await expect(
    recording.getByText(/Playback does not generate alerts/),
  ).toBeVisible();
  await seek.fill("1");
  await expect(
    recording.getByRole("group", {
      name: "Tracked objects in frame 2",
      exact: true,
    }),
  ).toBeVisible();
  await expect(rule(page, "archive", "Archive room: 0 inside")).toBeVisible();
  await expect(rule(page, "archive", "Vehicles: 1 inside")).toBeVisible();
  await seek.fill("2");
  await expect(rule(page, "archive", "Archive room: 2 inside")).toBeVisible();
  await seek.fill("0");
  await expect(rule(page, "archive", "Archive room: 1 inside")).toBeVisible();
  await recording
    .getByRole("button", { name: "Play results for archive", exact: true })
    .click();
  await expect(seek).toHaveValue("2");
  await expect(rule(page, "archive", "Archive room: 2 inside")).toBeVisible();
  await expect(rule(page, "archive", "Gate: line crossing")).toBeVisible();
  expect(state.writes).toEqual([]);
  expect(state.errors).toEqual([]);
});
