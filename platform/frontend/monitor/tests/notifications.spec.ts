import { openWorkspace } from "./navigation";
import { openSession } from "./session";
import { expect, test, type Locator, type Page } from "@playwright/test";
import type { IncidentEvent, IncidentZone } from "../src/incidents";
import type { Frame, Track } from "../src/domain";

const trackLabel = (button: Locator) => button.locator("..").locator("text");

const image =
  "data:image/svg+xml," +
  encodeURIComponent(
    '<svg xmlns="http://www.w3.org/2000/svg" width="800" height="450"><rect width="800" height="450" fill="#23463e"/></svg>',
  );

function incident(
  id: string,
  cameraId = "north-gate",
  sound = false,
): IncidentEvent {
  const now = Date.now() / 1000;
  const zone: IncidentZone = {
    id: `${cameraId}-zone`,
    camera_id: cameraId,
    name: cameraId === "north-gate" ? "Entrance" : "Loading area",
    polygon: [
      [0.1, 0.1],
      [0.9, 0.1],
      [0.9, 0.9],
      [0.1, 0.9],
    ],
    dwell_seconds: 120,
    class_ids: [0],
    enabled: true,
    notification_sound: sound,
    revision: 1,
  };
  return {
    id,
    camera_id: cameraId,
    type: "dwell",
    zone_id: zone.id,
    zone_name: zone.name,
    zone_revision: zone.revision,
    zone,
    session_id: "notification-session",
    generation: 1,
    track_id: 42,
    class_id: 0,
    started_at_unix_s: now - 125,
    captured_at_unix_s: now,
    dwell_seconds: 125,
    timestamp_s: 125,
    frame_index: 42,
    sample_id: id,
    width: 1920,
    height: 1080,
    encoded_width: 800,
    encoded_height: 450,
    track: {
      track_id: 42,
      class_id: 0,
      class_name: "Person",
      geometry_mode: "aabb",
      geometry: [200, 80, 320, 300],
      score: 0.9,
      attributes: null,
    },
    acknowledged_at: null,
    created_at: new Date(now * 1000).toISOString(),
  };
}

async function mockIncidents(
  page: Page,
  initial: IncidentEvent[] = [],
  tracks: Track[] = [],
) {
  const state = {
    events: initial,
    polls: { "north-gate": 0, "south-gate": 0 } as Record<string, number>,
    summaryPolls: 0,
    acknowledged: [] as string[],
    evidence: [] as string[],
    errors: [] as string[],
    frames: {} as Record<string, Partial<Frame>>,
    framePolls: {} as Record<string, number>,
  };
  page.on("pageerror", (error) => state.errors.push(error.message));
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
          {
            id: "south-only",
            name: "South loading",
            camera_ids: ["south-gate"],
            mode: "independent",
          },
        ],
      });
    if (path === "/api/cameras")
      return respond({
        cameras: ["north-gate", "south-gate"].map((id) => ({
          id,
          name: id === "north-gate" ? "North camera" : "South camera",
          status: "live",
          health: null,
          archive: null,
        })),
      });
    if (path.endsWith("/frame")) {
      const cameraId = path.split("/")[3];
      state.framePolls[cameraId] = (state.framePolls[cameraId] ?? 0) + 1;
      return respond({
        frame: {
          id: "frame-1",
          camera_id: cameraId,
          session_id: "notification-session",
          generation: 1,
          frame_index: 42,
          sample_id: "sample-1",
          timestamp_s: 125,
          captured_at_unix_s: Date.now() / 1000,
          timestamp_source: "capture",
          width: 1920,
          height: 1080,
          image,
          tracks,
          ...state.frames[cameraId],
        },
      });
    }
    if (path === "/api/incidents/status") return respond({ enabled: true });
    if (path === "/api/incidents/summary") {
      state.summaryPolls++;
      const needsReview = state.events.filter(
        (event) => !event.acknowledged_at,
      );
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
    const cameraId = url.searchParams.get("camera");
    if (path === "/api/incidents/events") {
      expect(cameraId).toBeTruthy();
      state.polls[cameraId!] = (state.polls[cameraId!] || 0) + 1;
      return respond({
        events: state.events.filter(
          (event) =>
            event.camera_id === cameraId &&
            (url.searchParams.get("state") === "all" ||
              (url.searchParams.get("state") === "reviewed"
                ? Boolean(event.acknowledged_at)
                : !event.acknowledged_at)) &&
            (!url.searchParams.get("type") ||
              event.type === url.searchParams.get("type")),
        ),
      });
    }
    if (path === "/api/incidents/zones")
      return respond({ zones: [incident("rule", cameraId!).zone] });
    const match = path.match(/^\/api\/incidents\/events\/([^/]+)(\/ack)?$/);
    if (match) {
      const event = state.events.find((item) => item.id === match[1]);
      if (!event) return respond({ error: "Evidence has expired." }, 404);
      if (match[2]) {
        expect(request.method()).toBe("POST");
        expect(request.postDataJSON()).toEqual({ camera_id: event.camera_id });
        state.acknowledged.push(event.id);
        event.acknowledged_at = new Date().toISOString();
      } else {
        expect(cameraId).toBe(event.camera_id);
        state.evidence.push(event.id);
      }
      return respond({ event: { ...event, image } });
    }
    return respond({ error: "Unexpected test endpoint" }, 404);
  });
  return state;
}

async function nextPoll(
  page: Page,
  state: Awaited<ReturnType<typeof mockIncidents>>,
  cameraId = "north-gate",
) {
  const previous = state.polls[cameraId];
  await page.clock.runFor(5100);
  await expect.poll(() => state.polls[cameraId]).toBeGreaterThan(previous);
}

test("live trajectory toggles are independent per camera and reset at gaps and tracking boundaries", async ({
  page,
}) => {
  await page.clock.install();
  const person: Track = { ...incident("trajectory").track!, track_id: 0 };
  const state = await mockIncidents(page, [], [person]);
  await page.goto("/");
  const north = page.getByRole("region", { name: "north-gate", exact: true });
  const south = page.getByRole("region", { name: "south-gate", exact: true });
  const northToggle = page.getByRole("checkbox", {
    name: "Show trajectories for north-gate",
    exact: true,
  });
  const southToggle = page.getByRole("checkbox", {
    name: "Show trajectories for south-gate",
    exact: true,
  });
  const points = async (camera: "north-gate" | "south-gate") =>
    (await page
      .getByRole("region", { name: camera, exact: true })
      .locator(
        '.track-trajectory[aria-label="Trajectory for track 0"] polyline',
      )
      .getAttribute("points"))!
      .split(" ")
      .map((point) => point.split(",").map(Number));
  const publish = async (frame: Partial<Frame>) => {
    state.frames["north-gate"] = { ...state.frames["north-gate"], ...frame };
    const previous = state.framePolls["north-gate"];
    await page.clock.runFor(1100);
    await expect
      .poll(() => state.framePolls["north-gate"])
      .toBeGreaterThan(previous);
  };
  const move = (left: number): Track[] => [
    { ...person, geometry: [left, 80, left + 120, 300] },
  ];
  await expect(north.locator(".track-box")).toHaveCount(1);
  await expect(south.locator(".track-box")).toHaveCount(1);
  await expect(northToggle).not.toBeChecked();
  await expect(southToggle).not.toBeChecked();
  await northToggle.check();
  await expect.poll(() => points("north-gate")).toEqual([[260, 190]]);
  await expect(south.locator(".track-trajectory")).toHaveCount(0);
  await publish({ frame_index: 43, timestamp_s: 126, tracks: move(220) });
  await expect
    .poll(() => points("north-gate"))
    .toEqual([
      [260, 190],
      [280, 190],
    ]);
  await expect(north.locator(".track-trajectory polyline")).toHaveCSS(
    "stroke",
    "rgb(242, 60, 60)",
  );
  await expect(north.locator(".track-trajectory")).toHaveCSS(
    "pointer-events",
    "none",
  );
  await southToggle.check();
  await expect.poll(() => points("south-gate")).toEqual([[260, 190]]);
  await expect
    .poll(() => points("north-gate"))
    .toEqual([
      [260, 190],
      [280, 190],
    ]);

  await publish({ frame_index: 44, timestamp_s: 127, tracks: [] });
  await expect(north.locator(".track-trajectory")).toHaveCount(0);
  await publish({ frame_index: 45, timestamp_s: 128, tracks: move(260) });
  await expect.poll(() => points("north-gate")).toEqual([[320, 190]]);
  await publish({
    session_id: "restarted-session",
    frame_index: 0,
    timestamp_s: 0,
    tracks: move(280),
  });
  await expect.poll(() => points("north-gate")).toEqual([[340, 190]]);
  await publish({ frame_index: 1, timestamp_s: 1, tracks: move(300) });
  await expect
    .poll(() => points("north-gate"))
    .toEqual([
      [340, 190],
      [360, 190],
    ]);
  await publish({
    generation: 2,
    frame_index: 2,
    timestamp_s: 2,
    tracks: move(320),
  });
  await expect.poll(() => points("north-gate")).toEqual([[380, 190]]);
  await publish({
    width: 960,
    height: 540,
    frame_index: 3,
    timestamp_s: 3,
    tracks: move(100),
  });
  await expect.poll(() => points("north-gate")).toEqual([[160, 190]]);
  await publish({ frame_index: 1, timestamp_s: 1, tracks: move(120) });
  await expect.poll(() => points("north-gate")).toEqual([[180, 190]]);
  await northToggle.uncheck();
  await expect(north.locator(".track-trajectory")).toHaveCount(0);
  await expect(southToggle).toBeChecked();
  await expect.poll(() => points("south-gate")).toEqual([[260, 190]]);
  await openWorkspace(page, "Alerts");
  await openWorkspace(page, "Live view");
  await expect(northToggle).not.toBeChecked();
  await expect(southToggle).toBeChecked();
  await expect.poll(() => points("south-gate")).toEqual([[260, 190]]);
  expect(state.acknowledged).toEqual([]);
  expect(state.errors).toEqual([]);
});

test("live and incident evidence preserve distinct track colors for AABB and OBB objects", async ({
  page,
}) => {
  const base = incident("colored-evidence");
  const tracks: Track[] = [
    { ...base.track!, track_id: 0, geometry: [200, 80, 320, 300] },
    { ...base.track!, track_id: 1, geometry: [500, 80, 620, 300] },
    {
      ...base.track!,
      track_id: 2,
      geometry_mode: "obb",
      geometry: [900, 220, 120, 200, 0.3],
    },
  ];
  const event: IncidentEvent = {
    ...base,
    type: "occupancy",
    zone: { ...base.zone, type: "occupancy", count_threshold: 2 },
    track_id: null,
    class_id: null,
    track: null,
    tracks,
    count: 3,
    count_threshold: 2,
  };
  const state = await mockIncidents(page, [event], tracks);
  await page.goto("/");
  const colors = ["rgb(242, 60, 60)", "rgb(60, 113, 242)", "rgb(166, 242, 60)"];
  const live = page.getByRole("region", { name: "north-gate", exact: true });
  await expect(live.locator(".track-box")).toHaveCount(3);
  for (const [id, color] of colors.entries()) {
    const track = live.getByRole("button", {
      name: `Select Person track ${id}`,
      exact: true,
    });
    await expect(track.locator("polygon")).toHaveCSS("stroke", color);
    await expect(trackLabel(track)).toHaveCSS("fill", color);
  }
  await openWorkspace(page, "Alerts");
  await page
    .locator(".incident-list")
    .getByRole("button", { name: /Occupancy alert — Entrance/ })
    .click();
  const evidence = page
    .getByRole("region", { name: "Selected alert", exact: true })
    .getByRole("img", {
      name: "Alert evidence for Entrance, 3 objects",
      exact: true,
    });
  await expect(evidence).toBeVisible();
  const outlines = evidence.locator(".incident-track-overlay");
  await expect(outlines).toHaveCount(3);
  for (const [id, color] of colors.entries()) {
    await expect(outlines.nth(id)).toHaveCSS("color", color);
    await expect(outlines.nth(id)).toHaveCSS("stroke", color);
  }
  const points = (await outlines.nth(2).getAttribute("points"))!
    .split(" ")
    .map((point) => point.split(",").map(Number));
  expect(points).toHaveLength(4);
  expect(points[0][1]).not.toBe(points[1][1]);
  expect(state.evidence).toContain(event.id);
  expect(state.acknowledged).toEqual([]);
  expect(state.errors).toEqual([]);
});

test("new dwell alerts survive navigation, open exact evidence and do not replay", async ({
  page,
}) => {
  // Pause before application timers exist: reviewing must refresh the count
  // without relying on a scheduled poll or racing a running clock.
  const now = Date.now();
  await page.clock.install({ time: now - 60_000 });
  await page.clock.pauseAt(now);
  const state = await mockIncidents(page, [incident("historic")]);
  await page.goto("/");
  await expect.poll(() => state.polls["south-gate"]).toBeGreaterThan(0);
  const notifications = page.getByRole("region", {
    name: "Alert notifications",
    exact: true,
  });
  await expect(notifications.getByRole("article")).toHaveCount(0);

  state.events.push(incident("new-south", "south-gate"));
  await nextPoll(page, state, "south-gate");
  const alert = notifications.getByRole("article", {
    name: "Dwell alert — Loading area",
    exact: true,
  });
  await expect(alert).toBeVisible();
  await expect(alert).toContainText("Dwell alert — Loading area");
  await expect(alert).toContainText("South camera");
  await expect(alert).toContainText(/Person.*42/);
  await expect(alert).toContainText(/2m\s*0?5s/);
  await expect(alert.getByRole("img")).toHaveCount(0);
  await expect(
    alert.getByRole("button", { name: "Mark as reviewed", exact: true }),
  ).toHaveCount(0);
  expect(state.evidence).toEqual([]);
  await notifications.screenshot({
    path: "/tmp/boxmot-notification-desktop.png",
  });
  await nextPoll(page, state, "south-gate");
  await expect(alert).toHaveCount(1);

  await openWorkspace(page, "Search");
  await expect(alert).toBeVisible();
  expect(state.evidence).toEqual([]);
  await alert.getByRole("button", { name: "View alert", exact: true }).click();
  await expect(alert).toHaveCount(0);
  expect(state.acknowledged).toEqual([]);
  await expect(
    page.getByRole("combobox", { name: "Camera", exact: true }),
  ).toHaveValue("south-gate");
  const selected = page.getByRole("region", {
    name: "Selected alert",
    exact: true,
  });
  const evidence = selected.getByRole("img", {
    name: "Alert evidence for Loading area, track 42",
    exact: true,
  });
  await expect(evidence).toBeVisible();
  await expect(evidence.locator(".incident-zone-overlay")).toHaveCount(1);
  await expect(evidence.locator(".incident-track-overlay")).toHaveCount(1);
  expect(state.evidence).toContain("new-south");
  const alertsLink = page.getByRole("link", { name: "Alerts", exact: true });
  await expect(alertsLink).toHaveAccessibleDescription(
    "2 alerts need review across cameras and groups.",
  );
  const beforeInboxReview = state.summaryPolls;
  await selected
    .getByRole("button", { name: "Mark as reviewed", exact: true })
    .click();
  await expect.poll(() => state.acknowledged).toContain("new-south");
  await expect
    .poll(() => state.summaryPolls)
    .toBeGreaterThan(beforeInboxReview);
  await expect(alertsLink).toHaveAccessibleDescription(
    "1 alerts need review across cameras and groups.",
  );
  await nextPoll(page, state, "south-gate");
  await expect(alert).toHaveCount(0);
  await openWorkspace(page, "Live view");
  await nextPoll(page, state);
  await expect(notifications.getByRole("article")).toHaveCount(0);

  state.events.push(incident("new-north"));
  await nextPoll(page, state);
  const north = notifications.getByRole("article", {
    name: "Dwell alert — Entrance",
    exact: true,
  });
  await expect(alertsLink).toHaveAccessibleDescription(
    "2 alerts need review across cameras and groups.",
  );
  await expect(
    north.getByRole("button", { name: "Mark as reviewed", exact: true }),
  ).toHaveCount(0);
  await north.getByRole("button", { name: "View alert", exact: true }).click();
  await expect(north).toHaveCount(0);
  expect(state.acknowledged).toEqual(["new-south"]);
  await expect(
    selected.getByRole("heading", {
      name: "Dwell alert — Entrance",
      exact: true,
    }),
  ).toBeVisible();
  const beforeNorthReview = state.summaryPolls;
  await selected
    .getByRole("button", { name: "Mark as reviewed", exact: true })
    .click();
  await expect.poll(() => state.acknowledged).toContain("new-north");
  await expect
    .poll(() => state.summaryPolls)
    .toBeGreaterThan(beforeNorthReview);
  await expect(alertsLink).toHaveAccessibleDescription(
    "1 alerts need review across cameras and groups.",
  );
  await expect(north).toHaveCount(0);
  await nextPoll(page, state);
  await expect(notifications.getByRole("article")).toHaveCount(0);
  expect(state.errors).toEqual([]);
});

test("occupancy notifications keep evidence in Alerts and opening does not review them", async ({
  page,
}) => {
  await page.clock.install();
  const state = await mockIncidents(page);
  await page.goto("/");
  await expect.poll(() => state.polls["south-gate"]).toBeGreaterThan(0);
  const base = incident("queue", "south-gate");
  const event: IncidentEvent = {
    ...base,
    type: "occupancy",
    zone: { ...base.zone, type: "occupancy", count_threshold: 3 },
    track_id: null,
    class_id: null,
    track: null,
    tracks: Array.from({ length: 4 }, (_, index) => ({
      ...base.track!,
      track_id: 42 + index,
    })),
    count: 4,
    count_threshold: 3,
  };
  state.events.push(event);
  await nextPoll(page, state, "south-gate");
  const alert = page
    .getByRole("region", { name: "Alert notifications", exact: true })
    .getByRole("article", {
      name: "Occupancy alert — Loading area",
      exact: true,
    });
  await expect(alert).toContainText("Occupancy alert — Loading area");
  await expect(alert).toContainText("South camera");
  await expect(alert).toContainText(
    "4 objects in the region at alert · threshold 3.",
  );
  await expect(alert.getByRole("img")).toHaveCount(0);
  await expect(
    alert.getByRole("button", { name: "Mark as reviewed", exact: true }),
  ).toHaveCount(0);
  await nextPoll(page, state, "south-gate");
  expect(state.evidence).toEqual([]);
  await alert.getByRole("button", { name: "View alert", exact: true }).click();
  await expect(alert).toHaveCount(0);
  await expect(
    page.getByRole("combobox", { name: "Camera", exact: true }),
  ).toHaveValue("south-gate");
  const selected = page.getByRole("region", {
    name: "Selected alert",
    exact: true,
  });
  const evidence = selected.getByRole("img", {
    name: "Alert evidence for Loading area, 4 objects",
    exact: true,
  });
  await expect(evidence).toBeVisible();
  await expect(evidence.locator(".incident-track-overlay")).toHaveCount(4);
  expect(state.evidence).toContain("queue");
  expect(state.acknowledged).toEqual([]);
  await expect(
    page.getByRole("link", { name: "Alerts", exact: true }),
  ).toHaveAccessibleDescription(
    "1 alerts need review across cameras and groups.",
  );
  await openWorkspace(page, "Live view");
  await nextPoll(page, state, "south-gate");
  await expect(alert).toHaveCount(0);
  expect(state.errors).toEqual([]);
});

test("alerts follow group scope and dismissing keeps the incident in the inbox", async ({
  page,
}) => {
  await page.clock.install();
  const state = await mockIncidents(page);
  await page.goto("/");
  await expect.poll(() => state.polls["south-gate"]).toBeGreaterThan(0);
  const groups = page.getByLabel("Camera group", { exact: true });
  await groups.selectOption("group:north-only");
  await nextPoll(page, state);
  state.events.push(
    incident("out-of-scope", "south-gate"),
    incident("in-scope"),
  );
  await nextPoll(page, state);
  const notifications = page.getByRole("region", {
    name: "Alert notifications",
    exact: true,
  });
  await expect(notifications.getByRole("article")).toHaveCount(1);
  await expect(notifications).toContainText("Entrance");
  await expect(notifications).not.toContainText("Loading area");

  await groups.selectOption("group:south-only");
  await nextPoll(page, state, "south-gate");
  await expect(notifications.getByRole("article")).toHaveCount(0);
  state.events.push(incident("new-in-scope", "south-gate"));
  await nextPoll(page, state, "south-gate");
  const alert = notifications.getByRole("article", {
    name: "Dwell alert — Loading area",
    exact: true,
  });
  await expect(alert).toBeVisible();
  const alertsLink = page.getByRole("link", { name: "Alerts", exact: true });
  await expect(alertsLink).toHaveAccessibleDescription(
    "3 alerts need review across cameras and groups.",
  );
  await alert
    .getByRole("button", { name: "Dismiss notification", exact: true })
    .click();
  await nextPoll(page, state, "south-gate");
  await expect(alert).toHaveCount(0);
  expect(state.acknowledged).toEqual([]);
  await expect(alertsLink).toHaveAccessibleDescription(
    "3 alerts need review across cameras and groups.",
  );
  await openWorkspace(page, "Alerts");
  await expect(
    page
      .getByRole("combobox", { name: "Camera", exact: true })
      .locator("option"),
  ).toHaveCount(2);
  await page
    .getByRole("combobox", { name: "Camera", exact: true })
    .selectOption("south-gate");
  await expect(page.locator(".incident-list button")).toHaveCount(2);
  expect(state.errors).toEqual([]);
});

test("View alert still opens evidence when another reviewer has reviewed it", async ({
  page,
}) => {
  await page.clock.install();
  const state = await mockIncidents(page);
  await page.goto("/#incidents");
  await expect.poll(() => state.polls["south-gate"]).toBeGreaterThan(0);
  await page
    .getByRole("combobox", { name: "Camera", exact: true })
    .selectOption("south-gate");
  await page.getByLabel("Review status").selectOption("reviewed");
  await page
    .getByRole("combobox", { name: "Rule type", exact: true })
    .selectOption("occupancy");
  const event = incident("reviewed-elsewhere", "south-gate");
  state.events.push(event);
  await nextPoll(page, state, "south-gate");
  const alert = page.getByRole("article", {
    name: "Dwell alert — Loading area",
    exact: true,
  });
  await expect(alert).toBeVisible();
  event.acknowledged_at = new Date().toISOString();
  await alert.getByRole("button", { name: "View alert", exact: true }).click();
  await expect(
    page.getByRole("combobox", { name: "Camera", exact: true }),
  ).toHaveValue("south-gate");
  await expect(page.getByLabel("Review status")).toHaveValue("all");
  await expect(
    page.getByRole("combobox", { name: "Rule type", exact: true }),
  ).toHaveValue("all");
  await expect(
    page
      .getByRole("region", { name: "Selected alert", exact: true })
      .getByRole("img", {
        name: "Alert evidence for Loading area, track 42",
        exact: true,
      }),
  ).toBeVisible();
  await expect(
    page.getByRole("button", { name: "Reviewed", exact: true }),
  ).toBeDisabled();
  expect(state.errors).toEqual([]);
});

async function mockAudio(page: Page, blocked: boolean) {
  await page.addInitScript((blocked) => {
    const sound = { constructed: 0, resumed: 0, played: 0 };
    Object.assign(window, { notificationSoundTest: sound });
    class TestAudioContext {
      state = "suspended";
      currentTime = 0;
      destination = {};
      constructor() {
        sound.constructed++;
      }
      async resume() {
        sound.resumed++;
        if (blocked)
          throw new DOMException("Audio blocked by browser", "NotAllowedError");
        this.state = "running";
      }
      async close() {}
      createOscillator() {
        return {
          type: "sine",
          frequency: { value: 0, setValueAtTime() {} },
          connect() {},
          start() {
            sound.played++;
          },
          stop() {},
        };
      }
      createGain() {
        return {
          gain: {
            value: 0,
            setValueAtTime() {},
            exponentialRampToValueAtTime() {},
            linearRampToValueAtTime() {},
          },
          connect() {},
        };
      }
    }
    Object.defineProperty(window, "AudioContext", {
      value: TestAudioContext,
    });
  }, blocked);
}

test("muted and browser-blocked sound still show visual alerts", async ({
  page,
}) => {
  await mockAudio(page, true);
  await page.clock.install();
  const state = await mockIncidents(page);
  await page.goto("/");
  await expect.poll(() => state.polls["north-gate"]).toBeGreaterThan(0);
  state.events.push(incident("muted", "north-gate", true));
  await nextPoll(page, state);
  const notifications = page.getByRole("region", {
    name: "Alert notifications",
    exact: true,
  });
  await expect(notifications.getByRole("article")).toHaveCount(1);
  expect(
    await page.evaluate(() => (window as any).notificationSoundTest),
  ).toEqual({
    constructed: 0,
    resumed: 0,
    played: 0,
  });
  await page
    .getByRole("button", { name: "Enable alert sound", exact: true })
    .click();
  await expect
    .poll(() =>
      page.evaluate(() => (window as any).notificationSoundTest.resumed),
    )
    .toBe(1);
  state.events.push(incident("blocked", "south-gate", true));
  await nextPoll(page, state, "south-gate");
  await expect(
    notifications.getByRole("article", {
      name: "Dwell alert — Loading area",
      exact: true,
    }),
  ).toBeVisible();
  expect(
    await page.evaluate(() => (window as any).notificationSoundTest.played),
  ).toBe(0);
  expect(state.errors).toEqual([]);
});

test("enabled browser audio chimes only for regions that opt in", async ({
  page,
}) => {
  await mockAudio(page, false);
  await page.clock.install();
  const state = await mockIncidents(page);
  await page.goto("/");
  await expect.poll(() => state.polls["north-gate"]).toBeGreaterThan(0);
  await page
    .getByRole("button", { name: "Enable alert sound", exact: true })
    .click();
  await expect
    .poll(() =>
      page.evaluate(() => (window as any).notificationSoundTest.resumed),
    )
    .toBe(1);
  const initial = await page.evaluate(
    () => (window as any).notificationSoundTest.played,
  );
  state.events.push(incident("quiet-region"));
  await nextPoll(page, state);
  const notifications = page.getByRole("region", {
    name: "Alert notifications",
    exact: true,
  });
  await expect(notifications.getByRole("article")).toHaveCount(1);
  expect(
    await page.evaluate(() => (window as any).notificationSoundTest.played),
  ).toBe(initial);
  state.events.push(incident("audible-region", "south-gate", true));
  await nextPoll(page, state, "south-gate");
  await expect(notifications.getByRole("article")).toHaveCount(2);
  await expect
    .poll(() =>
      page.evaluate(() => (window as any).notificationSoundTest.played),
    )
    .toBeGreaterThan(initial);
  const played = await page.evaluate(
    () => (window as any).notificationSoundTest.played,
  );
  await nextPoll(page, state);
  expect(
    await page.evaluate(() => (window as any).notificationSoundTest.played),
  ).toBe(played);
  expect(state.errors).toEqual([]);
});

test("a burst of alerts stays bounded and links to the full inbox", async ({
  page,
}) => {
  await page.clock.install();
  const state = await mockIncidents(page);
  await page.goto("/");
  await expect.poll(() => state.polls["north-gate"]).toBeGreaterThan(0);
  state.events.push(
    ...Array.from({ length: 7 }, (_, index) =>
      incident(`burst-${index}`, index < 4 ? "north-gate" : "south-gate"),
    ),
  );
  await nextPoll(page, state);
  const notifications = page.getByRole("region", {
    name: "Alert notifications",
    exact: true,
  });
  await expect(notifications.getByRole("article")).toHaveCount(3);
  const more = notifications.getByRole("button", {
    name: "More alerts in Alerts",
    exact: true,
  });
  await expect(more).toBeVisible();
  await page.setViewportSize({ width: 390, height: 844 });
  const bounds = (await notifications.boundingBox())!;
  expect(bounds.x).toBeGreaterThanOrEqual(0);
  expect(bounds.x + bounds.width).toBeLessThanOrEqual(390);
  expect(bounds.height).toBeLessThan(844 / 2);
  await expect(notifications.getByRole("img")).toHaveCount(0);
  expect(state.evidence).toEqual([]);
  await notifications.screenshot({
    path: "/tmp/boxmot-notification-mobile.png",
  });
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= window.innerWidth,
    ),
  ).toBe(true);
  await more.click();
  await expect(
    page.getByRole("combobox", { name: "Camera", exact: true }),
  ).toHaveValue("north-gate");
  await expect(page.locator(".incident-list button")).toHaveCount(4);
  await page
    .getByRole("combobox", { name: "Camera", exact: true })
    .selectOption("south-gate");
  await expect(page.locator(".incident-list button")).toHaveCount(3);
  expect(state.errors).toEqual([]);
});

test("observed duration advances on the same alert and continues after acknowledgement", async ({
  page,
}) => {
  await mockAudio(page, false);
  await page.clock.install();
  const state = await mockIncidents(page);
  await page.goto("/");
  await expect.poll(() => state.polls["north-gate"]).toBeGreaterThan(0);
  await page
    .getByRole("button", { name: "Enable alert sound", exact: true })
    .click();
  const lastSeen = await page.evaluate(() => Date.now() / 1000);
  const event: IncidentEvent = {
    ...incident("ongoing", "north-gate", true),
    dwell_seconds: 3,
    started_at_unix_s: lastSeen - 3,
    captured_at_unix_s: lastSeen,
    visit_dwell_seconds: 3,
    visit_last_seen_at_unix_s: lastSeen,
    visit_status: "active",
  };
  event.zone.dwell_seconds = 3;
  state.events.push(event);
  await nextPoll(page, state);
  const alert = page
    .getByRole("region", { name: "Alert notifications", exact: true })
    .getByRole("article");
  await expect(alert).toHaveCount(1);
  await expect(alert).toContainText(/\b3s\b/);
  const played = await page.evaluate(
    () => (window as any).notificationSoundTest.played,
  );

  event.visit_dwell_seconds = 20;
  event.visit_last_seen_at_unix_s = await page.evaluate(
    () => Date.now() / 1000,
  );
  await nextPoll(page, state);
  await expect(alert).toHaveCount(1);
  await expect(alert).toContainText(/\b20s\b/);
  expect(
    await page.evaluate(() => (window as any).notificationSoundTest.played),
  ).toBe(played);
  await alert.getByRole("button", { name: "View alert", exact: true }).click();
  await expect(alert).toHaveCount(0);
  expect(state.acknowledged).toEqual([]);
  const detail = page.getByRole("region", {
    name: "Selected alert",
    exact: true,
  });
  await expect(detail.locator(".incident-summary")).toContainText(/\b20s\b/);
  await expect(detail.getByText("3s", { exact: true })).toBeVisible();
  await detail
    .getByRole("button", { name: "Mark as reviewed", exact: true })
    .click();
  await page.getByLabel("Review status").selectOption("open");
  await expect(page.locator(".incident-list button")).toHaveCount(0);

  event.visit_dwell_seconds = 35;
  event.visit_last_seen_at_unix_s = await page.evaluate(
    () => Date.now() / 1000,
  );
  await nextPoll(page, state);
  await expect(detail.locator(".incident-summary")).toContainText(/\b35s\b/);
  await expect(
    detail.getByRole("button", { name: "Reviewed", exact: true }),
  ).toBeDisabled();
  await expect(alert).toHaveCount(0);

  event.visit_status = "ended";
  await nextPoll(page, state);
  await expect(detail.locator(".incident-summary")).toContainText(
    /was in the region/i,
  );
  await page.clock.runFor(30000);
  await expect(detail.locator(".incident-summary")).toContainText(/\b35s\b/);
  expect(
    await page.evaluate(() => (window as any).notificationSoundTest.played),
  ).toBe(played);
  expect(state.errors).toEqual([]);
});

test("stale and interrupted observations never manufacture a longer visit", async ({
  page,
}) => {
  await page.clock.install();
  const state = await mockIncidents(page);
  await page.goto("/");
  await expect.poll(() => state.polls["north-gate"]).toBeGreaterThan(0);
  const event: IncidentEvent = {
    ...incident("stale-visit"),
    dwell_seconds: 3,
    visit_dwell_seconds: 12,
    visit_last_seen_at_unix_s: await page.evaluate(() => Date.now() / 1000),
    visit_status: "active",
  };
  state.events.push(event);
  await nextPoll(page, state);
  const alert = page
    .getByRole("region", { name: "Alert notifications", exact: true })
    .getByRole("article");
  await expect(alert).toContainText(/\b12s\b/);
  await page.clock.runFor(20000);
  await expect(alert).toContainText(/last observed/i);
  await expect(alert).toContainText(/\b12s\b/);
  event.visit_status = "interrupted";
  await nextPoll(page, state);
  await expect(alert).toContainText(/tracking interrupted/i);
  await expect(alert).toContainText(/\b12s\b/);
  expect(state.errors).toEqual([]);
});

test("analysis receives all-camera notifications while Live view retains its selected group", async ({
  page,
}) => {
  await page.clock.install();
  const state = await mockIncidents(page);
  await page.goto("/");
  await expect.poll(() => state.polls["south-gate"]).toBeGreaterThan(0);
  await page
    .getByLabel("Camera group", { exact: true })
    .selectOption("group:north-only");
  await nextPoll(page, state);
  await openWorkspace(page, "Rules");
  await page.getByText("Workspace details", { exact: true }).click();
  await expect(
    page.getByText("Notifications: all cameras", { exact: true }),
  ).toBeVisible();
  await expect(
    page
      .getByRole("combobox", { name: "Camera", exact: true })
      .locator("option"),
  ).toHaveCount(2);
  await page
    .getByRole("combobox", { name: "Camera", exact: true })
    .selectOption("south-gate");
  await nextPoll(page, state, "south-gate");
  state.events.push(incident("south-from-analytics", "south-gate"));
  await nextPoll(page, state, "south-gate");
  const alert = page
    .getByRole("region", { name: "Alert notifications", exact: true })
    .getByRole("article", { name: "Dwell alert — Loading area", exact: true });
  await expect(alert).toBeVisible();
  await alert.getByRole("button", { name: "View alert", exact: true }).click();
  await expect(
    page.getByRole("combobox", { name: "Camera", exact: true }),
  ).toHaveValue("south-gate");
  await expect(
    page.getByRole("region", { name: "Selected alert" }).getByRole("heading", {
      name: "Dwell alert — Loading area",
      exact: true,
    }),
  ).toBeVisible();
  await openWorkspace(page, "Live view");
  await expect(page.getByLabel("Camera group", { exact: true })).toHaveValue(
    "group:north-only",
  );
  await expect(alert).toHaveCount(0);
  expect(state.errors).toEqual([]);
});

test("background alert polling leaves connection capacity for video while reading every camera", async ({
  page,
}) => {
  await mockIncidents(page);
  let active = 0;
  let peak = 0;
  const cameras: string[] = [];
  await page.route("**/api/incidents/events?**", async (route) => {
    const camera = new URL(route.request().url()).searchParams.get("camera")!;
    cameras.push(camera);
    active++;
    peak = Math.max(peak, active);
    await new Promise((resolve) => setTimeout(resolve, 100));
    await route.fulfill({
      json: { events: [incident(`saved-${camera}`, camera)] },
    });
    active--;
  });
  await page.goto("/#live");
  await expect.poll(() => cameras.length).toBe(2);
  expect(new Set(cameras)).toEqual(new Set(["north-gate", "south-gate"]));
  expect(peak).toBe(1);
});

test("an exhausted alert poll continues with later cameras on the next cycle", async ({
  page,
}) => {
  await page.clock.install();
  await page.addInitScript(() => {
    const native = window.fetch;
    const state = window as typeof window & {
      delayPolls?: boolean;
      delayedPolls?: number;
      stalledPolls?: number;
    };
    window.fetch = async (input, options) => {
      const path = String(input);
      if (
        state.delayPolls &&
        path.includes("/api/incidents/events?camera=north-gate&")
      ) {
        state.delayedPolls = (state.delayedPolls || 0) + 1;
        await new Promise<void>((resolve, reject) => {
          const abort = () => {
            clearTimeout(timer);
            reject(new DOMException("Aborted", "AbortError"));
          };
          const timer = setTimeout(() => {
            options!.signal!.removeEventListener("abort", abort);
            resolve();
          }, 10000);
          options!.signal!.addEventListener("abort", abort, { once: true });
        });
      }
      if (
        state.delayPolls &&
        path.includes("/api/incidents/events?camera=middle-gate&")
      ) {
        state.stalledPolls = (state.stalledPolls || 0) + 1;
        return new Promise<Response>((_, reject) => {
          options!.signal!.addEventListener(
            "abort",
            () => reject(new DOMException("Aborted", "AbortError")),
            { once: true },
          );
        });
      }
      return native(input, options);
    };
  });
  const state = await mockIncidents(page);
  await page.route("**/api/cameras", (route) =>
    route.fulfill({
      json: {
        cameras: ["north-gate", "middle-gate", "south-gate"].map((id) => ({
          id,
          name: id === "south-gate" ? "South camera" : id,
          status: "offline",
          health: null,
          archive: null,
        })),
      },
    }),
  );
  await page.goto("/#live");
  await expect.poll(() => state.polls["south-gate"]).toBe(1);
  state.events.push(incident("later-camera", "south-gate"));
  await page.evaluate(() => {
    (window as typeof window & { delayPolls: boolean }).delayPolls = true;
  });
  await page.clock.runFor(5100);
  // The camera list uses native fetch. Wait until it resolves and the delay
  // starts before advancing the fake clock through that camera's request.
  await expect
    .poll(() =>
      page.evaluate(
        () => (window as typeof window & { delayedPolls: number }).delayedPolls,
      ),
    )
    .toBe(1);
  // The first camera consumes ten seconds, leaving only ten of the twenty-second cycle.
  await page.clock.runFor(10100);
  await expect
    .poll(() =>
      page.evaluate(
        () => (window as typeof window & { stalledPolls: number }).stalledPolls,
      ),
    )
    .toBe(1);
  // The whole-cycle deadline interrupts camera two before its own fifteen-second timeout.
  await page.clock.runFor(10100);
  await expect(
    page.getByText("Some live alerts are unavailable. Retrying…", {
      exact: true,
    }),
  ).toBeVisible();
  expect(state.polls["south-gate"]).toBe(1);
  await page.clock.runFor(5100);
  await expect.poll(() => state.polls["south-gate"]).toBe(2);
  await expect(
    page.getByRole("region", { name: "Alert notifications" }),
  ).toContainText("South camera");
  expect(state.errors).toEqual([]);
});
