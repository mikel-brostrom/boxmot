import { expect, test, type Locator, type Page } from "@playwright/test";
import type { AssociationAssignment, Frame, Track } from "../src/domain";
import { openSession } from "./session";

const globalId = "72b39b31-9c55-5e86-80ea-6e078b30e3cd";
const image =
  "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=";

function frame(camera: string, localId: number, index = 250): Frame {
  const timestamp = index / 25;
  const assignment: AssociationAssignment = {
    camera_id: camera,
    session_id: `session-${camera}`,
    generation: 1,
    track_id: localId,
    global_id: globalId,
    group_id: "terrace",
    calibration_version: "calibration-1",
    calibration_epoch: 1,
    first_seen: Date.now() / 1000 - 10,
    last_seen: Date.now() / 1000,
    confirmed_at: Date.now() / 1000 - 5,
    first_timestamp_s: 0,
    last_timestamp_s: timestamp,
    confirmed_timestamp_s: 5,
  };
  const track: Track = {
    track_id: localId,
    class_id: 0,
    class_name: "Person",
    geometry_mode: "aabb",
    geometry: [80, 60, 120, 180],
    score: 0.9,
    attributes: null,
    association: assignment,
  };
  return {
    id: `${camera}-${index}`,
    camera_id: camera,
    session_id: assignment.session_id,
    generation: 1,
    frame_index: index,
    sample_id: String(index),
    timestamp_s: timestamp,
    captured_at_unix_s: Date.now() / 1000,
    timestamp_source: "capture",
    width: 360,
    height: 288,
    image,
    tracks: [track],
  };
}

async function fixture(page: Page, live = false) {
  const source = live
    ? await page.request.get("/api/cameras/north-gate/frame")
    : null;
  const jpeg = source
    ? Buffer.from((await source.json()).frame.image.split(",")[1], "base64")
    : null;
  const latest = Date.now() / 1000;
  const state = {
    frames: new Map([
      ["terrace-0", frame("terrace-0", 7)],
      ["terrace-1", frame("terrace-1", 82)],
    ]),
    errors: [] as string[],
    writes: [] as string[],
  };
  page.on("pageerror", (error) => state.errors.push(error.message));
  await page.route("**/api/**", async (route) => {
    const request = route.request();
    const path = new URL(request.url()).pathname;
    if (request.method() !== "GET") state.writes.push(path);
    const respond = (json: unknown) => route.fulfill({ json });
    if (path === "/api/auth/session") return respond(openSession);
    if (path === "/api/cameras")
      return respond({
        cameras: [...state.frames.keys()].map((id) => ({
          id,
          source_type: "network",
          status: "live",
          health: null,
          archive: live
            ? {
                earliest: latest - 10,
                latest,
                frames: 10,
                fps: 1,
                failures: 0,
                dropped: 0,
              }
            : null,
          live: { enabled: live, fps: 5, width: 360, max_age_s: 5 },
        })),
      });
    if (path === "/api/camera-groups" || path === "/api/registry/groups")
      return respond({
        groups: ["terrace", "another"].map((id) => ({
          id,
          name: id === "terrace" ? "Terrace" : "Another group",
          camera_ids: [...state.frames.keys()],
          mode: "overlapping",
          active_version: "calibration-1",
          invalidated_reason: null,
          status: "calibrated",
        })),
      });
    if (path === "/api/association/status")
      return respond({
        available: true,
        status: "running",
        groups: [
          { id: "terrace", name: "Terrace", active_version: "calibration-1" },
        ],
      });
    if (path.startsWith("/api/association/identities/"))
      return respond({ global_id: globalId, members: [], truncated: false });
    if (path.endsWith("/status")) return respond({ enabled: false });
    if (path === "/api/incidents/summary")
      return respond({ needs_review: 0, cameras: {} });
    if (path.endsWith("/events")) return respond({ events: [] });
    if (path.endsWith("/search"))
      return respond({ observations: [], truncated: false });
    if (path.endsWith("/frame"))
      return respond({ frame: state.frames.get(path.split("/")[3]) || null });
    if (path.endsWith("/live") && jpeg) {
      const current = state.frames.get(path.split("/")[3])!;
      const metadata = Buffer.from(
        JSON.stringify({ ...current, image: undefined, retained: false }),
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
  return state;
}

const card = (page: Page, camera: string) =>
  page.getByRole("region", { name: camera, exact: true });
const track = (page: Page, camera: string, id: number) =>
  card(page, camera).getByRole("button", {
    name: `Select Person track ${id}`,
    exact: true,
  });
const trackLabel = (button: Locator) => button.locator("..").locator("text");
const objectRow = (page: Page, camera: string) =>
  page.locator(".object-section tbody tr").filter({
    has: page.getByRole("cell", { name: camera, exact: true }),
  });

test("the same global object keeps its label and color on both live cameras and local reselection", async ({
  page,
}) => {
  const state = await fixture(page);
  const first = track(page, "terrace-0", 7);
  const second = track(page, "terrace-1", 82);
  await expect(trackLabel(first)).toHaveText("Person · G72b39b31");
  await expect(trackLabel(second)).toHaveText("Person · G72b39b31");
  await expect(second).toHaveAttribute("data-global-id", globalId);
  const color = await first.evaluate(
    (element) => getComputedStyle(element).color,
  );
  await expect(second.locator("polygon")).toHaveCSS("stroke", color);
  await expect(trackLabel(second)).toHaveCSS("fill", color);
  for (const [camera, localId] of [
    ["terrace-0", 7],
    ["terrace-1", 82],
  ] as const) {
    const row = objectRow(page, camera);
    await expect(row.locator("strong")).toHaveText("Person G72b39b31");
    await expect(row.locator("strong .mono")).toHaveCSS("color", color);
    await expect(row).toContainText(`Local L${localId}`);
  }
  await first.click();
  await expect(page.locator(".object-title h2")).toHaveText("Person G72b39b31");
  await expect(page.locator(".object-title h2 .mono")).toHaveCSS(
    "color",
    color,
  );
  await expect(page.locator(".object-title p")).toContainText(
    "terrace-0 · Local L7",
  );
  await expect(first).toHaveAttribute("aria-pressed", "true");
  await expect(second).toHaveAttribute("aria-pressed", "true");
  await expect(
    card(page, "terrace-0").locator(".track-selection-guides"),
  ).toHaveCSS("color", color);
  await expect(
    page.getByRole("region", { name: "Global identity", exact: true }),
  ).toContainText("G72b39b31");
  await expect(first.locator("title")).toContainText("ground plane");
  // The label remains a mouse target even though it is outside the button bounds.
  await trackLabel(second).click();
  await expect(second).toHaveAttribute("aria-pressed", "true");
  await expect(first).toHaveAttribute("aria-pressed", "true");
  await expect(page.locator(".object-title h2")).toHaveText("Person G72b39b31");
  await expect(page.locator(".object-title p")).toContainText(
    "terrace-1 · Local L82",
  );

  // A new local fragment can be linked to the same global object without changing its appearance.
  state.frames.set("terrace-1", frame("terrace-1", 83, 251));
  const replacement = track(page, "terrace-1", 83);
  await expect(trackLabel(replacement)).toHaveText("Person · G72b39b31");
  await expect(replacement.locator("polygon")).toHaveCSS("stroke", color);
  await expect(replacement).toHaveAttribute("aria-pressed", "true");
  expect(state.errors).toEqual([]);
  expect(state.writes).toEqual([]);
});

test("pending local tracks become global only after confirmation and scope changes clear the link", async ({
  page,
}) => {
  const state = await fixture(page);
  const pending = frame("terrace-1", 82, 251);
  pending.tracks[0].association = null;
  state.frames.set("terrace-1", pending);
  const second = track(page, "terrace-1", 82);
  await expect(trackLabel(second)).toHaveText("Person · L82");
  await expect(second).not.toHaveAttribute("data-global-id");
  await expect(objectRow(page, "terrace-1").locator("strong")).toHaveText(
    "Person L82",
  );
  await second.click();
  await expect(page.locator(".object-title h2")).toHaveText("Person L82");
  await expect(
    page.getByRole("region", { name: "Global identity", exact: true }),
  ).toHaveCount(0);
  state.frames.set("terrace-1", frame("terrace-1", 82, 252));
  await expect(trackLabel(second)).toHaveText("Person · G72b39b31");
  await expect(objectRow(page, "terrace-1").locator("strong")).toHaveText(
    "Person G72b39b31",
  );
  await expect(page.locator(".object-title h2")).toHaveText("Person G72b39b31");
  await page
    .getByRole("combobox", { name: "Camera group", exact: true })
    .selectOption("group:another");
  await expect(trackLabel(second)).toHaveText("Person · L82");
  await expect(second).not.toHaveAttribute("data-global-id");
  await expect(objectRow(page, "terrace-1").locator("strong")).toHaveText(
    "Person L82",
  );
  await second.click();
  await expect(page.locator(".object-title h2")).toHaveText("Person L82");
  await expect(
    page.getByRole("region", { name: "Global identity", exact: true }),
  ).toHaveCount(0);
  await page
    .getByRole("combobox", { name: "Camera group", exact: true })
    .selectOption("group:terrace");
  await expect(trackLabel(second)).toHaveText("Person · G72b39b31");
  expect(state.errors).toEqual([]);
  expect(state.writes).toEqual([]);
});

test("live trajectory and selection guides use the current global color without merging camera geometry", async ({
  page,
}) => {
  const state = await fixture(page);
  await page
    .getByRole("checkbox", {
      name: "Show trajectories for terrace-0",
      exact: true,
    })
    .check();
  const moved = frame("terrace-0", 7, 251);
  moved.tracks[0].geometry = [90, 60, 130, 180];
  state.frames.set("terrace-0", moved);
  const first = track(page, "terrace-0", 7);
  const color = await first.evaluate(
    (element) => getComputedStyle(element).color,
  );
  const trajectory = card(page, "terrace-0").getByLabel(
    "Trajectory for track 7",
    { exact: true },
  );
  await expect(trajectory).toHaveCSS("color", color);
  await expect
    .poll(() => trajectory.locator("polyline").getAttribute("points"))
    .toBe("100,120 110,120");
  await expect(
    card(page, "terrace-1").locator(".track-trajectory"),
  ).toHaveCount(0);
  await first.click();
  await expect(
    card(page, "terrace-0").locator(".track-selection-guides"),
  ).toHaveCSS("color", color);
  expect(state.errors).toEqual([]);
  expect(state.writes).toEqual([]);
});

test("asynchronous live confirmations update boxes, trails, list and selection before the snapshot timer", async ({
  page,
}) => {
  // Hold the snapshot cadence's clock still. Identity changes must propagate on
  // their own, without a later one-second position refresh making this pass.
  await page.addInitScript(() => {
    Object.defineProperty(performance, "now", { value: () => 0 });
  });
  const state = await fixture(page, true);
  const first = track(page, "terrace-0", 7);
  const second = track(page, "terrace-1", 82);
  await expect(trackLabel(first)).toHaveText("Person · G72b39b31");
  const color = await first.evaluate(
    (element) => getComputedStyle(element).color,
  );
  for (const [camera, localId] of [
    ["terrace-0", 7],
    ["terrace-1", 82],
  ] as const) {
    await expect(objectRow(page, camera).locator("strong")).toHaveText(
      "Person G72b39b31",
    );
    await page
      .getByRole("checkbox", {
        name: `Show trajectories for ${camera}`,
        exact: true,
      })
      .check();
    const moved = frame(camera, localId, 251);
    moved.tracks[0].geometry = [90, 60, 130, 180];
    state.frames.set(camera, moved);
    const trajectory = card(page, camera).getByLabel(
      `Trajectory for track ${localId}`,
      { exact: true },
    );
    await expect(trajectory.locator("polyline")).toHaveAttribute(
      "points",
      "100,120 110,120",
    );
    await expect(trajectory).toHaveCSS("color", color);
  }
  await second.click();
  const title = page.locator(".object-title h2");
  await expect(title).toHaveText("Person G72b39b31");
  await expect(title.locator(".mono")).toHaveCSS("color", color);

  const pending = frame("terrace-1", 82, 252);
  pending.tracks[0].association = null;
  state.frames.set("terrace-1", pending);
  await expect(trackLabel(second)).toHaveText("Person · L82");
  await expect(objectRow(page, "terrace-1").locator("strong")).toHaveText(
    "Person L82",
  );
  await expect(title).toHaveText("Person L82");

  const confirmed = frame("terrace-1", 82, 253);
  confirmed.tracks[0].association = {
    ...confirmed.tracks[0].association!,
    last_timestamp_s: 9.4,
    live_identity_confirmed: true,
  };
  state.frames.set("terrace-1", confirmed);
  await expect(trackLabel(second)).toHaveText("Person · G72b39b31");
  await expect(second.locator("polygon")).toHaveCSS("stroke", color);
  await expect(objectRow(page, "terrace-1").locator("strong .mono")).toHaveCSS(
    "color",
    color,
  );
  await expect(title).toHaveText("Person G72b39b31");
  await expect(title.locator(".mono")).toHaveCSS("color", color);
  await expect(
    card(page, "terrace-1").getByLabel("Trajectory for track 82", {
      exact: true,
    }),
  ).toHaveCSS("color", color);
  await expect(
    card(page, "terrace-1").locator(".track-selection-guides"),
  ).toHaveCSS("color", color);

  // A genuinely different assignment must remain visibly different; the UI
  // must not conceal a tracking error with a remembered color or old label.
  const replacementId = "a9c39b31-9c55-5e86-80ea-6e078b30e3cd";
  state.frames.set("terrace-1", {
    ...confirmed,
    id: "replacement-person",
    frame_index: 254,
    timestamp_s: 11,
    tracks: [
      {
        ...confirmed.tracks[0],
        association: {
          ...confirmed.tracks[0].association!,
          global_id: replacementId,
          calibration_epoch: 2,
          confirmed_timestamp_s: 11,
        },
      },
    ],
  });
  await expect(second).toHaveAttribute("data-global-id", replacementId);
  await expect(title).toHaveText("Person Ga9c39b31");
  await expect(objectRow(page, "terrace-1").locator("strong")).toHaveText(
    "Person Ga9c39b31",
  );
  const replacementColor = await second.evaluate(
    (element) => getComputedStyle(element).color,
  );
  expect(replacementColor).not.toBe(color);
  await expect(title.locator(".mono")).toHaveCSS("color", replacementColor);
  await expect(
    card(page, "terrace-1").getByLabel("Trajectory for track 82", {
      exact: true,
    }),
  ).toHaveCSS("color", replacementColor);
  await expect(
    card(page, "terrace-1").locator(".track-selection-guides"),
  ).toHaveCSS("color", replacementColor);
  await expect(first).toHaveAttribute("data-global-id", globalId);
  await expect(first.locator("polygon")).toHaveCSS("stroke", color);
  expect(state.errors).toEqual([]);
  expect(state.writes).toEqual([]);
});

test("live identity stays stable through advancing frames with old motion evidence but historical and revoked links stay local", async ({
  page,
}) => {
  const state = await fixture(page, true);
  const current = state.frames.get("terrace-0")!;
  current.tracks[0].association = {
    ...current.tracks[0].association!,
    last_timestamp_s: 9.4,
    live_identity_confirmed: true,
  };
  const first = track(page, "terrace-0", 7);
  await expect(trackLabel(first)).toHaveText("Person · G72b39b31");
  await expect(card(page, "terrace-0").locator("svg > image")).toHaveAttribute(
    "href",
    /^blob:/,
  );
  const color = await first.evaluate(
    (element) => getComputedStyle(element).color,
  );
  // The gateway keeps the same confirmed identity while a delayed motion refresh
  // leaves last_timestamp_s unchanged. Every iteration waits for a new live frame.
  for (let index = 1; index <= 8; index++) {
    const x = 80 + index;
    state.frames.set("terrace-0", {
      ...current,
      id: `continued-${index}`,
      timestamp_s: 10 + index * 2,
      frame_index: 250 + index,
      tracks: [{ ...current.tracks[0], geometry: [x, 60, x + 40, 180] }],
    });
    await expect(first.locator("polygon")).toHaveAttribute(
      "points",
      `${x},60 ${x + 40},60 ${x + 40},180 ${x},180`,
    );
    await expect(trackLabel(first)).toHaveText("Person · G72b39b31");
    await expect(first.locator("polygon")).toHaveCSS("stroke", color);
    await expect(objectRow(page, "terrace-0").locator("strong")).toHaveText(
      "Person G72b39b31",
    );
  }
  await first.click();
  await expect(page.locator(".object-title h2")).toHaveText("Person G72b39b31");
  const slider = page.getByRole("slider", {
    name: "Playback time",
    exact: true,
  });
  const latest = Number(await slider.getAttribute("max"));
  state.frames.set("terrace-0", {
    ...state.frames.get("terrace-0")!,
    captured_at_unix_s: latest - 2,
  });
  await slider.fill(String(latest - 1));
  await expect(trackLabel(first)).toHaveText("Person · L7");
  await expect(objectRow(page, "terrace-0").locator("strong")).toHaveText(
    "Person L7",
  );
  // Inspect the returned historical frame after seeking.
  await first.click();
  await expect(page.locator(".object-title h2")).toHaveText("Person L7");
  await expect(
    page.getByRole("region", { name: "Global identity", exact: true }),
  ).toHaveCount(0);
  await page.getByRole("button", { name: "Live", exact: true }).click();
  await expect(trackLabel(first)).toHaveText("Person · G72b39b31");

  // A contradictory local-ID switch closes the previous interval even if a
  // delayed packet still includes its old live proof.
  state.frames.set("terrace-0", {
    ...current,
    id: "closed-interval",
    timestamp_s: 27,
    tracks: [
      {
        ...current.tracks[0],
        association: {
          ...current.tracks[0].association!,
          ended_timestamp_s: 27,
        },
      },
    ],
  });
  await expect(trackLabel(first)).toHaveText("Person · L7");
  await expect(objectRow(page, "terrace-0").locator("strong")).toHaveText(
    "Person L7",
  );
  await expect(page.locator(".object-title h2")).toHaveText("Person L7");
  state.frames.set("terrace-0", {
    ...current,
    id: "invalidated-epoch",
    timestamp_s: 27,
    tracks: [{ ...current.tracks[0], association: null }],
  });
  await expect(trackLabel(first)).toHaveText("Person · L7");
  state.frames.set("terrace-0", {
    ...current,
    id: "new-interval",
    timestamp_s: 28,
    tracks: [
      {
        ...current.tracks[0],
        association: {
          ...current.tracks[0].association!,
          global_id: "a9c39b31-9c55-5e86-80ea-6e078b30e3cd",
          confirmed_timestamp_s: 27,
          last_timestamp_s: 27,
        },
      },
    ],
  });
  await expect(trackLabel(first)).toHaveText("Person · Ga9c39b31");
  await expect(first.locator("polygon")).not.toHaveCSS("stroke", color);
  await expect(objectRow(page, "terrace-0").locator("strong")).toHaveText(
    "Person Ga9c39b31",
  );
  await expect(page.locator(".object-title h2")).toHaveText("Person Ga9c39b31");
  expect(state.errors).toEqual([]);
  expect(state.writes).toEqual([]);
});

test("linked-camera history distinguishes separate intervals for the same local track", async ({
  page,
}) => {
  const state = await fixture(page);
  const current = state.frames.get("terrace-0")!;
  const assignment = current.tracks[0].association!;
  await page.route("**/api/association/identities/*", (route) =>
    route.fulfill({
      json: {
        global_id: globalId,
        truncated: false,
        members: [
          {
            ...assignment,
            confirmed_timestamp_s: 1,
            last_timestamp_s: 2,
            ended_timestamp_s: 3,
            frame_id: "older-interval",
            seen: current.captured_at_unix_s - 8,
          },
          {
            ...assignment,
            ended_timestamp_s: null,
            frame_id: current.id,
            seen: current.captured_at_unix_s,
          },
        ],
      },
    }),
  );
  await track(page, "terrace-0", 7).click();
  const members = page
    .getByRole("list", { name: "Linked camera tracks", exact: true })
    .locator("li");
  await expect(members).toHaveCount(2);
  await expect(members.first().locator(".association-current")).toHaveCount(0);
  await expect(members.last().locator(".association-current")).toHaveText(
    "Selected",
  );
  expect(state.errors).toEqual([]);
  expect(state.writes).toEqual([]);
});
