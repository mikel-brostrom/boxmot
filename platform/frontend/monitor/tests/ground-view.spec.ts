import { expect, test, type Page } from "@playwright/test";
import type { Frame } from "../src/domain";
import { globalTrackColor } from "../src/trackColors";

const loadingGroup = "fixture-cal-loading";
const northGroup = "fixture-cal-north";
const globalId = "shared-identity-between-cameras";
const globalLabel = "Gshared-i";
const groundPath = "**/api/association/groups/*/ground-view";

type GroundStatus = "ready" | "stale" | "unavailable" | "uncalibrated";

/** Isolate map responses while retaining the real monitor camera fixture. */
async function groundFixture(
  page: Page,
  linkedFeeds = false,
  feedEpoch: number | null = null,
) {
  await page.route("**/api/incidents/status", (route) =>
    route.fulfill({ json: { enabled: false } }),
  );
  const state = {
    status: "ready" as GroundStatus,
    epoch: 1,
    feedEpoch,
    position: [6, 3] as [number, number],
    observedAt: null as number | null,
    fail: false,
    requests: [] as string[],
    writes: [] as string[],
    errors: [] as string[],
  };
  page.on("pageerror", (error) => state.errors.push(error.message));
  page.on("request", (request) => {
    if (
      new URL(request.url()).pathname.startsWith("/api/") &&
      request.method() !== "GET"
    )
      state.writes.push(
        `${request.method()} ${new URL(request.url()).pathname}`,
      );
  });
  await page.route("**/api/camera-groups", (route) =>
    route.fulfill({
      json: {
        groups: [
          {
            id: loadingGroup,
            name: "Loading area",
            camera_ids: ["loading-bay", "west-lane"],
            mode: "overlapping",
            active_version: "loading-calibration-1",
            status: "calibrated",
            invalidated_reason: null,
          },
          {
            id: northGroup,
            name: "North entrance",
            camera_ids: ["north-gate"],
            mode: "overlapping",
            active_version: null,
            status: "uncalibrated",
            invalidated_reason: null,
          },
        ],
      },
    }),
  );
  const snapshot = (groupId = loadingGroup) => {
    const now = Date.now() / 1000;
    const status = groupId === northGroup ? "uncalibrated" : state.status;
    return {
      group_id: groupId,
      calibration_version:
        groupId === northGroup ? null : "loading-calibration-1",
      calibration_epoch: groupId === northGroup ? null : state.epoch,
      status,
      generated_at: now,
      max_age_s: 2,
      cameras:
        groupId === northGroup
          ? []
          : [
              {
                camera_id: "loading-bay",
                region: [
                  [0, 0],
                  [8, 0],
                  [8, 6],
                  [0, 6],
                ],
              },
              {
                camera_id: "west-lane",
                region: [
                  [4, 0],
                  [12, 0],
                  [12, 6],
                  [4, 6],
                ],
              },
            ],
      tracks:
        status === "ready"
          ? [
              {
                global_id: globalId,
                position: state.position,
                observed_at: state.observedAt ?? now,
                camera_ids: ["loading-bay", "west-lane"],
              },
            ]
          : [],
    };
  };
  await page.route(groundPath, async (route) => {
    const groupId = new URL(route.request().url()).pathname.split("/")[4];
    state.requests.push(groupId);
    if (state.fail)
      return route.fulfill({ status: 503, json: { error: "Unavailable" } });
    return route.fulfill({ json: snapshot(groupId) });
  });
  if (linkedFeeds) {
    const associate = (frame: Frame | null) => {
      if (!frame || !["loading-bay", "west-lane"].includes(frame.camera_id))
        return frame;
      return {
        ...frame,
        tracks: frame.tracks.map((track) => ({
          ...track,
          association: {
            camera_id: frame.camera_id,
            session_id: frame.session_id,
            generation: frame.generation,
            track_id: track.track_id,
            global_id: globalId,
            group_id: loadingGroup,
            calibration_version: "loading-calibration-1",
            calibration_epoch: state.feedEpoch ?? state.epoch,
            first_seen: frame.captured_at_unix_s - 10,
            last_seen: frame.captured_at_unix_s,
            confirmed_at: frame.captured_at_unix_s - 5,
            first_timestamp_s: 0,
            last_timestamp_s: frame.timestamp_s,
            confirmed_timestamp_s: 0,
            live_identity_confirmed: true,
          },
        })),
      };
    };
    await page.route("**/api/cameras/*/frame*", async (route) => {
      const response = await route.fetch();
      const json = await response.json();
      await route.fulfill({
        response,
        json: { ...json, frame: associate(json.frame) },
      });
    });
    await page.route("**/api/cameras/*/live*", async (route) => {
      const response = await route.fetch();
      if (!response.ok()) return route.fulfill({ response });
      const body = await response.body();
      const size = body.readUInt32BE();
      const metadata = Buffer.from(
        JSON.stringify(
          associate(JSON.parse(body.subarray(4, 4 + size).toString())),
        ),
      );
      const header = Buffer.alloc(4);
      header.writeUInt32BE(metadata.length);
      await route.fulfill({
        response,
        body: Buffer.concat([header, metadata, body.subarray(4 + size)]),
      });
    });
  }
  await page.goto("/#live");
  const picker = page.getByRole("combobox", {
    name: "Camera group",
    exact: true,
  });
  await expect(
    picker.getByRole("option", { name: "Loading area", exact: true }),
  ).toHaveCount(1);
  return { state, snapshot, picker };
}

const groundMap = (page: Page) =>
  page.getByRole("group", { name: "Bird’s-eye ground map", exact: true });
const trackMarker = (page: Page) =>
  groundMap(page).getByRole("button", {
    name: `Global track ${globalLabel}`,
    exact: true,
  });
const groundStatus = (page: Page) =>
  page
    .getByRole("region", { name: "Loading area bird’s-eye view", exact: true })
    .locator(".ground-view-status")
    .getByRole("status");
const showGroundView = (page: Page) =>
  page.getByRole("checkbox", { name: "Show map", exact: true }).check();
const trajectoriesToggle = (page: Page) =>
  page.getByRole("checkbox", {
    name: "Show trajectories in bird’s-eye view",
    exact: true,
  });
const groundTrajectory = (page: Page) =>
  groundMap(page).locator(".ground-trajectory");

async function expectMatchingTrajectoryControls(page: Page) {
  const cameraToggleSize = await page
    .getByRole("checkbox", {
      name: "Show trajectories for loading-bay",
      exact: true,
    })
    .evaluate((element) => ({
      width: getComputedStyle(element).width,
      height: getComputedStyle(element).height,
    }));
  await expect(trajectoriesToggle(page)).toHaveCSS(
    "width",
    cameraToggleSize.width,
  );
  await expect(trajectoriesToggle(page)).toHaveCSS(
    "height",
    cameraToggleSize.height,
  );
}

/** Publish a new observation without turning repeated polls into motion. */
function moveGroundTrack(
  state: Awaited<ReturnType<typeof groundFixture>>["state"],
  position: [number, number],
) {
  state.position = position;
  state.observedAt = Date.now() / 1000;
}

test("the all-camera bird’s-eye view lists groups and opens only the selected map", async ({
  page,
}) => {
  const { state, picker } = await groundFixture(page);
  await expect(picker).toHaveValue("all");
  await showGroundView(page);
  const groups = page.getByRole("region", {
    name: "Choose a ground-plane view",
    exact: true,
  });
  await expect(groups.getByRole("button")).toHaveCount(2);
  await expect(groundMap(page)).toHaveCount(0);
  expect(state.requests).toEqual([]);
  await groups.getByRole("button", { name: /^Loading area/ }).click();
  await expect(picker).toHaveValue(`group:${loadingGroup}`);
  await expect(trackMarker(page)).toBeVisible();
  await picker.selectOption("all");
  await expect(groups).toBeVisible();
  await expect(groundMap(page)).toHaveCount(0);
  expect(state.errors).toEqual([]);
});

test("a deployment without incidents keeps ground-rule controls and polling hidden", async ({
  page,
}) => {
  const ruleRequests: string[] = [];
  page.on("request", (request) => {
    const path = new URL(request.url()).pathname;
    if (
      [
        "/api/incidents/ground-zones",
        "/api/incidents/ground-analytics",
      ].includes(path)
    )
      ruleRequests.push(path);
  });
  const { state, picker } = await groundFixture(page);
  await picker.selectOption(`group:${loadingGroup}`);
  await showGroundView(page);
  await expect(trackMarker(page)).toBeVisible();
  const before = state.requests.length;
  await expect.poll(() => state.requests.length).toBeGreaterThan(before + 5);
  const panel = page.getByRole("region", {
    name: "Loading area bird’s-eye view",
    exact: true,
  });
  await expect(
    panel.getByRole("checkbox", {
      name: "Show rules in bird’s-eye view",
      exact: true,
    }),
  ).toHaveCount(0);
  await expect(
    panel.getByRole("button", { name: "Edit rules", exact: true }),
  ).toHaveCount(0);
  await expect(panel.locator(".camera-rule-status")).toHaveCount(0);
  await expect(trajectoriesToggle(page)).toBeVisible();
  expect(ruleRequests).toEqual([]);
  expect(state.errors).toEqual([]);
});

test("the group map shares identity, color and selection with both camera feeds", async ({
  page,
}) => {
  const { state, picker } = await groundFixture(page, true);
  await picker.selectOption(`group:${loadingGroup}`);
  await expect(page.locator(".camera-card")).toHaveCount(2);
  expect(state.requests).toEqual([]);
  await showGroundView(page);
  await expect(groundMap(page)).toBeVisible();
  await expect(page.locator(".camera-card")).toHaveCount(2);
  await expect(trackMarker(page)).toHaveCount(1);
  await expect(groundMap(page).getByRole("button")).toHaveCount(1);
  await expect(trackMarker(page).locator(".ground-track-dot")).toHaveAttribute(
    "fill",
    globalTrackColor(globalId),
  );
  await expect(
    page.getByText("loading-bay", { exact: true }).first(),
  ).toBeVisible();
  await expect(
    page.getByText("west-lane", { exact: true }).first(),
  ).toBeVisible();
  await test.step("Select a map marker", () => trackMarker(page).click());
  const feeds = ["loading-bay", "west-lane"].map((camera) =>
    page
      .getByRole("region", { name: camera, exact: true })
      .getByRole("button", {
        name: "Select Person track 42",
        exact: true,
      }),
  );
  const markerColor = await trackMarker(page)
    .locator(".ground-track-dot")
    .evaluate((element) => getComputedStyle(element).fill);
  for (const feed of feeds) {
    await expect(feed).toHaveAttribute("data-global-id", globalId);
    await expect(feed).toHaveAttribute("aria-pressed", "true");
    await expect(feed.locator("polygon")).toHaveCSS("stroke", markerColor);
  }
  await expect(page.getByLabel("Selected global track")).toContainText(
    "Seen by loading-bay, west-lane",
  );
  await expect(
    page.getByRole("checkbox", { name: "Show map", exact: true }),
  ).toBeChecked();
  await test.step("Clear the map selection", () => trackMarker(page).click());
  await expect(trackMarker(page)).toHaveAttribute("aria-pressed", "false");
  await test.step("Select the camera observation", () =>
    feeds[0].locator("polygon").click());
  await expect(trackMarker(page)).toHaveAttribute("aria-pressed", "true");
  await expect(feeds[1]).toHaveAttribute("aria-pressed", "true");
  await page.screenshot({
    path: "/tmp/boxmot-birds-eye-desktop.png",
    fullPage: true,
  });
  await page.getByRole("checkbox", { name: "Show map", exact: true }).uncheck();
  await expect(groundMap(page)).toHaveCount(0);
  await expect(page.locator(".camera-card")).toHaveCount(2);
  expect(state.requests.every((groupId) => groupId === loadingGroup)).toBe(
    true,
  );
  expect(state.writes).toEqual([]);
  expect(state.errors).toEqual([]);
});

test("camera columns and Show map are remembered without changing camera membership", async ({
  page,
}) => {
  await page.setViewportSize({ width: 2200, height: 1100 });
  const { state, picker } = await groundFixture(page);
  const columns = page.getByRole("combobox", {
    name: "Cameras per row",
    exact: true,
  });
  const showMap = page.getByRole("checkbox", { name: "Show map", exact: true });
  await expect(columns).toHaveValue("auto");
  await expect(showMap).not.toBeChecked();
  await expect(page.locator(".camera-card")).toHaveCount(4);
  for (const count of [1, 2, 3, 4]) {
    await columns.selectOption(String(count));
    await expect
      .poll(() =>
        page
          .locator(".camera-grid")
          .evaluate(
            (grid) =>
              getComputedStyle(grid).gridTemplateColumns.split(" ").length,
          ),
      )
      .toBe(count);
    await expect(page.locator(".camera-card")).toHaveCount(4);
  }
  await columns.selectOption("3");
  await picker.selectOption(`group:${loadingGroup}`);
  await showGroundView(page);
  await expect(trackMarker(page)).toBeVisible();
  await page.reload();
  await expect(columns).toHaveValue("3");
  await expect(showMap).toBeChecked();
  await picker.selectOption(`group:${loadingGroup}`);
  await expect(trackMarker(page)).toBeVisible();
  await showMap.uncheck();
  await columns.selectOption("auto");
  await page.reload();
  await expect(columns).toHaveValue("auto");
  await expect(showMap).not.toBeChecked();
  expect(state.writes).toEqual([]);
  expect(state.errors).toEqual([]);
});

test("expanding the map keeps the feeds mounted and restores the combined layout", async ({
  page,
}) => {
  const { state, picker } = await groundFixture(page);
  await picker.selectOption(`group:${loadingGroup}`);
  await showGroundView(page);
  await expect(trackMarker(page)).toBeVisible();
  const mapPanel = page.locator(".live-camera-map");
  const feeds = page.locator(".live-camera-feeds");
  const original = await mapPanel.boundingBox();
  const originalFeeds = await feeds.boundingBox();
  expect(original!.x).toBeGreaterThan(originalFeeds!.x);
  expect(original!.y).toBeCloseTo(originalFeeds!.y, 0);
  await page
    .locator(".camera-card")
    .first()
    .evaluate((element) =>
      element.setAttribute("data-mounted-fixture", "kept"),
    );
  await page.getByRole("button", { name: "Expand map", exact: true }).click();
  await expect(page.locator('[data-mounted-fixture="kept"]')).toHaveCount(1);
  await expect(page.locator(".camera-card")).toHaveCount(2);
  await expect
    .poll(async () => (await mapPanel.boundingBox())!.width)
    .toBeGreaterThan(original!.width);
  await page.getByRole("button", { name: "Collapse map", exact: true }).click();
  await expect
    .poll(async () =>
      Math.abs((await mapPanel.boundingBox())!.width - original!.width),
    )
    .toBeLessThan(2);
  await expect(page.locator('[data-mounted-fixture="kept"]')).toHaveCount(1);
  expect(state.writes).toEqual([]);
  expect(state.errors).toEqual([]);
});

test("an uncalibrated group offers calibration without showing another group's positions", async ({
  page,
}) => {
  const { state, picker } = await groundFixture(page);
  await picker.selectOption(`group:${loadingGroup}`);
  await showGroundView(page);
  await expect(trackMarker(page)).toBeVisible();
  await picker.selectOption(`group:${northGroup}`);
  await expect(trackMarker(page)).toHaveCount(0);
  await expect(
    page.getByText(
      "Calibrate this group to place tracks on a shared ground plane.",
      { exact: true },
    ),
  ).toBeVisible();
  await page
    .getByRole("button", { name: "Open calibration", exact: true })
    .click();
  await expect(
    page.getByRole("combobox", { name: "Camera group", exact: true }),
  ).toHaveValue(northGroup);
  await expect(
    page.getByRole("region", { name: "Calibrate north-gate", exact: true }),
  ).toBeVisible();
  expect(state.writes).toEqual([]);
  expect(state.errors).toEqual([]);
});

test("a delayed response from the previous group cannot restore its global tracks", async ({
  page,
}) => {
  const { state, snapshot, picker } = await groundFixture(page);
  await picker.selectOption(`group:${loadingGroup}`);
  await showGroundView(page);
  await expect(trackMarker(page)).toBeVisible();
  let release = () => {};
  let entered = () => {};
  const held = new Promise<void>((resolve) => {
    release = resolve;
  });
  const intercepted = new Promise<void>((resolve) => {
    entered = resolve;
  });
  await page.route(
    `**/api/association/groups/${loadingGroup}/ground-view`,
    async (route) => {
      entered();
      await held;
      await route.fulfill({ json: snapshot() }).catch(() => {});
    },
  );
  try {
    await intercepted;
    await picker.selectOption(`group:${northGroup}`);
    await expect(
      page.getByText(
        "Calibrate this group to place tracks on a shared ground plane.",
        { exact: true },
      ),
    ).toBeVisible();
    release();
    await expect(trackMarker(page)).toHaveCount(0);
    await expect(
      page.getByRole("checkbox", { name: "Show map", exact: true }),
    ).toBeChecked();
    expect(state.errors).toEqual([]);
  } finally {
    release();
  }
});

test("stale and unavailable ground updates remove people and recover on the next fresh response", async ({
  page,
}) => {
  const { state, picker } = await groundFixture(page);
  await picker.selectOption(`group:${loadingGroup}`);
  await showGroundView(page);
  await expect(trackMarker(page)).toBeVisible();
  state.status = "stale";
  await expect(trackMarker(page)).toHaveCount(0);
  await expect(groundStatus(page)).toHaveText(
    "Updates paused · positions hidden",
  );
  state.status = "ready";
  await expect(trackMarker(page)).toBeVisible();
  state.fail = true;
  await expect(trackMarker(page)).toHaveCount(0, { timeout: 5000 });
  await expect(groundStatus(page)).toHaveText("Ground view unavailable");
  state.fail = false;
  await expect(trackMarker(page)).toBeVisible();
  expect(state.errors).toEqual([]);
});

test("a calibration epoch change clears the selected identity while refreshing the map", async ({
  page,
}) => {
  const { state, picker } = await groundFixture(page);
  await picker.selectOption(`group:${loadingGroup}`);
  await showGroundView(page);
  await trackMarker(page).click();
  await expect(page.getByLabel("Selected global track")).toBeVisible();
  state.epoch += 1;
  await expect(page.getByLabel("Selected global track")).toHaveCount(0);
  await expect(trackMarker(page)).toBeVisible();
  await expect(trackMarker(page)).toHaveAttribute("aria-pressed", "false");
  expect(state.errors).toEqual([]);
});

test("positions expire while the next ground update is still loading", async ({
  page,
}) => {
  const { state, picker } = await groundFixture(page);
  await picker.selectOption(`group:${loadingGroup}`);
  await showGroundView(page);
  await expect(trackMarker(page)).toBeVisible();
  let release = () => {};
  const held = new Promise<void>((resolve) => {
    release = resolve;
  });
  await page.route(groundPath, async (route) => {
    await held;
    await route.abort().catch(() => {});
  });
  try {
    await expect(trackMarker(page)).toHaveCount(0, { timeout: 5000 });
    expect(state.errors).toEqual([]);
  } finally {
    release();
  }
});

test("the group map and view controls fit a mobile viewport", async ({
  page,
}) => {
  await page.setViewportSize({ width: 390, height: 844 });
  const { state, picker } = await groundFixture(page);
  moveGroundTrack(state, [6, 3]);
  await picker.selectOption(`group:${loadingGroup}`);
  await page
    .getByRole("combobox", { name: "Cameras per row", exact: true })
    .selectOption("4");
  await showGroundView(page);
  await expect(groundMap(page)).toBeVisible();
  await expect(trackMarker(page)).toBeVisible();
  await trajectoriesToggle(page).check();
  const before = state.requests.length;
  await expect.poll(() => state.requests.length).toBeGreaterThan(before);
  moveGroundTrack(state, [8, 4]);
  await expect(groundTrajectory(page)).toHaveCount(1);
  await expectMatchingTrajectoryControls(page);
  await expect(page.locator(".ground-trajectories-toggle")).toHaveCSS(
    "flex-direction",
    "row",
  );
  await expect(page.locator(".camera-card")).toHaveCount(2);
  const feeds = await page.locator(".live-camera-feeds").boundingBox();
  const map = await page.locator(".live-camera-map").boundingBox();
  expect(map!.y).toBeGreaterThanOrEqual(feeds!.y + feeds!.height);
  expect(
    await page
      .locator(".camera-grid")
      .evaluate(
        (grid) => getComputedStyle(grid).gridTemplateColumns.split(" ").length,
      ),
  ).toBe(1);
  expect(
    await trackMarker(page)
      .locator("text")
      .evaluate((element) => element.getBoundingClientRect().height),
  ).toBeGreaterThanOrEqual(10);
  const overflow = await page.evaluate(() =>
    Array.from(document.querySelectorAll("body *"))
      .map((element) => ({
        tag: element.tagName,
        className: element.getAttribute("class"),
        right: element.getBoundingClientRect().right,
      }))
      .filter((element) => element.right > window.innerWidth + 1),
  );
  await page.screenshot({
    path: "/tmp/boxmot-birds-eye-mobile.png",
    fullPage: true,
  });
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= window.innerWidth,
    ),
    JSON.stringify(overflow),
  ).toBe(true);
  expect(state.errors).toEqual([]);
});

test("sampled camera history pauses the live map until returning to live", async ({
  page,
}) => {
  const { state, picker } = await groundFixture(page);
  await picker.selectOption(`group:${loadingGroup}`);
  await showGroundView(page);
  await expect(trackMarker(page)).toBeVisible();
  const slider = page.getByRole("slider", {
    name: "Playback time",
    exact: true,
  });
  await expect(slider).toBeEnabled();
  const latest = Number(await slider.getAttribute("max"));
  await slider.fill(String(latest - 1));
  await expect(groundMap(page)).toHaveCount(0);
  await expect(
    page.getByRole("heading", { name: "Live map paused", exact: true }),
  ).toBeVisible();
  await expect(page.locator(".camera-card")).toHaveCount(2);
  await page
    .getByRole("button", { name: "Return to live", exact: true })
    .click();
  await expect(trackMarker(page)).toBeVisible();
  await expect(
    page.getByRole("heading", { name: "Live map paused", exact: true }),
  ).toHaveCount(0);
  expect(state.writes).toEqual([]);
  expect(state.errors).toEqual([]);
});

test("a lagging map epoch cannot clear a newer camera selection", async ({
  page,
}) => {
  const { state, picker } = await groundFixture(page, true, 2);
  await picker.selectOption(`group:${loadingGroup}`);
  await showGroundView(page);
  await expect(trackMarker(page)).toBeVisible();
  const feed = page
    .getByRole("region", { name: "loading-bay", exact: true })
    .getByRole("button", { name: "Select Person track 42", exact: true });
  await expect(feed).toHaveAttribute("data-global-id", globalId);
  await feed.locator("polygon").click();
  await expect(feed).toHaveAttribute("aria-pressed", "true");
  await expect(trackMarker(page)).toHaveAttribute("aria-pressed", "false");
  const before = state.requests.length;
  await expect.poll(() => state.requests.length).toBeGreaterThan(before + 1);
  await expect(feed).toHaveAttribute("aria-pressed", "true");
  state.epoch = 2;
  await expect(trackMarker(page)).toHaveAttribute("aria-pressed", "true");
  expect(state.writes).toEqual([]);
  expect(state.errors).toEqual([]);
});

test("BEV trajectories are optional, share track colors and preserve marker selection", async ({
  page,
}) => {
  const { state, picker } = await groundFixture(page, true);
  moveGroundTrack(state, [6, 3]);
  await picker.selectOption(`group:${loadingGroup}`);
  await showGroundView(page);
  await expect(trackMarker(page)).toBeVisible();
  await expect(trajectoriesToggle(page)).not.toBeChecked();
  await expectMatchingTrajectoryControls(page);
  await expect(page.locator(".ground-trajectories-toggle")).toHaveCSS(
    "flex-direction",
    "row",
  );
  await expect(groundTrajectory(page)).toHaveCount(0);
  await trajectoriesToggle(page).check();
  const before = state.requests.length;
  await expect.poll(() => state.requests.length).toBeGreaterThan(before);
  moveGroundTrack(state, [7, 3.5]);
  await expect(groundTrajectory(page)).toHaveCount(1);
  await expect(groundTrajectory(page)).toHaveAttribute(
    "aria-label",
    `Trajectory for global track ${globalLabel}`,
  );
  await expect(groundTrajectory(page)).toHaveAttribute(
    "stroke",
    globalTrackColor(globalId),
  );
  await expect(groundTrajectory(page)).toHaveCSS("pointer-events", "none");
  await page.screenshot({
    path: "/tmp/boxmot-bev-trajectories-desktop.png",
    fullPage: true,
  });
  await trackMarker(page).click();
  await expect(trackMarker(page)).toHaveAttribute("aria-pressed", "true");
  for (const camera of ["loading-bay", "west-lane"]) {
    await expect(
      page
        .getByRole("region", { name: camera, exact: true })
        .getByRole("button", { name: "Select Person track 42", exact: true }),
    ).toHaveAttribute("aria-pressed", "true");
  }
  await trajectoriesToggle(page).uncheck();
  await expect(groundTrajectory(page)).toHaveCount(0);
  await expect(trackMarker(page)).toBeVisible();
  await trajectoriesToggle(page).check();
  await expect
    .poll(() =>
      page.evaluate(() => localStorage.getItem("boxmot.ground-trajectories")),
    )
    .toBe("true");
  await page.getByRole("checkbox", { name: "Show map", exact: true }).uncheck();
  moveGroundTrack(state, [8, 4]);
  await showGroundView(page);
  await expect(trackMarker(page)).toBeVisible();
  await expect(trajectoriesToggle(page)).toBeChecked();
  await expect(groundTrajectory(page)).toHaveCount(0);
  moveGroundTrack(state, [8.5, 4]);
  await expect(groundTrajectory(page)).toHaveCount(1);
  moveGroundTrack(state, [9, 4]);
  await page.reload();
  await picker.selectOption(`group:${loadingGroup}`);
  await expect(trackMarker(page)).toBeVisible();
  await expect(trajectoriesToggle(page)).toBeChecked();
  await expect(groundTrajectory(page)).toHaveCount(0);
  expect(state.writes).toEqual([]);
  expect(state.errors).toEqual([]);
});

test("BEV trajectories deduplicate observations and reset with the calibration or camera group", async ({
  page,
}) => {
  const { state, picker } = await groundFixture(page);
  moveGroundTrack(state, [6, 3]);
  await picker.selectOption(`group:${loadingGroup}`);
  await showGroundView(page);
  await expect(trackMarker(page)).toBeVisible();
  await trajectoriesToggle(page).check();
  const enabledAt = state.requests.length;
  await expect.poll(() => state.requests.length).toBeGreaterThan(enabledAt);
  moveGroundTrack(state, [7, 4]);
  await expect(groundTrajectory(page)).toHaveCount(1);
  const points = await groundTrajectory(page).getAttribute("points");
  expect(points!.trim().split(/\s+/)).toHaveLength(2);
  const before = state.requests.length;
  await expect.poll(() => state.requests.length).toBeGreaterThan(before + 1);
  await expect(groundTrajectory(page)).toHaveAttribute("points", points!);
  state.epoch += 1;
  moveGroundTrack(state, [8, 4]);
  await expect(groundTrajectory(page)).toHaveCount(0);
  await expect(trackMarker(page)).toBeVisible();
  moveGroundTrack(state, [9, 4]);
  await expect(groundTrajectory(page)).toHaveCount(1);
  await expect(groundTrajectory(page)).not.toHaveAttribute("points", points!);
  await picker.selectOption(`group:${northGroup}`);
  await expect(groundTrajectory(page)).toHaveCount(0);
  moveGroundTrack(state, [10, 4]);
  await picker.selectOption(`group:${loadingGroup}`);
  await expect(trackMarker(page)).toBeVisible();
  await expect(trajectoriesToggle(page)).toBeChecked();
  await expect(groundTrajectory(page)).toHaveCount(0);
  expect(state.errors).toEqual([]);
});

test("BEV trajectories clear across stale data, request errors and hidden tabs", async ({
  page,
}) => {
  const { state, picker } = await groundFixture(page);
  moveGroundTrack(state, [6, 3]);
  await picker.selectOption(`group:${loadingGroup}`);
  await showGroundView(page);
  await expect(trackMarker(page)).toBeVisible();
  await trajectoriesToggle(page).check();
  const before = state.requests.length;
  await expect.poll(() => state.requests.length).toBeGreaterThan(before);
  moveGroundTrack(state, [7, 4]);
  await expect(groundTrajectory(page)).toHaveCount(1);
  state.status = "stale";
  await expect(trackMarker(page)).toHaveCount(0);
  await expect(groundTrajectory(page)).toHaveCount(0);
  state.status = "ready";
  moveGroundTrack(state, [8, 4]);
  await expect(trackMarker(page)).toBeVisible();
  await expect(groundTrajectory(page)).toHaveCount(0);
  moveGroundTrack(state, [9, 4]);
  await expect(groundTrajectory(page)).toHaveCount(1);
  state.fail = true;
  await expect(groundStatus(page)).toHaveText("Ground view unavailable");
  await expect(groundTrajectory(page)).toHaveCount(0);
  state.fail = false;
  moveGroundTrack(state, [10, 4]);
  await expect(trackMarker(page)).toBeVisible();
  await expect(groundTrajectory(page)).toHaveCount(0);
  moveGroundTrack(state, [11, 4]);
  await expect(groundTrajectory(page)).toHaveCount(1);
  await page.evaluate(() => {
    Object.defineProperty(document, "hidden", {
      configurable: true,
      value: true,
    });
    document.dispatchEvent(new Event("visibilitychange"));
  });
  await expect(trackMarker(page)).toHaveCount(0);
  await expect(groundTrajectory(page)).toHaveCount(0);
  moveGroundTrack(state, [10, 5]);
  await page.evaluate(() => {
    Reflect.deleteProperty(document, "hidden");
    document.dispatchEvent(new Event("visibilitychange"));
  });
  await expect(trackMarker(page)).toBeVisible();
  await expect(groundTrajectory(page)).toHaveCount(0);
  moveGroundTrack(state, [9, 5]);
  await expect(groundTrajectory(page)).toHaveCount(1);
  expect(state.errors).toEqual([]);
});
