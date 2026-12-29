import { expect, test, type Page } from "@playwright/test";
import { globalTrackColor } from "../src/trackColors";

const loadingGroup = "fixture-cal-loading";
const northGroup = "fixture-cal-north";
const globalId = "shared-identity-between-cameras";
const globalLabel = "Gshared-i";
const groundPath = "**/api/association/groups/*/ground-view";

type GroundStatus = "ready" | "stale" | "unavailable" | "uncalibrated";

/** Isolate map responses while retaining the real monitor camera fixture. */
async function groundFixture(page: Page) {
  const state = {
    status: "ready" as GroundStatus,
    epoch: 1,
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
                position: [6, 3],
                observed_at: now,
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
    .getByRole("status");
const showGroundView = (page: Page) =>
  page.getByRole("button", { name: "Bird’s-eye view", exact: true }).click();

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

test("a camera group has one ground marker per global identity, using the camera overlay color", async ({
  page,
}) => {
  const { state, picker } = await groundFixture(page);
  await picker.selectOption(`group:${loadingGroup}`);
  await expect(page.locator(".camera-card")).toHaveCount(2);
  expect(state.requests).toEqual([]);
  await showGroundView(page);
  await expect(groundMap(page)).toBeVisible();
  await expect(page.locator(".camera-card")).toHaveCount(0);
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
  await trackMarker(page).click();
  await expect(page.getByLabel("Selected global track")).toContainText(
    "Seen by loading-bay, west-lane",
  );
  await expect(
    page.getByRole("button", { name: "Bird’s-eye view", exact: true }),
  ).toHaveAttribute("aria-pressed", "true");
  await page.screenshot({
    path: "/tmp/boxmot-birds-eye-desktop.png",
    fullPage: true,
  });
  await page.getByRole("button", { name: "Camera feeds", exact: true }).click();
  await expect(groundMap(page)).toHaveCount(0);
  await expect(page.locator(".camera-card")).toHaveCount(2);
  expect(state.requests.every((groupId) => groupId === loadingGroup)).toBe(
    true,
  );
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
      page.getByRole("button", { name: "Bird’s-eye view", exact: true }),
    ).toHaveAttribute("aria-pressed", "true");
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
  await picker.selectOption(`group:${loadingGroup}`);
  await showGroundView(page);
  await expect(groundMap(page)).toBeVisible();
  await expect(trackMarker(page)).toBeVisible();
  expect(
    await trackMarker(page)
      .locator("text")
      .evaluate((element) => element.getBoundingClientRect().height),
  ).toBeGreaterThanOrEqual(10);
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= window.innerWidth,
    ),
  ).toBe(true);
  await page.screenshot({
    path: "/tmp/boxmot-birds-eye-mobile.png",
    fullPage: true,
  });
  expect(state.errors).toEqual([]);
});
