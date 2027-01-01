import { expect, test, type Page } from "@playwright/test";
import type { GroundView } from "../src/groundView";

const groupId = "fixture-cal-loading";
const otherGroupId = "fixture-cal-north";
const groupName = "Loading area";
const globalId = "shared-identity-between-cameras";

/** Use real camera cards with deterministic ground observations and no writes. */
async function fixture(page: Page, incidents = false) {
  const state = {
    status: "ready" as GroundView["status"],
    epoch: 1,
    position: [6, 3] as [number, number],
    extent: 12,
    running: true,
    observedAt: Date.now() / 1000,
    fail: false,
    requests: 0,
    errors: [] as string[],
  };
  page.on("pageerror", (error) => state.errors.push(error.message));
  await page.route("**/api/incidents/status", (route) =>
    route.fulfill({ json: { enabled: incidents } }),
  );
  await page.route("**/api/incidents/ground-zones?*", (route) =>
    route.fulfill({ json: { zones: [] } }),
  );
  await page.route("**/api/incidents/ground-analytics?*", (route) =>
    route.fulfill({ json: { analytics: null } }),
  );
  await page.route("**/api/camera-groups", (route) =>
    route.fulfill({
      json: {
        groups: [
          {
            id: groupId,
            name: groupName,
            camera_ids: ["loading-bay", "west-lane"],
          },
          {
            id: otherGroupId,
            name: "North entrance",
            camera_ids: ["north-gate"],
          },
        ].map((group) => ({
          ...group,
          mode: "overlapping",
          active_version: "calibration-1",
          status: "calibrated",
          invalidated_reason: null,
        })),
      },
    }),
  );
  await page.route("**/api/association/groups/*/ground-view", (route) => {
    state.requests += 1;
    if (state.fail)
      return route.fulfill({ status: 503, json: { error: "Unavailable" } });
    const now = Date.now() / 1000;
    if (state.running) state.observedAt = now;
    const currentGroup = new URL(route.request().url()).pathname.split("/")[4];
    const cameraIds =
      currentGroup === groupId ? ["loading-bay", "west-lane"] : ["north-gate"];
    return route.fulfill({
      json: {
        group_id: currentGroup,
        calibration_version: "calibration-1",
        calibration_epoch: state.epoch,
        generated_at: now,
        status: state.status,
        max_age_s: 2,
        cameras: cameraIds.map((camera_id) => ({
          camera_id,
          region: [
            [0, 0],
            [state.extent, 0],
            [state.extent, 6],
            [0, 6],
          ],
        })),
        tracks:
          state.status === "ready"
            ? [
                {
                  global_id: globalId,
                  position: state.position,
                  observed_at: state.observedAt,
                  camera_ids: cameraIds,
                },
                // A second camera's older copy must not create another hotspot.
                {
                  global_id: globalId,
                  position: [1, 1],
                  observed_at: state.observedAt - 0.1,
                  camera_ids: cameraIds.slice(-1),
                },
              ]
            : [],
      },
    });
  });
  await page.goto("/#live");
  const picker = page.getByRole("combobox", {
    name: "Camera group",
    exact: true,
  });
  await picker.selectOption(`group:${groupId}`);
  await page.getByRole("checkbox", { name: "Show map", exact: true }).check();
  await expect(map(page)).toBeVisible();
  return { state, picker };
}

const panel = (page: Page) =>
  page.getByRole("region", {
    name: `${groupName} bird’s-eye view`,
    exact: true,
  });
const map = (page: Page) =>
  page.getByRole("group", { name: "Bird’s-eye ground map", exact: true });
const toggle = (page: Page) =>
  page.getByRole("checkbox", {
    name: "Show heatmap in bird’s-eye view",
    exact: true,
  });
const cells = (page: Page) => map(page).locator(".ground-heatmap rect");
const marker = (page: Page) =>
  map(page).getByRole("button", {
    name: "Global track Gshared-i",
    exact: true,
  });
const freeze = (state: Awaited<ReturnType<typeof fixture>>["state"]) => {
  state.running = false;
  state.observedAt = Date.now() / 1000;
};

test("BEV heatmaps are optional, count global identities once, and preserve selection", async ({
  page,
}) => {
  const { state } = await fixture(page);
  await expect(toggle(page)).not.toBeChecked();
  await expect(map(page).locator(".ground-heatmap")).toHaveCount(0);
  await toggle(page).check();
  await expect(
    map(page).getByRole("img", {
      name: `${groupName} ground activity heatmap`,
      exact: true,
    }),
  ).toBeVisible();
  await expect(cells(page)).toHaveCount(1);
  await expect(panel(page)).toContainText("Observed activity · last 60s");
  await expect(panel(page)).toContainText("shared identities count once");
  await expect(cells(page).first()).toHaveCSS("pointer-events", "none");
  await panel(page).screenshot({ path: "/tmp/boxmot-bev-heatmap.png" });
  await marker(page).click();
  await expect(marker(page)).toHaveAttribute("aria-pressed", "true");
  await marker(page).focus();
  await marker(page).press("Enter");
  await expect(marker(page)).toHaveAttribute("aria-pressed", "false");
  state.position = [10, 3];
  await expect.poll(() => cells(page).count()).toBeGreaterThan(1);
  freeze(state);
  const before = state.requests;
  await expect.poll(() => state.requests).toBeGreaterThan(before + 2);
  const retained = await cells(page).evaluateAll((elements) =>
    elements.map((element) => element.outerHTML),
  );
  const repeated = state.requests;
  await expect.poll(() => state.requests).toBeGreaterThan(repeated + 2);
  expect(
    await cells(page).evaluateAll((elements) =>
      elements.map((element) => element.outerHTML),
    ),
  ).toEqual(retained);
  await toggle(page).uncheck();
  await expect(map(page).locator(".ground-heatmap")).toHaveCount(0);
  await toggle(page).check();
  await expect(cells(page)).toHaveCount(0);
  expect(state.errors).toEqual([]);
});

test("BEV heatmaps reset for calibration, coverage and group changes", async ({
  page,
}) => {
  const { state, picker } = await fixture(page);
  await toggle(page).check();
  await expect(cells(page)).toHaveCount(1);
  freeze(state);
  state.epoch += 1;
  await expect(cells(page)).toHaveCount(0);
  state.running = true;
  await expect(cells(page)).toHaveCount(1);
  freeze(state);
  state.extent = 24;
  await expect(cells(page)).toHaveCount(0);
  state.running = true;
  await expect(cells(page)).toHaveCount(1);
  freeze(state);
  await picker.selectOption(`group:${otherGroupId}`);
  // The toggle may be retained by React, but a different group never retains activity.
  if (!(await toggle(page).isChecked())) await toggle(page).check();
  await expect(map(page)).toBeVisible();
  await expect(
    map(page).getByRole("img", {
      name: "North entrance ground activity heatmap",
      exact: true,
    }),
  ).toHaveCount(1);
  await expect(cells(page)).toHaveCount(0);
  expect(state.errors).toEqual([]);
});

test("stale, unavailable and hidden BEV views discard heatmap activity before recovering", async ({
  page,
}) => {
  const { state } = await fixture(page);
  await toggle(page).check();
  await expect(cells(page)).toHaveCount(1);
  state.status = "stale";
  await expect(cells(page)).toHaveCount(0);
  freeze(state);
  state.status = "ready";
  await expect(marker(page)).toBeVisible();
  await expect(cells(page)).toHaveCount(0);
  state.running = true;
  await expect(cells(page)).toHaveCount(1);
  state.fail = true;
  await expect(cells(page)).toHaveCount(0);
  freeze(state);
  state.fail = false;
  await expect(marker(page)).toBeVisible();
  await expect(cells(page)).toHaveCount(0);
  state.running = true;
  await expect(cells(page)).toHaveCount(1);
  await page.evaluate(() => {
    Object.defineProperty(document, "hidden", {
      configurable: true,
      value: true,
    });
    document.dispatchEvent(new Event("visibilitychange"));
  });
  await expect(cells(page)).toHaveCount(0);
  freeze(state);
  await page.evaluate(() => {
    Reflect.deleteProperty(document, "hidden");
    document.dispatchEvent(new Event("visibilitychange"));
  });
  await expect(marker(page)).toBeVisible();
  await expect(cells(page)).toHaveCount(0);
  state.running = true;
  await expect(cells(page)).toHaveCount(1);
  expect(state.errors).toEqual([]);
});

test("the heatmap control fits mobile layouts and leaves rule drawing usable", async ({
  page,
}) => {
  await page.setViewportSize({ width: 390, height: 844 });
  const { state } = await fixture(page, true);
  await toggle(page).check();
  await map(page).scrollIntoViewIfNeeded();
  await expect(cells(page)).toHaveCount(1);
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(
    390,
  );
  await panel(page)
    .getByRole("button", { name: "Edit rules", exact: true })
    .click();
  await page.getByRole("button", { name: "New rule", exact: true }).click();
  await map(page).scrollIntoViewIfNeeded();
  await expect(cells(page)).toHaveCount(1);
  const cell = (await cells(page).first().boundingBox())!;
  await page.mouse.click(cell.x + cell.width / 2, cell.y + cell.height / 2);
  await expect(page.getByLabel("Point 1 X (m)", { exact: true })).toHaveCount(
    1,
  );
  await expect(page.getByLabel("Point 1 Y (m)", { exact: true })).toHaveCount(
    1,
  );
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(
    390,
  );
  expect(state.errors).toEqual([]);
});
