import { expect, test, type Page } from "@playwright/test";
import type { GroundRule } from "../src/groundRules";
import type { GroundView } from "../src/groundView";

const groupId = "fixture-cal-association";
const groupName = "Synthetic linked cameras";
const zonesPath = `/api/incidents/ground-zones?group=${groupId}`;

/** Use real PostgreSQL rule APIs; only live positions come from a deterministic feed. */
async function fixture(page: Page) {
  const status = await page.request.get("/api/incidents/status");
  expect((await status.json()).enabled).toBe(true);
  const response = await page.request.get(
    `/api/association/groups/${groupId}/ground-view`,
  );
  expect(response.ok()).toBe(true);
  const initial: GroundView = await response.json();
  const state = {
    epoch: initial.calibration_epoch!,
    status: "ready" as GroundView["status"],
    errors: [] as string[],
  };
  page.on("pageerror", (error) => state.errors.push(error.message));
  const saved = await page.request.get(zonesPath);
  expect(saved.ok()).toBe(true);
  for (const zone of (await saved.json()).zones) {
    const deleted = await page.request.post(
      `/api/incidents/ground-zones/${zone.id}/delete`,
      { data: { group_id: groupId, revision: zone.revision } },
    );
    expect(deleted.ok()).toBe(true);
  }
  await page.route(
    `**/api/association/groups/${groupId}/ground-view`,
    (route) => {
      const now = Date.now() / 1000;
      return route.fulfill({
        json: {
          ...initial,
          status: state.status,
          calibration_epoch: state.epoch,
          generated_at: now,
          tracks:
            state.status === "ready"
              ? [
                  {
                    global_id: "fixture-global-person-1",
                    position: [2, 2],
                    observed_at: now,
                    camera_ids: ["north-gate", "loading-bay"],
                  },
                ]
              : [],
        },
      });
    },
  );
  await page.goto("/#live");
  const picker = page.getByRole("combobox", {
    name: "Camera group",
    exact: true,
  });
  await expect(
    picker.getByRole("option", { name: groupName, exact: true }),
  ).toHaveCount(1);
  await picker.selectOption(`group:${groupId}`);
  await page.getByRole("checkbox", { name: "Show map", exact: true }).check();
  await expect(map(page)).toBeVisible();
  return { state, initial, picker };
}

const panel = (page: Page) =>
  page.getByRole("region", {
    name: `${groupName} bird’s-eye view`,
    exact: true,
  });
const map = (page: Page) =>
  panel(page).getByRole("group", {
    name: "Bird’s-eye ground map",
    exact: true,
  });
const rules = (page: Page) =>
  page.getByRole("region", { name: "Ground-plane rules", exact: true });
const rule = (page: Page, name: string) =>
  rules(page).getByLabel(`${name} rule`, { exact: true });
const rulesToggle = (page: Page) =>
  panel(page).getByRole("checkbox", {
    name: "Show rules in bird’s-eye view",
    exact: true,
  });

async function openEditor(page: Page) {
  await panel(page)
    .getByRole("button", { name: "Edit rules", exact: true })
    .click();
  await expect(rules(page)).toBeVisible();
}

async function newRule(page: Page, name: string, type = "region_count") {
  await rules(page)
    .getByRole("button", { name: "New rule", exact: true })
    .click();
  await page
    .getByRole("combobox", { name: "Rule type", exact: true })
    .selectOption(type);
  await page.getByLabel("Rule name", { exact: true }).fill(name);
}

async function points(page: Page, values: [number, number][]) {
  for (const [index, [x, y]] of values.entries()) {
    await page.getByRole("button", { name: "Add point", exact: true }).click();
    await page
      .getByLabel(`Point ${index + 1} X (m)`, { exact: true })
      .fill(String(x));
    await page
      .getByLabel(`Point ${index + 1} Y (m)`, { exact: true })
      .fill(String(y));
  }
}

async function savedZones(page: Page) {
  const response = await page.request.get(zonesPath);
  expect(response.ok()).toBe(true);
  return (await response.json()).zones as GroundRule[];
}

test("metric ground rules persist across reloads, edit, visibility changes and deletion", async ({
  page,
}) => {
  const { state, initial, picker } = await fixture(page);
  await openEditor(page);
  await newRule(page, "Shared loading floor");
  const polygon: [number, number][] = [
    [-0.5, 0.25],
    [5.5, 0.25],
    [5.5, 3.75],
    [-0.5, 3.75],
  ];
  await points(page, polygon);
  await page.getByRole("button", { name: "Save rule", exact: true }).click();
  await expect(rule(page, "Shared loading floor")).toBeVisible();
  let saved = (await savedZones(page))[0];
  expect(saved).toMatchObject({
    group_id: groupId,
    calibration_version: initial.calibration_version,
    calibration_epoch: initial.calibration_epoch,
    coordinate_space: "ground_m",
    polygon,
    type: "region_count",
    enabled: true,
  });
  expect(saved).not.toHaveProperty("camera_id");
  const id = saved.id;
  const firstRevision = saved.revision;
  await expect(panel(page).locator(".ground-rule")).toHaveCount(1);
  await rulesToggle(page).uncheck();
  await expect(panel(page).locator(".ground-rule")).toHaveCount(0);
  expect((await savedZones(page))[0].enabled).toBe(true);
  await rulesToggle(page).check();
  await expect(panel(page).locator(".ground-rule")).toHaveCount(1);
  await page.reload();
  await picker.selectOption(`group:${groupId}`);
  await expect(map(page)).toBeVisible();
  await openEditor(page);
  await expect(rule(page, "Shared loading floor")).toBeVisible();
  await rule(page, "Shared loading floor")
    .getByRole("button", { name: "Edit Shared loading floor", exact: true })
    .click();
  await expect(page.getByLabel("Point 1 X (m)")).toHaveValue("-0.5");
  await page.getByLabel("Rule name", { exact: true }).fill("Shared floor");
  await page.getByRole("button", { name: "Save rule", exact: true }).click();
  await expect(rule(page, "Shared floor")).toBeVisible();
  saved = (await savedZones(page))[0];
  expect(saved.id).toBe(id);
  expect(saved.revision).toBeGreaterThan(firstRevision);
  await rule(page, "Shared floor")
    .getByRole("button", { name: "Disable Shared floor", exact: true })
    .click();
  await expect(
    rule(page, "Shared floor").getByRole("button", {
      name: "Enable Shared floor",
      exact: true,
    }),
  ).toBeVisible();
  expect((await savedZones(page))[0].enabled).toBe(false);
  await expect(panel(page).locator(".ground-rule")).toHaveCount(0);
  await rule(page, "Shared floor")
    .getByRole("button", { name: "Enable Shared floor", exact: true })
    .click();
  await expect(panel(page).locator(".ground-rule")).toHaveCount(1);
  await rule(page, "Shared floor")
    .getByRole("button", { name: "Delete Shared floor", exact: true })
    .click();
  await expect(rule(page, "Shared floor")).toHaveCount(0);
  expect(await savedZones(page)).toEqual([]);
  expect(state.errors).toEqual([]);
});

for (const type of [
  "dwell",
  "region_entry",
  "region_exit",
  "occupancy",
  "line_crossing",
] as const) {
  test(`ground ${type} rules save the selected behavior in the group database`, async ({
    page,
  }) => {
    const { state } = await fixture(page);
    await openEditor(page);
    await newRule(page, `Shared ${type}`, type);
    const polygon: [number, number][] =
      type === "line_crossing"
        ? [
            [1.25, 0.5],
            [1.25, 3.5],
          ]
        : [
            [0.5, 0.5],
            [6.5, 0.5],
            [6.5, 3.5],
            [0.5, 3.5],
          ];
    await points(page, polygon);
    if (type === "dwell")
      await page.getByLabel("Dwell time (seconds)", { exact: true }).fill("12");
    if (type === "occupancy") {
      await page.getByLabel("Hold time (seconds)", { exact: true }).fill("5");
      await page
        .getByLabel("Occupancy threshold (people)", { exact: true })
        .fill("3");
    }
    if (type === "line_crossing") {
      await page
        .getByRole("combobox", { name: "Crossing direction", exact: true })
        .selectOption("a_to_b");
      await expect(
        page.getByRole("button", { name: "Add point", exact: true }),
      ).toBeDisabled();
    }
    await page.getByRole("button", { name: "Save rule", exact: true }).click();
    await expect(rule(page, `Shared ${type}`)).toBeVisible();
    const saved = (await savedZones(page))[0];
    expect(saved).toMatchObject({ group_id: groupId, type, polygon });
    if (type === "dwell") expect(saved.dwell_seconds).toBe(12);
    if (type === "occupancy")
      expect(saved).toMatchObject({ dwell_seconds: 5, count_threshold: 3 });
    if (type === "line_crossing") expect(saved.direction).toBe("a_to_b");
    expect(state.errors).toEqual([]);
  });
}

test("a calibration change hides old geometry and requires a newly drawn rule", async ({
  page,
}) => {
  const { state } = await fixture(page);
  await openEditor(page);
  await newRule(page, "Old floor");
  await points(page, [
    [1, 1],
    [4, 1],
    [4, 3],
    [1, 3],
  ]);
  await page.getByRole("button", { name: "Save rule", exact: true }).click();
  // The draft also has .ground-rule; wait for the persisted overlay to replace it.
  await expect(
    panel(page).getByLabel("Old floor ground-plane rule", { exact: true }),
  ).toHaveCount(1);
  const firstRevision = (await savedZones(page))[0].revision;
  state.epoch += 1;
  await expect(panel(page).locator(".ground-rule")).toHaveCount(0);
  await openEditor(page);
  await rule(page, "Old floor")
    .getByRole("button", { name: "Edit Old floor", exact: true })
    .click();
  await expect(
    page.getByText(/Calibration changed\. Redraw this rule/),
  ).toBeVisible();
  await expect(page.getByLabel("Point 1 X (m)")).toHaveCount(0);
  await expect(
    page.getByRole("button", { name: "Save rule", exact: true }),
  ).toBeDisabled();
  const saved = (await savedZones(page))[0];
  expect(saved.calibration_epoch).toBe(state.epoch - 1);
  expect(saved.revision).toBe(firstRevision);
  expect(state.errors).toEqual([]);
});

test("map and camera overlay controls share a compact row below their images on mobile", async ({
  page,
}) => {
  await page.setViewportSize({ width: 390, height: 844 });
  const { state } = await fixture(page);
  const mapBounds = (await map(page).boundingBox())!;
  for (const control of [
    rulesToggle(page),
    panel(page).getByRole("checkbox", {
      name: "Show trajectories in bird’s-eye view",
      exact: true,
    }),
    panel(page).getByRole("button", { name: "Edit rules", exact: true }),
  ]) {
    const bounds = (await control.boundingBox())!;
    expect(bounds.y).toBeGreaterThanOrEqual(mapBounds.y + mapBounds.height);
  }
  const camera = page.getByRole("region", { name: "north-gate", exact: true });
  const cameraImage = (await camera.locator(".camera-image").boundingBox())!;
  const cameraToggle = camera.getByRole("checkbox", {
    name: "Show trajectories for north-gate",
    exact: true,
  });
  expect((await cameraToggle.boundingBox())!.y).toBeGreaterThanOrEqual(
    cameraImage.y + cameraImage.height,
  );
  await openEditor(page);
  await newRule(page, "Mobile floor");
  await points(page, [
    [1, 1],
    [4, 1],
    [4, 3],
    [1, 3],
  ]);
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(
    390,
  );
  const enabled = await rules(page)
    .getByRole("checkbox", { name: "Enabled", exact: true })
    .boundingBox();
  expect(enabled!.width).toBeLessThanOrEqual(18);
  expect(enabled!.height).toBeLessThanOrEqual(18);
  await page.screenshot({
    path: "/tmp/boxmot-ground-rules-mobile.png",
    fullPage: true,
  });
  expect(state.errors).toEqual([]);
});

test("drawing on the map converts pixels to metres and supports undo and clear", async ({
  page,
}) => {
  const { state } = await fixture(page);
  await openEditor(page);
  await newRule(page, "Drawn floor");
  const bounds = (await map(page).boundingBox())!;
  for (const [x, y] of [
    [0.35, 0.3],
    [0.65, 0.3],
    [0.65, 0.7],
    [0.35, 0.7],
  ]) {
    await map(page).click({
      position: { x: bounds.width * x, y: bounds.height * y },
    });
  }
  const firstX = Number(await page.getByLabel("Point 1 X (m)").inputValue());
  const firstY = Number(await page.getByLabel("Point 1 Y (m)").inputValue());
  const thirdX = Number(await page.getByLabel("Point 3 X (m)").inputValue());
  const thirdY = Number(await page.getByLabel("Point 3 Y (m)").inputValue());
  expect(thirdX).toBeGreaterThan(firstX);
  expect(firstY).toBeGreaterThan(thirdY);
  expect(thirdX - firstX).toBeGreaterThan(1);
  await page.getByRole("button", { name: "Undo point", exact: true }).click();
  await expect(page.getByLabel("Point 4 X (m)")).toHaveCount(0);
  await expect(
    page.getByRole("button", { name: "Save rule", exact: true }),
  ).toBeEnabled();
  await page
    .getByRole("button", { name: "Clear drawing", exact: true })
    .click();
  await expect(page.getByLabel("Point 1 X (m)")).toHaveCount(0);
  await expect(
    page.getByRole("button", { name: "Save rule", exact: true }),
  ).toBeDisabled();
  expect(await savedZones(page)).toEqual([]);
  expect(state.errors).toEqual([]);
});

test("a concurrent rule edit preserves the saved revision and reports the conflict", async ({
  page,
}) => {
  const { state } = await fixture(page);
  await openEditor(page);
  await newRule(page, "Original floor");
  await points(page, [
    [1, 1],
    [4, 1],
    [4, 3],
    [1, 3],
  ]);
  await page.getByRole("button", { name: "Save rule", exact: true }).click();
  await rule(page, "Original floor")
    .getByRole("button", { name: "Edit Original floor", exact: true })
    .click();
  const original = (await savedZones(page))[0];
  const updated = await page.request.post("/api/incidents/ground-zones", {
    data: {
      id: original.id,
      group_id: original.group_id,
      calibration_version: original.calibration_version,
      calibration_epoch: original.calibration_epoch,
      revision: original.revision,
      type: original.type,
      polygon: original.polygon,
      class_ids: original.class_ids,
      dwell_seconds: original.dwell_seconds,
      enabled: original.enabled,
      notification_sound: original.notification_sound,
      name: "Another operator's floor",
    },
  });
  expect(updated.ok()).toBe(true);
  const updatedRevision = (await updated.json()).zone.revision;
  await page.getByLabel("Rule name", { exact: true }).fill("Unsaved floor");
  const rejected = page.waitForResponse(
    (response) =>
      response.url().endsWith("/api/incidents/ground-zones") &&
      response.request().method() === "POST",
  );
  await page.getByRole("button", { name: "Save rule", exact: true }).click();
  expect((await rejected).status()).toBe(409);
  await expect(rules(page).getByRole("alert")).toBeVisible();
  await expect(page.getByLabel("Rule name", { exact: true })).toHaveValue(
    "Unsaved floor",
  );
  expect((await savedZones(page))[0]).toMatchObject({
    name: "Another operator's floor",
    revision: updatedRevision,
  });
  expect(state.errors).toEqual([]);
});

test("group rules and alerts link back to the same live map", async ({
  page,
}) => {
  const { state, picker } = await fixture(page);
  await openEditor(page);
  await panel(page)
    .getByRole("button", { name: "View alerts", exact: true })
    .click();
  await expect(
    page.getByRole("region", { name: "Group alerts", exact: true }),
  ).toBeVisible();
  const source = page.getByRole("combobox", {
    name: "Camera or group",
    exact: true,
  });
  await expect(source).toHaveValue(`group:${groupId}`);
  await page
    .getByRole("button", { name: "Edit rules on map", exact: true })
    .click();
  await expect(picker).toHaveValue(`group:${groupId}`);
  await expect(map(page)).toBeVisible();
  await expect(rules(page)).toBeVisible();
  await page.getByRole("link", { name: "Rules", exact: true }).click();
  await source.selectOption(`group:${groupId}`);
  await page
    .getByRole("button", { name: "Edit rules on map", exact: true })
    .click();
  await expect(picker).toHaveValue(`group:${groupId}`);
  await expect(map(page)).toBeVisible();
  await expect(rules(page)).toBeVisible();
  expect(state.errors).toEqual([]);
});

test("group alerts show retained metric evidence and persist review in PostgreSQL", async ({
  page,
}) => {
  const { state } = await fixture(page);
  await openEditor(page);
  await panel(page)
    .getByRole("button", { name: "View alerts", exact: true })
    .click();
  const alerts = page.getByRole("region", {
    name: "Group alerts",
    exact: true,
  });
  await alerts
    .getByRole("combobox", { name: "State", exact: true })
    .selectOption("open");
  await alerts
    .getByRole("combobox", { name: "Alert type", exact: true })
    .selectOption("dwell");
  await alerts
    .getByRole("button", { name: /Dwell — Synthetic shared floor/ })
    .click();
  const detail = page.getByRole("region", {
    name: "Group alert details",
    exact: true,
  });
  await expect(
    detail.getByRole("img", {
      name: "Saved ground-plane evidence",
      exact: true,
    }),
  ).toBeVisible();
  await expect(detail).toContainText("7s observed (ended)");
  await detail.getByText("Supporting tracks", { exact: true }).click();
  await expect(detail).toContainText("north-gate · local track 42");
  await expect(detail).toContainText("loading-bay · local track 42");
  await detail.getByRole("button", { name: "Review", exact: true }).click();
  await expect(
    detail.getByRole("button", { name: "Reviewed", exact: true }),
  ).toBeDisabled();
  const response = await page.request.get(
    `/api/incidents/ground-events/${"a".repeat(32)}?group=${groupId}`,
  );
  expect(response.ok()).toBe(true);
  const retained = (await response.json()).event;
  expect(retained.acknowledged_at).toBeTruthy();
  expect(retained.support_point).toEqual([2, 2]);
  expect(retained.zone.polygon).toEqual([
    [1, 1],
    [4, 1],
    [4, 3],
    [1, 3],
  ]);
  await alerts
    .getByRole("combobox", { name: "State", exact: true })
    .selectOption("reviewed");
  await expect(alerts.locator(".ground-alert-list li")).toHaveCount(1);
  await page.reload();
  await page
    .getByRole("combobox", { name: "Camera or group", exact: true })
    .selectOption(`group:${groupId}`);
  await alerts
    .getByRole("combobox", { name: "State", exact: true })
    .selectOption("reviewed");
  await expect(alerts.locator(".ground-alert-list li")).toHaveCount(1);
  expect(state.errors).toEqual([]);
});

test("choosing group alerts during camera loading preserves the selected source", async ({
  page,
}) => {
  const errors: string[] = [];
  page.on("pageerror", (error) => errors.push(error.message));
  let releaseCameras!: () => void;
  const camerasReady = new Promise<void>((resolve) => {
    releaseCameras = resolve;
  });
  await page.route("**/api/cameras", async (route) => {
    await camerasReady;
    await route.continue();
  });
  await page.addInitScript((groupId) => {
    // Choose as soon as the camera options appear, before the pending effect
    // that defaults an empty source. This forces the user-selection race.
    const observer = new MutationObserver(() => {
      const source = document.querySelector<HTMLSelectElement>(
        ".analytics-camera-choice select",
      );
      if (
        !source?.querySelector('option[value="north-gate"]') ||
        !source.querySelector(`option[value="group:${groupId}"]`)
      )
        return;
      observer.disconnect();
      source.value = `group:${groupId}`;
      source.dispatchEvent(new Event("change", { bubbles: true }));
      document.documentElement.dataset.groundSourceSelected = "true";
    });
    observer.observe(document, { subtree: true, childList: true });
  }, groupId);
  try {
    await page.goto("/#incidents");
    const source = page.getByRole("combobox", {
      name: "Camera or group",
      exact: true,
    });
    await expect(
      source.locator(`option[value="group:${groupId}"]`),
    ).toHaveCount(1);
    releaseCameras();
    await expect(page.locator("html")).toHaveAttribute(
      "data-ground-source-selected",
      "true",
    );
    await expect(source).toHaveValue(`group:${groupId}`);
    const state = page
      .getByRole("region", { name: "Group alerts", exact: true })
      .getByRole("combobox", { name: "State", exact: true });
    await state.selectOption("reviewed");
    await expect(state).toHaveValue("reviewed");
    expect(errors).toEqual([]);
  } finally {
    releaseCameras();
  }
});

test("an unsaved ground rule survives hiding the tab but is cleared when its group changes", async ({
  page,
}) => {
  const { state, picker } = await fixture(page);
  await openEditor(page);
  await newRule(page, "Unfinished floor");
  await points(page, [
    [1.25, 1.5],
    [4.25, 1.5],
  ]);
  await page.evaluate(() => {
    Object.defineProperty(document, "hidden", {
      configurable: true,
      value: true,
    });
    document.dispatchEvent(new Event("visibilitychange"));
  });
  await expect(map(page)).toHaveCount(0);
  await expect(page.getByLabel("Rule name", { exact: true })).toHaveValue(
    "Unfinished floor",
  );
  await expect(page.getByLabel("Point 2 X (m)", { exact: true })).toHaveValue(
    "4.25",
  );
  await page.evaluate(() => {
    Reflect.deleteProperty(document, "hidden");
    document.dispatchEvent(new Event("visibilitychange"));
  });
  await expect(map(page)).toBeVisible();
  await expect(page.getByLabel("Rule name", { exact: true })).toHaveValue(
    "Unfinished floor",
  );
  await picker.selectOption("group:fixture-cal-north");
  await expect(rules(page)).toHaveCount(0);
  await picker.selectOption(`group:${groupId}`);
  await expect(map(page)).toBeVisible();
  await openEditor(page);
  await expect(
    page.getByRole("form", { name: "Ground-plane rule editor", exact: true }),
  ).toHaveCount(0);
  expect(await savedZones(page)).toEqual([]);
  expect(state.errors).toEqual([]);
});
