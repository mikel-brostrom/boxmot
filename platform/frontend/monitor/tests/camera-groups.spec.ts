import { openWorkspace } from "./navigation";
import { expect, test } from "@playwright/test";

const north = "group:fixture-cal-north";
const loading = "group:fixture-cal-loading";

test("named groups scope monitoring, investigation and the calibration shortcut", async ({
  page,
}) => {
  test.setTimeout(60000);
  const errors: string[] = [];
  page.on("pageerror", (error) => errors.push(error.message));
  await page.goto("/");
  const picker = page.getByRole("combobox", {
    name: "Camera group",
    exact: true,
  });
  await expect(
    picker.getByRole("option", { name: "North entrance", exact: true }),
  ).toHaveCount(1);
  await picker.selectOption(north);
  await expect(page.locator(".camera-card")).toHaveCount(1);
  const camera = page.getByRole("region", { name: "north-gate", exact: true });
  await camera.getByRole("button", { name: "Select Person track 42" }).click();
  await expect(page.locator(".inspector .object-title")).toContainText(
    "north-gate",
  );
  // The retained global link belongs to a different calibration group.
  await expect(
    page.getByRole("region", { name: "Global identity", exact: true }),
  ).toHaveCount(0);
  await expect(
    page.getByLabel("Cross-camera association status"),
  ).toContainText("Awaiting calibration");

  await picker.selectOption(loading);
  await expect(page.locator(".camera-card")).toHaveCount(2);
  await expect(page.locator(".inspector .object-title")).toHaveCount(0);
  await expect(
    page.getByRole("region", { name: "north-gate", exact: true }),
  ).toHaveCount(0);
  await openWorkspace(page, "Search");
  await expect(picker).toHaveValue(loading);
  const cameraPicker = page.getByRole("combobox", {
    name: "Camera",
    exact: true,
  });
  await expect(cameraPicker.locator("option")).toHaveCount(3);
  await expect(cameraPicker.locator('option[value="north-gate"]')).toHaveCount(
    0,
  );
  await page
    .getByRole("textbox", { name: "Keywords or track ID" })
    .fill("blue");
  const searched = page.waitForRequest((request) => {
    const url = new URL(request.url());
    return (
      url.pathname === "/api/search" &&
      url.searchParams.get("group") === "fixture-cal-loading"
    );
  });
  await page.getByRole("button", { name: "Search", exact: true }).click();
  await searched;
  await expect(page.locator("tbody tr")).toHaveCount(2);
  await expect(page.locator("tbody")).not.toContainText("north-gate");
  await picker.selectOption(north);
  await expect(page.locator("tbody tr")).toHaveCount(0);
  await page
    .getByRole("button", { name: "Calibrate group", exact: true })
    .click();
  await expect(page.getByLabel("Operator token")).toHaveCount(0);
  await expect(picker).toHaveValue("fixture-cal-north");
  await expect(
    page.getByRole("region", { name: "Calibrate north-gate", exact: true }),
  ).toBeVisible();
  await expect(
    page.getByRole("region", { name: "Calibrate loading-bay", exact: true }),
  ).toHaveCount(0);
  await openWorkspace(page, "Live view");
  await expect(picker).toHaveValue(north);
  await expect(page.locator(".camera-card")).toHaveCount(1);
  await page.evaluate(() => window.scrollTo(0, 0));
  await page.screenshot({
    path: "/tmp/boxmot-camera-groups-desktop.png",
    fullPage: true,
  });
  await page.setViewportSize({ width: 760, height: 1000 });
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= window.innerWidth,
    ),
  ).toBe(true);
  await page.evaluate(() => window.scrollTo(0, 0));
  await page.screenshot({
    path: "/tmp/boxmot-camera-groups-mobile.png",
    fullPage: true,
  });
  expect(errors).toEqual([]);
});

test("a delayed search from the previous group cannot populate the new group", async ({
  page,
}) => {
  let release: () => void = () => {};
  let entered: () => void = () => {};
  const held = new Promise<void>((resolve) => {
    release = resolve;
  });
  const intercepted = new Promise<void>((resolve) => {
    entered = resolve;
  });
  await page.route("**/api/search?**", async (route) => {
    const url = new URL(route.request().url());
    if (url.searchParams.get("group") !== "fixture-cal-north") {
      await route.continue();
      return;
    }
    const response = await route.fetch();
    entered();
    await held;
    // Scope changes abort the original browser request, which is expected.
    await route.fulfill({ response }).catch(() => {});
  });
  try {
    await page.goto("/");
    const picker = page.getByRole("combobox", {
      name: "Camera group",
      exact: true,
    });
    await expect(
      picker.getByRole("option", { name: "North entrance", exact: true }),
    ).toHaveCount(1);
    await picker.selectOption(north);
    await expect(page.locator(".camera-card")).toHaveCount(1);
    await openWorkspace(page, "Search");
    await page
      .getByRole("textbox", { name: "Keywords or track ID" })
      .fill("blue");
    await page.getByRole("button", { name: "Search", exact: true }).click();
    await intercepted;
    await picker.selectOption(loading);
    release();
    await expect(
      page
        .getByRole("combobox", { name: "Camera", exact: true })
        .locator("option"),
    ).toHaveCount(3);
    await expect(page.locator("tbody tr")).toHaveCount(0);
    await page
      .getByRole("textbox", { name: "Keywords or track ID" })
      .fill("blue");
    await page.getByRole("button", { name: "Search", exact: true }).click();
    await expect(page.locator("tbody tr")).toHaveCount(2);
    await expect(page.locator("tbody")).not.toContainText("north-gate");
  } finally {
    release();
  }
});

test("group metadata can recover and a vanished group never broadens the view", async ({
  page,
}) => {
  await page.route("**/api/camera-groups", (route) =>
    route.fulfill({ status: 503, body: "{}" }),
  );
  await page.goto("/");
  await expect(
    page.getByText(
      "Camera groups could not be loaded. All cameras remain available.",
    ),
  ).toBeVisible();
  await expect(page.locator(".camera-card")).toHaveCount(4);
  await page.unroute("**/api/camera-groups");
  await page.getByRole("button", { name: "Retry camera groups" }).click();
  const picker = page.getByRole("combobox", {
    name: "Camera group",
    exact: true,
  });
  await expect(
    picker.getByRole("option", { name: "North entrance", exact: true }),
  ).toHaveCount(1);
  await picker.selectOption(north);
  await expect(page.locator(".camera-card")).toHaveCount(1);
  await page.route("**/api/camera-groups", (route) =>
    route.fulfill({ json: { groups: [] } }),
  );
  await expect(
    page.getByText(
      "This group is no longer available. Choose another group or All cameras.",
    ),
  ).toBeVisible({ timeout: 10000 });
  await expect(page.locator(".camera-card")).toHaveCount(0);
  await expect(picker).toHaveValue(north);
  await picker.selectOption("all");
  await expect(page.locator(".camera-card")).toHaveCount(4);
});
