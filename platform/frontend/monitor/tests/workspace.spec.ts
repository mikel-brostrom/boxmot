import { openWorkspace } from "./navigation";
import { test, expect } from "@playwright/test";

test("selection, time-aware attributes, history and search share one identity", async ({
  page,
}) => {
  const errors: string[] = [];
  page.on("pageerror", (error) => errors.push(error.message));
  await page.goto("/");
  const camera = page.getByRole("region", { name: "north-gate", exact: true });
  await expect(camera.getByText("Live", { exact: true })).toBeVisible();
  await camera.getByRole("button", { name: "Select Person track 42" }).click();
  const inspector = page.locator(".inspector");
  await expect(
    inspector.getByRole("heading", { name: "Person Gfixture-" }),
  ).toBeVisible();
  await expect(inspector.locator(".object-title")).toContainText("Local L42");
  await expect(
    inspector.getByRole("button", { name: "upper color blue" }),
  ).toBeVisible();
  await expect(
    inspector.getByRole("button", { name: "backpack No" }),
  ).toBeVisible();
  await expect(
    inspector.getByRole("button", { name: "headwear Unknown" }),
  ).toBeVisible();
  await inspector.getByRole("tab", { name: "history", exact: true }).click();
  await expect(inspector.locator(".history-list button")).not.toHaveCount(0);
  const historyFrameResponse = page.waitForResponse((response) => {
    const url = new URL(response.url());
    return (
      url.pathname === "/api/cameras/north-gate/frame" &&
      url.searchParams.has("id")
    );
  });
  await inspector.locator(".history-list button").last().click();
  const { frame: historyFrame } = await (await historyFrameResponse).json();
  await expect(
    inspector.getByText("Recorded observation", { exact: true }),
  ).toBeVisible();
  await inspector
    .getByRole("tab", { name: "diagnostics", exact: true })
    .click();
  await expect(
    inspector.getByText("Frame index", { exact: true }).locator("+ dd"),
  ).toHaveText(String(historyFrame.frame_index));
  await expect(
    inspector.getByText("Source time", { exact: true }).locator("+ dd"),
  ).toHaveText(`${historyFrame.timestamp_s.toFixed(3)} s`);

  // History is bounded to the latest 250 observations. A long-running suite
  // can fill that window; the timeline still reaches the retained first frame.
  const timeline = page.getByRole("slider", {
    name: "Playback time",
    exact: true,
  });
  const earliest = (await timeline.getAttribute("min"))!;
  await timeline.fill(earliest);
  await camera.scrollIntoViewIfNeeded();
  await expect(camera.locator("svg[data-captured-at]")).toHaveAttribute(
    "data-captured-at",
    earliest,
  );
  await expect(
    inspector.getByText("Frame index", { exact: true }).locator("+ dd"),
  ).toHaveText("0");
  await expect(
    inspector.getByText("Source time", { exact: true }).locator("+ dd"),
  ).toHaveText("0.000 s");
  await inspector.getByRole("tab", { name: "attributes", exact: true }).click();
  await expect(
    inspector.getByText("Attributes not yet observed", { exact: true }),
  ).toBeVisible();
  await openWorkspace(page, "Search");
  await page
    .getByRole("textbox", { name: "Keywords or track ID" })
    .fill("blue");
  await page
    .getByRole("combobox", { name: "Camera", exact: true })
    .selectOption("north-gate");
  await page.getByRole("button", { name: "Search", exact: true }).click();
  await expect(page.locator("tbody tr")).toHaveCount(1);
  await page.locator("tbody tr .object-button").click();
  await expect(
    inspector.getByRole("button", { name: "upper color blue" }),
  ).toBeVisible();
  await inspector
    .getByRole("tab", { name: "diagnostics", exact: true })
    .click();
  await expect(
    inspector.getByText("fixture-north-gate", { exact: true }),
  ).toBeVisible();
  expect(errors).toEqual([]);
});

test("offline camera, enlarged grid, keyboard selection and narrow viewport", async ({
  page,
}) => {
  await page.goto("/");
  await expect(
    page
      .getByRole("region", { name: "east-door" })
      .getByText("Offline", { exact: true }),
  ).toBeVisible();
  await page.getByRole("button", { name: "Enlarge north-gate" }).click();
  await expect(page.locator(".camera-card")).toHaveCount(1);
  const box = page.getByRole("button", { name: "Select Person track 42" });
  await box.focus();
  await page.keyboard.press("Enter");
  await expect(
    page
      .locator(".inspector")
      .getByRole("heading", { name: "Person Gfixture-" }),
  ).toBeVisible();
  await page.getByRole("button", { name: "Show grid north-gate" }).click();
  await expect(page.locator(".camera-card")).toHaveCount(4);
  await page.evaluate(() => window.scrollTo(0, 0));
  await page.screenshot({
    path: "/tmp/boxmot-monitor-desktop.png",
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
    path: "/tmp/boxmot-monitor-narrow.png",
    fullPage: true,
  });
});

test("exact analysis crops remain accessible without their full supporting frame", async ({
  page,
}) => {
  const cropRequests: string[] = [];
  page.on("request", (request) => {
    if (new URL(request.url()).pathname.endsWith("/crops"))
      cropRequests.push(request.url());
  });
  await page.goto("/");
  await page
    .getByRole("region", { name: "north-gate", exact: true })
    .getByRole("button", { name: "Select Person track 42" })
    .click();
  const inspector = page.locator(".inspector");
  await expect(
    inspector.getByText("The full supporting frame was not retained.", {
      exact: false,
    }),
  ).toBeVisible();
  await expect(
    inspector.getByRole("button", { name: "View supporting frame" }),
  ).toHaveCount(0);
  expect(cropRequests).toEqual([]);
  const response = page.waitForResponse(
    (value) =>
      new URL(value.url()).pathname === "/api/cameras/north-gate/crops",
  );
  await inspector.getByRole("button", { name: "View analysis crops" }).click();
  const payload = await (await response).json();
  expect(payload.crops).toHaveLength(1);
  expect(payload.crops[0].sample_id).toBe("north-gate:10");
  expect(cropRequests).toHaveLength(1);
  const image = inspector.getByRole("img", {
    name: "Analysis crop for Person track 42, source frame 10",
  });
  await expect(image).toBeVisible();
  await expect(image).toHaveAttribute("src", payload.crops[0].image);
  await expect
    .poll(() =>
      image.evaluate((element: HTMLImageElement) => [
        element.naturalWidth,
        element.naturalHeight,
      ]),
    )
    .toEqual([73, 230]);
  await expect(
    inspector.getByText("Source frame 10", { exact: true }),
  ).toBeVisible();
  await expect(
    inspector.getByText(
      "These crops have separate retention from sampled full frames.",
      { exact: false },
    ),
  ).toBeVisible();
});

test("missing analysis crops do not hide a retained supporting frame", async ({
  page,
}) => {
  await page.goto("/");
  await page
    .getByRole("region", { name: "loading-bay", exact: true })
    .getByRole("button", { name: "Select Person track 42" })
    .click();
  const inspector = page.locator(".inspector");
  await expect(
    inspector.getByRole("button", { name: "View supporting frame" }),
  ).toBeVisible();
  await inspector.getByRole("button", { name: "View analysis crops" }).click();
  await expect(
    inspector.getByText(
      "No retained analysis crops are available for these source samples.",
    ),
  ).toBeVisible();
  await expect(inspector.locator(".analysis-crop-card")).toHaveCount(0);
  // Reading the inspector can scroll the feeds offscreen and pause their
  // polling. Opening exact evidence must still identify the retained frame.
  await inspector
    .getByRole("button", { name: "Search this object", exact: true })
    .scrollIntoViewIfNeeded();
  await expect(
    page
      .getByRole("region", { name: "loading-bay", exact: true })
      .getByText("Paused", { exact: true }),
  ).toBeVisible();
  await inspector
    .getByRole("button", { name: "View supporting frame" })
    .click();
  await expect(
    inspector.getByText("Recorded observation", { exact: true }),
  ).toBeVisible();
  await inspector
    .getByRole("tab", { name: "diagnostics", exact: true })
    .click();
  await expect(
    inspector.getByText("fixture-loading-bay", { exact: true }),
  ).toBeVisible();
  await expect(
    inspector.getByText("Frame index", { exact: true }).locator("+ dd"),
  ).toHaveText("10");
});

test("a stopped camera worker keeps its PostgreSQL history searchable and playable", async ({
  page,
}) => {
  await page.goto("/");
  const camera = page.getByRole("region", { name: "west-lane", exact: true });
  await expect(camera.getByText("Offline", { exact: true })).toBeVisible();
  await camera.getByRole("button", { name: "Select Person track 42" }).click();
  const inspector = page.locator(".inspector");
  await expect(
    inspector.getByRole("button", { name: "upper color blue" }),
  ).toBeVisible();
  await inspector.getByRole("tab", { name: "history", exact: true }).click();
  await expect(inspector.locator(".history-list button")).toHaveCount(3);
  await inspector.locator(".history-list button").last().click();
  await expect(
    inspector.getByText("Attributes not yet observed", { exact: true }),
  ).toBeVisible();
  await openWorkspace(page, "Search");
  await page
    .getByRole("textbox", { name: "Keywords or track ID" })
    .fill("blue");
  await page
    .getByRole("combobox", { name: "Camera", exact: true })
    .selectOption("west-lane");
  await page.getByRole("button", { name: "Search", exact: true }).click();
  await expect(page.locator("tbody tr")).toHaveCount(1);
  await page.locator("tbody tr .object-button").click();
  await expect(
    inspector.getByRole("button", { name: "upper color blue" }),
  ).toBeVisible();
});
