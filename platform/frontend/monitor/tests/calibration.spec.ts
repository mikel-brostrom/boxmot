import { test, expect } from "@playwright/test";

test.beforeEach(async ({ page }) => {
  await page.route("**/api/calibration/**", async (route) => {
    expect(route.request().headers().authorization).toBeUndefined();
    await route.continue();
  });
});

test("calibration captures original pixels, validates a bundle, activates and invalidates it", async ({
  page,
}) => {
  test.setTimeout(180000);
  const errors: string[] = [];
  page.on("pageerror", (error) => errors.push(error.message));
  const id = `fixture-cal-browser-${Date.now()}`;
  await page.goto("/");
  await page.getByRole("button", { name: "Calibration", exact: true }).click();
  await expect(page.locator(".inspector")).toHaveCount(0);
  await expect(page.locator(".summary-strip")).toHaveCount(0);
  await expect(page.getByLabel("Operator token")).toHaveCount(0);
  await page
    .getByRole("combobox", { name: "Camera group", exact: true })
    .selectOption("");
  await page.getByLabel("Group ID", { exact: true }).fill(id);
  await page
    .getByLabel("Group name", { exact: true })
    .fill("Shared floor browser check");
  await page.getByRole("checkbox", { name: "north-gate" }).check();
  await page.getByRole("checkbox", { name: "loading-bay" }).check();
  await page.getByRole("button", { name: "Create group", exact: true }).click();
  await expect(
    page.getByLabel("Maximum check error (m)", { exact: true }),
  ).toHaveValue("0.25");
  await expect(
    page.getByLabel("Maximum check error (pixels)", { exact: true }),
  ).toHaveValue("5");
  await page.getByText("Before you capture", { exact: true }).click();
  await expect(
    page.getByText(/Association uses the bottom centre/),
  ).toBeVisible();
  await page.getByText("Commissioning checklist", { exact: true }).click();
  await expect(page.getByText(/Synchronized host clocks alone/)).toBeVisible();
  for (const camera of ["north-gate", "loading-bay"]) {
    const panel = page.getByRole("region", {
      name: `Calibrate ${camera}`,
      exact: true,
    });
    const captured = page.waitForResponse(
      (response) =>
        response.url().includes(`/groups/${id}/captures`) &&
        response.request().method() === "POST",
    );
    await panel
      .getByRole("button", { name: "Freeze latest retained frame" })
      .click();
    const capture = (await (await captured).json()).capture;
    const image = panel.getByAltText(`Calibration capture for ${camera}`, {
      exact: true,
    });
    await expect(image).toBeVisible();
    const box = (await image.boundingBox())!;
    await image.click({ position: { x: box.width / 4, y: box.height / 4 } });
    // The displayed JPEG is resized. Inputs must contain source-camera pixels.
    // Native pointer coordinates round to CSS pixels when the image is scrolled.
    expect(
      Math.abs(
        Number(
          await panel
            .getByLabel("Point 1 image X", { exact: true })
            .inputValue(),
        ) -
          capture.width / 4,
      ),
    ).toBeLessThanOrEqual(Math.max(1, capture.width / box.width));
    expect(
      Math.abs(
        Number(
          await panel
            .getByLabel("Point 1 image Y", { exact: true })
            .inputValue(),
        ) -
          capture.height / 4,
      ),
    ).toBeLessThanOrEqual(Math.max(1, capture.height / box.height));
    const points = [
      [0.1, 0.1],
      [0.9, 0.1],
      [0.9, 0.9],
      [0.1, 0.9],
      [0.3, 0.4],
      [0.7, 0.6],
    ];
    for (let index = 0; index < points.length; index++) {
      if (index === 4)
        await panel
          .getByRole("button", { name: "Check landmark", exact: true })
          .click();
      if (index > 0)
        await panel
          .getByRole("button", { name: "Add landmark at centre" })
          .click();
      const x = Math.round(capture.width * points[index][0]);
      const y = Math.round(capture.height * points[index][1]);
      await panel
        .getByLabel(`Point ${index + 1} image X`, { exact: true })
        .fill(String(x));
      await panel
        .getByLabel(`Point ${index + 1} image Y`, { exact: true })
        .fill(String(y));
      await panel
        .getByLabel(`Point ${index + 1} world X`, { exact: true })
        .fill(String(x / 100));
      await panel
        .getByLabel(`Point ${index + 1} world Y`, { exact: true })
        .fill(String(y / 100));
    }
    await panel
      .getByRole("button", { name: "Use full image as valid region" })
      .click();
    await panel
      .getByRole("radio", { name: "Use image without lens correction" })
      .check();
  }
  await page
    .getByLabel("Version label", { exact: true })
    .fill("Measured test floor");
  // Recommended landmark counts remain advisory: the supported 4+2 minimum
  // can still validate, and the new quality targets reach the stored version.
  const submitted = page.waitForRequest(
    (request) =>
      request.url().endsWith(`/groups/${id}/versions`) &&
      request.method() === "POST",
  );
  await page.getByRole("button", { name: "Submit for validation" }).click();
  expect((await submitted).postDataJSON().thresholds).toEqual({
    max_error_m: 0.25,
    max_error_px: 5,
  });
  await expect(
    page.getByText("north-gate · Checks passed", { exact: true }),
  ).toBeVisible({ timeout: 30000 });
  await expect(
    page.getByText("loading-bay · Checks passed", { exact: true }),
  ).toBeVisible();
  let activated = page.waitForResponse(
    (response) =>
      response.url().endsWith(`/groups/${id}/activate`) &&
      response.request().method() === "POST",
  );
  await page.getByRole("button", { name: "Activate this version" }).click();
  expect((await activated).status()).toBe(200);
  await expect(
    page.getByRole("heading", { name: "Active: Measured test floor" }),
  ).toBeVisible({ timeout: 15000 });
  const versionPicker = page.getByRole("combobox", {
    name: "Version to review",
    exact: true,
  });
  const firstVersionId = await versionPicker.inputValue();
  await page
    .getByLabel("Version label", { exact: true })
    .fill("Measured test floor revision");
  await page.getByLabel("Maximum check error (m)", { exact: true }).fill("0.5");
  await expect(
    page.getByText(/These limits exceed the recommended starting targets/),
  ).toBeVisible();
  await page.getByRole("button", { name: "Submit for validation" }).click();
  await expect(
    page.getByRole("button", { name: "Activate this version", exact: true }),
  ).toBeEnabled({ timeout: 30000 });
  activated = page.waitForResponse(
    (response) =>
      response.url().endsWith(`/groups/${id}/activate`) &&
      response.request().method() === "POST",
  );
  await page
    .getByRole("button", { name: "Activate this version", exact: true })
    .click();
  expect((await activated).status()).toBe(200);
  await expect(
    page.getByRole("heading", {
      name: "Active: Measured test floor revision",
      exact: true,
    }),
  ).toBeVisible({ timeout: 15000 });
  await versionPicker.selectOption(firstVersionId);
  activated = page.waitForResponse(
    (response) =>
      response.url().endsWith(`/groups/${id}/activate`) &&
      response.request().method() === "POST",
  );
  await page
    .getByRole("button", { name: "Activate this version", exact: true })
    .click();
  expect((await activated).status()).toBe(200);
  await expect(
    page.getByRole("heading", {
      name: "Active: Measured test floor",
      exact: true,
    }),
  ).toBeVisible({ timeout: 15000 });
  const downloadPromise = page.waitForEvent("download");
  await page.getByRole("button", { name: "Export version JSON" }).click();
  const download = await downloadPromise;
  expect(download.suggestedFilename()).toContain(id);
  const stream = await download.createReadStream();
  let text = "";
  for await (const chunk of stream!) text += chunk.toString();
  const exported = JSON.parse(text);
  expect(exported.version.report.accepted).toBe(true);
  expect(exported.version.document.cameras).toHaveLength(2);
  expect(exported.version.document.thresholds).toEqual({
    max_error_m: 0.25,
    max_error_px: 5,
  });
  await page
    .getByLabel("Reason for invalidation")
    .fill("Camera moved during test maintenance");
  const invalidated = page.waitForResponse(
    (response) =>
      response.url().endsWith(`/groups/${id}/invalidate`) &&
      response.request().method() === "POST",
  );
  await page.getByRole("button", { name: "Mark calibration invalid" }).click();
  expect((await invalidated).status()).toBe(200);
  await expect(
    page.getByRole("heading", { name: "Calibration needs validation" }),
  ).toBeVisible({ timeout: 15000 });
  await page.setViewportSize({ width: 390, height: 844 });
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= window.innerWidth,
    ),
  ).toBe(true);
  await page.screenshot({
    path: "/tmp/boxmot-calibration-mobile.png",
    fullPage: true,
  });
  await page.setViewportSize({ width: 1512, height: 1100 });
  await page.screenshot({
    path: "/tmp/boxmot-calibration-desktop.png",
    fullPage: true,
  });
  await page.getByRole("button", { name: "Monitor", exact: true }).click();
  await page.getByRole("button", { name: "Calibration", exact: true }).click();
  await expect(
    page.getByRole("combobox", { name: "Camera group", exact: true }),
  ).toBeVisible();
  await expect(page.getByLabel("Operator token")).toHaveCount(0);
  expect(errors).toEqual([]);
});

test("offline camera setup accepts a JPEG with explicit source resolution and lens import", async ({
  page,
}) => {
  test.setTimeout(120000);
  const id = `fixture-cal-upload-${Date.now()}`;
  await page.goto("/");
  const latest = await page.request.get("/api/cameras/north-gate/frame");
  const fixture = (await latest.json()).frame;
  expect((await page.request.get("/api/calibration/groups")).status()).toBe(
    200,
  );
  await page.getByRole("button", { name: "Calibration", exact: true }).click();
  await expect(page.getByLabel("Operator token")).toHaveCount(0);
  await page
    .getByRole("combobox", { name: "Camera group", exact: true })
    .selectOption("");
  await page.getByLabel("Group ID", { exact: true }).fill(id);
  await page
    .getByLabel("Group name", { exact: true })
    .fill("Offline upload check");
  await page.getByRole("checkbox", { name: "east-door" }).check();
  await page.getByRole("button", { name: "Create group", exact: true }).click();
  const panel = page.getByRole("region", {
    name: "Calibrate east-door",
    exact: true,
  });
  await panel.getByLabel("Upload JPEG").setInputFiles({
    name: "offline-camera.jpg",
    mimeType: "image/jpeg",
    buffer: Buffer.from(fixture.image.split(",")[1], "base64"),
  });
  await panel.getByLabel("Original width", { exact: true }).fill("1600");
  await panel.getByLabel("Original height", { exact: true }).fill("900");
  await panel.getByRole("button", { name: "Save calibration capture" }).click();
  await expect(panel.getByText(/Original 1600 × 900 pixels/)).toBeVisible();
  const image = panel.getByAltText("Calibration capture for east-door", {
    exact: true,
  });
  const box = (await image.boundingBox())!;
  await image.click({ position: { x: box.width / 2, y: box.height / 2 } });
  expect(
    Number(
      await panel.getByLabel("Point 1 image X", { exact: true }).inputValue(),
    ),
  ).toBeCloseTo(800, 0);
  await panel.getByLabel("Point 1 world X", { exact: true }).fill("");
  await panel
    .getByLabel("Point 1 world X", { exact: true })
    .pressSequentially("-1.25");
  await expect(
    panel.getByLabel("Point 1 world X", { exact: true }),
  ).toHaveValue("-1.25");
  await panel
    .getByRole("radio", { name: "Import lens parameters for this resolution" })
    .check();
  const lens = {
    camera_matrix: [
      [1200, 0, 800],
      [0, 1200, 450],
      [0, 0, 1],
    ],
    distortion: [0, 0, 0, 0, 0],
    width: 800,
    height: 450,
  };
  await panel
    .getByRole("textbox", { name: "Lens JSON", exact: true })
    .fill(JSON.stringify(lens));
  await panel.getByRole("button", { name: "Check lens JSON" }).click();
  await expect(page.getByRole("alert")).toContainText(
    "match the original image dimensions",
  );
  await panel
    .getByRole("textbox", { name: "Lens JSON", exact: true })
    .fill(JSON.stringify({ ...lens, width: 1600, height: 900 }));
  await panel.getByRole("button", { name: "Check lens JSON" }).click();
  await expect(
    panel.getByText("Lens parameters checked", { exact: true }),
  ).toBeVisible();
  await page.getByRole("button", { name: "Monitor", exact: true }).click();
  await page.getByRole("button", { name: "Calibration", exact: true }).click();
  await page
    .getByRole("combobox", { name: "Camera group", exact: true })
    .selectOption(id);
  await expect(panel).toBeVisible();
  await expect(page.getByLabel("Operator token")).toHaveCount(0);
});
