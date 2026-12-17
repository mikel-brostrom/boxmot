import { openConnectionSettings, openWorkspace } from "./navigation";
import { expect, test } from "@playwright/test";

test("camera registration and independent groups persist through the real gateway", async ({
  page,
}) => {
  test.skip(
    process.env.BOXMOT_MONITOR_TEST_REGISTRY !== "1",
    "Requires an isolated registry-enabled PostgreSQL fixture.",
  );
  const errors: string[] = [];
  page.on("pageerror", (error) => errors.push(error.message));
  async function openCameras() {
    await openWorkspace(page, "Cameras");
    await expect(
      page.getByRole("button", { name: "Register camera", exact: true }),
    ).toBeVisible();
    await expect(page.getByLabel("Registry operator token")).toHaveCount(0);
  }
  await page.route("**/api/registry/**", async (route) => {
    expect(route.request().headers().authorization).toBeUndefined();
    await route.continue();
  });
  await page.goto("/");
  await openCameras();
  await expect(
    page.getByRole("region", { name: "Registered cameras" }),
  ).toContainText("No cameras registered");
  await page
    .getByRole("button", { name: "Register camera", exact: true })
    .click();
  await page
    .getByLabel("Camera ID", { exact: true })
    .fill("fixture-reg-camera");
  await page.getByLabel("Display name").fill("Registry check");
  await page.getByLabel("Location", { exact: true }).fill("Test floor");
  await page.getByLabel("Stream Secret name").fill("fixture-streams");
  await page.getByLabel("Stream Secret key").fill("CAMERA_URL");
  await page.getByText("Advanced capture settings", { exact: true }).click();
  await expect(page.getByLabel("Capture backend", { exact: true })).toHaveValue(
    "ffmpeg",
  );
  await page
    .getByLabel("Capture backend", { exact: true })
    .selectOption("gstreamer");
  await page.getByRole("button", { name: "Save camera", exact: true }).click();
  await expect(page.getByRole("status")).toContainText("tracking disabled");
  const publicCameras = await (await page.request.get("/api/cameras")).json();
  expect(publicCameras.cameras[0]).toMatchObject({
    id: "fixture-reg-camera",
    name: "Registry check",
    enabled: false,
  });
  expect(publicCameras.cameras[0]).not.toHaveProperty("source_secret");
  const registryCameras = await (
    await page.request.get("/api/registry/cameras")
  ).json();
  expect(registryCameras.cameras[0].capture_backend).toBe("gstreamer");
  await openConnectionSettings(page);
  await page.getByLabel("Display name").fill("Saved registry check");
  await page
    .getByRole("button", { name: "Save camera settings", exact: true })
    .click();
  await expect(page.getByRole("status")).toContainText("Camera settings saved");
  await page
    .getByRole("button", { name: "Enable tracking", exact: true })
    .click();
  await expect(
    page.getByRole("button", { name: "Disable tracking", exact: true }),
  ).toBeVisible();
  const detectorCatalog = await (
    await page.request.get("/api/registry/detectors")
  ).json();
  const detector = detectorCatalog.detectors.find((item: { id: string }) =>
    item.id.startsWith("yolo26n/"),
  );
  expect(detector).toBeDefined();
  const workload = page.getByRole("region", {
    name: "Camera workload",
    exact: true,
  });
  const detectorSummary = workload.locator("summary", {
    hasText: /^Detector$/,
  });
  await detectorSummary.click();
  const detectorSelector = workload.getByRole("combobox", {
    name: "Detector for fixture-reg-camera",
    exact: true,
  });
  const beforeDetector = (
    await (await page.request.get("/api/registry/cameras")).json()
  ).cameras[0];
  await detectorSelector.selectOption(detector.id);
  await workload
    .getByRole("button", { name: "Apply detector", exact: true })
    .click();
  await expect(workload).toContainText("Detector change requested.");
  await expect(workload).not.toContainText("Running detector:");
  const changedDetector = (
    await (await page.request.get("/api/registry/cameras")).json()
  ).cameras[0];
  expect(changedDetector).toMatchObject({
    detector: detector.id,
    enabled: true,
    source_secret: beforeDetector.source_secret,
    capture_backend: "gstreamer",
    revision: beforeDetector.revision + 1,
  });
  await page.reload();
  await openCameras();
  await page
    .getByRole("region", { name: "Registered cameras" })
    .getByRole("button", { name: /Saved registry check/ })
    .click();
  await detectorSummary.click();
  await expect(detectorSelector).toHaveValue(detector.id);
  await expect(workload).not.toContainText("Running detector:");
  await detectorSelector.selectOption("");
  await workload
    .getByRole("button", { name: "Apply detector", exact: true })
    .click();
  await expect(workload).toContainText(
    "Requested detector: Deployment default",
  );
  const restoredDetector = (
    await (await page.request.get("/api/registry/cameras")).json()
  ).cameras[0];
  expect(restoredDetector).toMatchObject({
    detector: null,
    enabled: true,
    source_secret: beforeDetector.source_secret,
    capture_backend: "gstreamer",
    revision: changedDetector.revision + 1,
  });
  await detectorSummary.click();
  await page.getByText("Create camera group", { exact: true }).click();
  await page.getByLabel("Group ID", { exact: true }).fill("fixture-reg-floor");
  await page.getByLabel("Group name", { exact: true }).fill("Registry floor");
  await page
    .getByRole("checkbox", {
      name: "Saved registry check (fixture-reg-camera)",
    })
    .check();
  await page.getByRole("button", { name: "Create group", exact: true }).click();
  await expect(
    page.getByRole("article", { name: "Group Registry floor" }),
  ).toContainText("Calibration not required");
  await page
    .getByRole("button", { name: "Disable tracking", exact: true })
    .click();
  await expect(page.getByRole("status")).toContainText(
    "Retained history remains available",
  );
  await page.reload();
  await openCameras();
  await page
    .getByRole("region", { name: "Registered cameras" })
    .getByRole("button", { name: /Saved registry check/ })
    .click();
  await openConnectionSettings(page);
  await expect(page.getByLabel("Display name")).toHaveValue(
    "Saved registry check",
  );
  await expect(page.getByLabel("Stream Secret key")).toHaveValue("CAMERA_URL");
  await expect(page.getByLabel("Capture backend", { exact: true })).toHaveValue(
    "gstreamer",
  );
  await expect(
    page.getByRole("button", { name: "Enable tracking", exact: true }),
  ).toBeVisible();
  await expect(
    page.getByRole("article", { name: "Group Registry floor" }),
  ).toContainText("Calibration not required");
  const groupResponse = await (
    await page.request.get("/api/camera-groups")
  ).json();
  expect(
    groupResponse.groups.find(
      (group: { id: string }) => group.id === "fixture-reg-floor",
    ),
  ).toMatchObject({ mode: "independent", status: "not_required" });
  expect(errors).toEqual([]);
});
