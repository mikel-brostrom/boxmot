import { expect, test } from "@playwright/test";
import type { Page } from "@playwright/test";
import { openWorkspace } from "./navigation";
import { openSession } from "./session";

const buildId = "a".repeat(64);
async function fixture(page: Page, enabled = true) {
  const state = {
    imports: [] as unknown[],
    cameras: [] as Record<string, unknown>[],
    failRegistration: false,
    importError: "",
  };
  await page.route("**/api/**", async (route) => {
    const request = route.request();
    const path = new URL(request.url()).pathname;
    const respond = (json: unknown, status = 200) =>
      route.fulfill({ json, status });
    if (path === "/api/auth/session") return respond(openSession);
    if (path === "/api/registry/status") return respond({ enabled: true });
    if (path === "/api/recordings/status")
      return respond({ enabled: true, materializations_enabled: enabled });
    if (path === "/api/materializations")
      return respond({
        builds: [
          {
            build_id: buildId,
            experiment: "mot17-ablation-yolox-lmbn",
            dataset: "mot17",
            has_embeddings: true,
            sequences: [
              ...["MOT17-02", "MOT17-04"].map((sequence_id) => ({
                sequence_id,
                split: "ablation",
                frame_count: 299,
                fps: 30,
              })),
              {
                sequence_id: "MOT17-05",
                split: "ablation",
                frame_count: 70,
                fps: null,
                available: false,
                error:
                  "This sequence has irregular timestamps. Use a uniformly sampled build.",
              },
            ],
          },
        ],
      });
    if (path === `/api/materializations/${buildId}/recordings`) {
      state.imports.push(request.postDataJSON());
      if (state.importError) return respond({ error: state.importError }, 400);
      return respond({
        recording: { id: String(state.imports.length).padStart(32, "0") },
      });
    }
    if (path === "/api/registry/cameras") {
      if (request.method() === "GET")
        return respond({ cameras: state.cameras });
      if (state.failRegistration) {
        state.failRegistration = false;
        return respond(
          { error: "Camera registration temporarily unavailable." },
          503,
        );
      }
      const camera = {
        ...request.postDataJSON(),
        location: "",
        source_secret: null,
        capture_backend: "ffmpeg",
        revision: 1,
        processing_generation: 0,
        status: { phase: "disabled", message: "", observed_revision: 1 },
      };
      state.cameras.push(camera);
      return respond({ camera });
    }
    if (path === "/api/cameras") return respond({ cameras: [] });
    if (path.endsWith("/recording-runs")) return respond({ runs: [] });
    if (path === "/api/incidents/summary")
      return respond({ needs_review: 0, cameras: {} });
    if (path.endsWith("/groups") || path === "/api/camera-groups")
      return respond({ groups: [] });
    if (path.endsWith("/events")) return respond({ events: [] });
    if (path.endsWith("/zones")) return respond({ zones: [] });
    return respond({ enabled: false, available: false, status: "disabled" });
  });
  await page.goto("/");
  await openWorkspace(page, "Cameras");
  return state;
}

test("materialized sequences become stopped recordings without processing automatically", async ({
  page,
}) => {
  const state = await fixture(page);
  await page
    .getByRole("button", { name: "Use materialization", exact: true })
    .click();
  const panel = page.getByRole("region", { name: "Use materialization" });
  await expect(panel.getByLabel("Materialized build")).toContainText(
    "Detections + embeddings",
  );
  await expect(
    panel.getByRole("checkbox", { name: /MOT17-05/ }),
  ).toBeDisabled();
  await expect(
    panel.getByText(/This sequence has irregular timestamps/),
  ).toBeVisible();
  await panel.getByRole("button", { name: "Select all", exact: true }).click();
  await panel.getByRole("button", { name: "Add selected recordings" }).click();
  await expect(
    page
      .getByRole("status")
      .filter({ hasText: "2 materialized recordings added" }),
  ).toBeVisible();
  expect(state.imports).toEqual([
    { sequence_id: "MOT17-02", split: "ablation" },
    { sequence_id: "MOT17-04", split: "ablation" },
  ]);
  expect(state.cameras).toHaveLength(2);
  for (const camera of state.cameras) {
    expect(camera.enabled).toBe(false);
    expect(camera.source_type).toBe("recording");
    expect(camera.processing_generation).toBe(0);
  }
});

test("retrying camera registration reuses the already verified recording", async ({
  page,
}) => {
  const state = await fixture(page);
  state.failRegistration = true;
  await page
    .getByRole("button", { name: "Use materialization", exact: true })
    .click();
  const panel = page.getByRole("region", { name: "Use materialization" });
  await panel.getByRole("checkbox", { name: /MOT17-02/ }).check();
  await panel.getByRole("button", { name: "Add selected recordings" }).click();
  await expect(panel.getByRole("alert")).toHaveText(
    "Camera registration temporarily unavailable.",
  );
  await panel.getByRole("button", { name: "Add selected recordings" }).click();
  await expect(
    page
      .getByRole("status")
      .filter({ hasText: "1 materialized recording added" }),
  ).toBeVisible();
  expect(state.imports).toHaveLength(1);
  expect(state.cameras).toHaveLength(1);
});

test("invalid cached sources show validation errors and create no camera", async ({
  page,
}) => {
  const state = await fixture(page);
  state.importError = "Source dataset does not match the materialization.";
  await page
    .getByRole("button", { name: "Use materialization", exact: true })
    .click();
  const panel = page.getByRole("region", { name: "Use materialization" });
  await panel.getByRole("checkbox", { name: /MOT17-02/ }).check();
  await panel.getByRole("button", { name: "Add selected recordings" }).click();
  await expect(panel.getByRole("alert")).toHaveText(state.importError);
  expect(state.cameras).toHaveLength(0);
});

test("materialization entry stays hidden when storage is not configured", async ({
  page,
}) => {
  await fixture(page, false);
  await expect(
    page.getByRole("button", { name: "Load folder", exact: true }),
  ).toBeVisible();
  await expect(
    page.getByRole("button", { name: "Use materialization", exact: true }),
  ).toHaveCount(0);
});
