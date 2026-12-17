import { expect, test } from "@playwright/test";
import type { Page } from "@playwright/test";
import { openWorkspace } from "./navigation";
import { openSession } from "./session";

const buildId = "a".repeat(64);
function sampleBuild(id = buildId) {
  return {
    build_id: id,
    experiment: "mot17-ablation-yolox-lmbn",
    dataset: "mot17",
    has_embeddings: true,
    sequences: [
      ...["MOT17-02", "MOT17-04"].map((sequence_id) => ({
        sequence_id,
        split: "ablation",
        frame_count: 299,
        fps: 30,
        available: true,
        error: "",
        recording_id: null as string | null,
        camera_ids: [] as string[],
      })),
      {
        sequence_id: "MOT17-05",
        split: "ablation",
        frame_count: 70,
        fps: null,
        available: false,
        error:
          "This sequence has irregular timestamps. Use a uniformly sampled build.",
        recording_id: null as string | null,
        camera_ids: [] as string[],
      },
    ],
  };
}

function sampleStatistics(id = buildId) {
  return {
    build_id: id,
    created_at: "2026-12-12T12:00:00Z",
    frame_count: 668,
    detection_count: 21500,
    embedding_count: 21500,
    embedding_dimension: 3584 as number | null,
    cache_size_bytes: 10 * 1024 ** 2,
    artifact_sizes: {
      samples: 1024 ** 2,
      detections: 2 * 1024 ** 2,
      embeddings: 7 * 1024 ** 2,
      masks: 0,
    },
    mean_detections_per_frame: 21500 / 668,
    empty_frame_count: 23,
    max_detections_per_frame: 90,
    detector: "yolox_x_MOT17_ablation.pt",
    reid: "lmbn_n_duke.pt" as string | null,
    sequences: sampleBuild(id).sequences.map((sequence, index) => ({
      ...sequence,
      detection_count: [9000, 12000, 500][index],
      mean_detections_per_frame:
        [9000, 12000, 500][index] / sequence.frame_count,
      empty_frame_count: [9, 4, 10][index],
      max_detections_per_frame: [75, 90, 20][index],
      duration_s:
        sequence.fps === null ? null : sequence.frame_count / sequence.fps,
      width: 1920,
      height: 1080,
    })),
  };
}

async function fixture(page: Page, enabled = true) {
  const state = {
    imports: [] as unknown[],
    sources: new Map<string, string>(),
    sourceCopies: [] as string[],
    cameras: [] as Record<string, unknown>[],
    registrations: [] as Record<string, unknown>[],
    failRegistration: false,
    loseImportResponse: false,
    loseRegistrationResponse: false,
    raceRegistration: false,
    raceSameCameraId: false,
    importError: "",
    builds: [sampleBuild()],
    statistics: new Map([[buildId, sampleStatistics()]]),
    statisticsRequests: [] as string[],
    statisticsError: "",
    delayedStatistics: new Map<string, Promise<void>>(),
    writes: [] as string[],
  };
  await page.route("**/api/**", async (route) => {
    const request = route.request();
    const path = new URL(request.url()).pathname;
    if (!["GET", "HEAD"].includes(request.method())) state.writes.push(path);
    const respond = (json: unknown, status = 200) =>
      route.fulfill({ json, status });
    if (path === "/api/auth/session") return respond(openSession);
    if (path === "/api/registry/status") return respond({ enabled: true });
    if (path === "/api/recordings/status")
      return respond({ enabled: true, materializations_enabled: enabled });
    if (path === "/api/materializations")
      return respond({
        builds: state.builds.map((build) => ({
          ...build,
          sequences: build.sequences.map((sequence) => {
            const recordingId =
              state.sources.get(
                `${build.build_id}:${sequence.split}:${sequence.sequence_id}`,
              ) || sequence.recording_id;
            return {
              ...sequence,
              recording_id: recordingId,
              camera_ids: [
                ...new Set([
                  ...sequence.camera_ids,
                  ...state.cameras
                    .filter(
                      (camera) =>
                        recordingId && camera.recording_id === recordingId,
                    )
                    .map((camera) => camera.id),
                ]),
              ],
            };
          }),
        })),
      });
    const statistics = path.match(
      /^\/api\/materializations\/([^/]+)\/statistics$/,
    );
    if (statistics) {
      state.statisticsRequests.push(statistics[1]);
      const error = state.statisticsError;
      const result = state.statistics.get(statistics[1]);
      await state.delayedStatistics.get(statistics[1]);
      return error ? respond({ error }, 503) : respond({ statistics: result });
    }
    const materialization = path.match(
      /^\/api\/materializations\/([^/]+)\/recordings$/,
    );
    if (materialization) {
      const body = request.postDataJSON();
      state.imports.push(body);
      if (state.importError) return respond({ error: state.importError }, 400);
      const key = `${materialization[1]}:${body.split}:${body.sequence_id}`;
      if (!state.sources.has(key)) {
        state.sources.set(
          key,
          String(state.sourceCopies.length + 1).padStart(32, "0"),
        );
        state.sourceCopies.push(key);
      }
      if (state.loseImportResponse) {
        state.loseImportResponse = false;
        return respond(
          { error: "Import response was lost. Retry safely." },
          503,
        );
      }
      return respond({
        recording: { id: state.sources.get(key) },
      });
    }
    if (path === "/api/registry/cameras") {
      if (request.method() === "GET")
        return respond({ cameras: state.cameras });
      state.registrations.push(request.postDataJSON());
      if (state.failRegistration) {
        state.failRegistration = false;
        return respond(
          { error: "Camera registration temporarily unavailable." },
          503,
        );
      }
      const existing = state.cameras.find(
        (camera) => camera.recording_id === request.postDataJSON().recording_id,
      );
      if (existing) return respond({ camera: existing, reused: true });
      const camera = {
        ...request.postDataJSON(),
        location: "",
        source_secret: null,
        capture_backend: "ffmpeg",
        revision: 1,
        processing_generation: 0,
        status: { phase: "disabled", message: "", observed_revision: 1 },
      };
      if (state.raceRegistration) {
        state.raceRegistration = false;
        Object.assign(camera, {
          id: state.raceSameCameraId ? camera.id : "other-tab-recording",
          name: "Already configured",
          enabled: true,
          revision: 3,
        });
        state.cameras.push(camera);
        return respond({ camera, reused: true });
      }
      state.cameras.push(camera);
      if (state.loseRegistrationResponse) {
        state.loseRegistrationResponse = false;
        return respond(
          { error: "Registration response was lost. Retry safely." },
          503,
        );
      }
      return respond({ camera, reused: false });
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
    panel
      .locator(".materialization-sequence")
      .getByText(/This sequence has irregular timestamps/),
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
  expect(state.imports).toHaveLength(2);
  expect(state.sourceCopies).toHaveLength(1);
  expect(state.cameras).toHaveLength(1);
});

test("reopening identifies existing cameras while another build of the same sequence stays selectable", async ({
  page,
}) => {
  const state = await fixture(page);
  const secondId = "b".repeat(64);
  state.builds.push(sampleBuild(secondId));
  state.statistics.set(secondId, sampleStatistics(secondId));
  const open = page.getByRole("button", {
    name: "Use materialization",
    exact: true,
  });
  await open.click();
  const panel = page.getByRole("region", { name: "Use materialization" });
  await panel.getByRole("checkbox", { name: /MOT17-02/ }).check();
  await panel.getByRole("button", { name: "Add selected recordings" }).click();
  await expect(panel).toBeHidden();
  // A prior duplicate is still reported; it must not make the sequence addable.
  state.cameras.push({ ...state.cameras[0], id: "older-duplicate" });
  await open.click();
  const first = panel.getByRole("checkbox", { name: /MOT17-02/ });
  await expect(first).toBeDisabled();
  await expect(
    panel.getByText(/Already added · mot17-02-cached, older-duplicate/),
  ).toBeVisible();
  await panel.getByRole("button", { name: "Select all", exact: true }).click();
  await expect(first).not.toBeChecked();
  await expect(panel.getByRole("checkbox", { name: /MOT17-04/ })).toBeChecked();
  await panel.getByLabel("Materialized build").selectOption(secondId);
  await expect(first).toBeEnabled();
  await first.check();
  await panel.getByRole("button", { name: "Add selected recordings" }).click();
  await expect(panel).toBeHidden();
  expect(state.sourceCopies).toEqual([
    `${buildId}:ablation:MOT17-02`,
    `${secondId}:ablation:MOT17-02`,
  ]);
  expect(state.cameras).toHaveLength(3);
  expect(state.cameras[2].id).toBe("mot17-02-cached-2");
});

test("a saved source survives closing after failed registration and is reused on reopen", async ({
  page,
}) => {
  const state = await fixture(page);
  state.failRegistration = true;
  const open = page.getByRole("button", {
    name: "Use materialization",
    exact: true,
  });
  await open.click();
  const panel = page.getByRole("region", { name: "Use materialization" });
  await panel.getByRole("checkbox", { name: /MOT17-02/ }).check();
  await panel.getByRole("button", { name: "Add selected recordings" }).click();
  await expect(panel.getByRole("alert")).toHaveText(
    "Camera registration temporarily unavailable.",
  );
  await panel.getByRole("button", { name: "Close", exact: true }).click();
  await open.click();
  await expect(
    panel.getByText("Saved source · Ready to add without copying again", {
      exact: true,
    }),
  ).toBeVisible();
  const first = panel.getByRole("checkbox", { name: /MOT17-02/ });
  await expect(first).toBeEnabled();
  await first.check();
  await panel.getByRole("button", { name: "Add selected recordings" }).click();
  await expect(panel).toBeHidden();
  expect(state.imports).toHaveLength(2);
  expect(state.sourceCopies).toHaveLength(1);
  expect(state.cameras).toHaveLength(1);
  expect(state.cameras[0].recording_id).toBe(
    state.sources.get(`${buildId}:ablation:MOT17-02`),
  );
});

test("retrying a lost import response reuses the published source", async ({
  page,
}) => {
  const state = await fixture(page);
  state.loseImportResponse = true;
  await page
    .getByRole("button", { name: "Use materialization", exact: true })
    .click();
  const panel = page.getByRole("region", { name: "Use materialization" });
  await panel.getByRole("checkbox", { name: /MOT17-02/ }).check();
  await panel.getByRole("button", { name: "Add selected recordings" }).click();
  await expect(panel.getByRole("alert")).toHaveText(
    "Import response was lost. Retry safely.",
  );
  expect(state.cameras).toHaveLength(0);
  await panel.getByRole("button", { name: "Add selected recordings" }).click();
  await expect(panel).toBeHidden();
  expect(state.imports).toHaveLength(2);
  expect(state.sourceCopies).toHaveLength(1);
  expect(state.cameras).toHaveLength(1);
});

test("retrying a lost camera response refreshes registration and reports reuse", async ({
  page,
}) => {
  const state = await fixture(page);
  state.loseRegistrationResponse = true;
  await page
    .getByRole("button", { name: "Use materialization", exact: true })
    .click();
  const panel = page.getByRole("region", { name: "Use materialization" });
  await panel.getByRole("checkbox", { name: /MOT17-02/ }).check();
  await panel.getByRole("button", { name: "Add selected recordings" }).click();
  await expect(panel.getByRole("alert")).toHaveText(
    "Registration response was lost. Retry safely.",
  );
  await panel.getByRole("button", { name: "Add selected recordings" }).click();
  await expect(panel).toBeHidden();
  await expect(
    page.getByRole("status").filter({ hasText: "Already added." }),
  ).toBeVisible();
  expect(state.imports).toHaveLength(2);
  expect(state.sourceCopies).toHaveLength(1);
  expect(state.registrations).toHaveLength(1);
  expect(state.cameras).toHaveLength(1);
  await expect(
    page
      .getByRole("region", { name: "Registered cameras" })
      .locator(".camera-registry-item"),
  ).toHaveCount(1);
});

for (const sameId of [false, true]) {
  test(`a concurrent registration returns the canonical camera (${sameId ? "same" : "different"} ID)`, async ({
    page,
  }) => {
    const state = await fixture(page);
    state.raceRegistration = true;
    state.raceSameCameraId = sameId;
    await page
      .getByRole("button", { name: "Use materialization", exact: true })
      .click();
    const panel = page.getByRole("region", { name: "Use materialization" });
    await panel.getByRole("checkbox", { name: /MOT17-02/ }).check();
    await panel
      .getByRole("button", { name: "Add selected recordings" })
      .click();
    await expect(panel).toBeHidden();
    await expect(
      page.getByRole("status").filter({ hasText: "Already added." }),
    ).toBeVisible();
    const cameras = page.getByRole("region", { name: "Registered cameras" });
    await expect(cameras.locator(".camera-registry-item")).toHaveCount(1);
    await expect(
      cameras.getByRole("button", { name: /Already configured/ }),
    ).toHaveClass("selected");
    expect(state.cameras).toHaveLength(1);
    expect(state.cameras[0]).toMatchObject({
      enabled: true,
      revision: 3,
      name: "Already configured",
    });
    expect(state.registrations).toHaveLength(1);
    expect(state.sourceCopies).toHaveLength(1);
    await page
      .getByRole("button", { name: "Use materialization", exact: true })
      .click();
    await expect(
      panel.getByRole("checkbox", { name: /MOT17-02/ }),
    ).toBeDisabled();
    await expect(
      panel.getByText(`Already added · ${state.cameras[0].id}`, {
        exact: true,
      }),
    ).toBeVisible();
  });
}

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

test("selected build statistics explain cache contents and each sequence on mobile", async ({
  page,
}) => {
  await page.setViewportSize({ width: 390, height: 844 });
  const state = await fixture(page);
  expect(state.statisticsRequests).toEqual([]);
  await page
    .getByRole("button", { name: "Use materialization", exact: true })
    .click();
  const panel = page.getByRole("region", {
    name: "Use materialization",
    exact: true,
  });
  const summary = panel.getByRole("region", {
    name: "Build statistics",
    exact: true,
  });
  await expect(summary).toBeVisible();
  const metric = (name: string) =>
    summary.locator(".materialization-metrics > div").filter({
      has: page.getByText(name, { exact: true }),
    });
  await expect(metric("Frames")).toContainText("668");
  await expect(metric("Detections")).toContainText("21,500");
  await expect(metric("Embeddings")).toContainText("21,500");
  await expect(metric("Embeddings")).toContainText("3,584 dimensions");
  await expect(metric("Cache size")).toContainText("10 MiB");
  await expect(metric("Playable sequences")).toContainText("2 / 3");
  await expect(
    summary.getByText(
      /Cache size excludes source images, model weights and database results/,
    ),
  ).toBeVisible();
  await expect(
    summary.getByText(
      /Source FPS controls playback timing, not processing speed/,
    ),
  ).toBeVisible();
  await expect(
    panel.getByRole("checkbox", { name: /MOT17-02.*Source FPS: 30/ }),
  ).toBeEnabled();
  await summary
    .getByText("Build and sequence details", { exact: true })
    .click();
  await expect(
    summary.getByText("yolox_x_MOT17_ablation.pt", { exact: true }),
  ).toBeVisible();
  await expect(
    summary.getByText("lmbn_n_duke.pt", { exact: true }),
  ).toBeVisible();
  await expect(
    summary.getByText(
      /Frame metadata 1 MiB · Detections 2 MiB · Embeddings 7 MiB · Masks 0 B/,
    ),
  ).toBeVisible();
  const table = summary.getByRole("table", { name: "Detections per sequence" });
  const first = table
    .getByRole("row")
    .filter({ has: page.getByRole("rowheader", { name: /MOT17-02/ }) });
  await expect(
    first.getByRole("cell", { name: "9,000", exact: true }),
  ).toBeVisible();
  await expect(
    first.getByRole("cell", { name: "30.1 / 75", exact: true }),
  ).toBeVisible();
  await expect(first).toContainText("1,920 × 1,080");
  await expect(first).toContainText("Source FPS: 30 · 10 s");
  const unavailable = table
    .getByRole("row")
    .filter({ has: page.getByRole("rowheader", { name: /MOT17-05/ }) });
  await expect(unavailable).toContainText("Unavailable");
  await expect(unavailable).toContainText(
    "Source FPS: Unknown · Duration unavailable",
  );
  await expect(
    summary.getByText(
      /An object detected in several frames is counted once per frame/,
    ),
  ).toBeVisible();
  await expect(
    summary.getByRole("region", { name: "Sequence statistics" }),
  ).toHaveAttribute("tabindex", "0");
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= window.innerWidth,
    ),
  ).toBe(true);
  expect(state.statisticsRequests).toEqual([buildId]);
  expect(state.writes).toEqual([]);
});

test("switching builds ignores late statistics from the previous selection", async ({
  page,
}) => {
  // Simulate a fetch implementation that completes after its signal is aborted,
  // so this checks the stale-response guard as well as native cancellation.
  await page.addInitScript(() => {
    const original = window.fetch;
    window.fetch = (input, options) =>
      original(
        input,
        String(input).endsWith("/statistics")
          ? { ...options, signal: undefined }
          : options,
      );
  });
  const state = await fixture(page);
  const secondId = "b".repeat(64);
  state.builds.push({
    ...sampleBuild(secondId),
    has_embeddings: false,
    experiment: "second-build",
  });
  state.statistics.set(secondId, {
    ...sampleStatistics(secondId),
    detection_count: 700,
    embedding_count: 0,
    embedding_dimension: null,
  });
  let release!: () => void;
  state.delayedStatistics.set(
    buildId,
    new Promise<void>((resolve) => {
      release = resolve;
    }),
  );
  await page
    .getByRole("button", { name: "Use materialization", exact: true })
    .click();
  const panel = page.getByRole("region", {
    name: "Use materialization",
    exact: true,
  });
  await expect(
    panel
      .getByRole("status", { name: "" })
      .filter({ hasText: "Loading build statistics" }),
  ).toBeVisible();
  await expect.poll(() => state.statisticsRequests).toEqual([buildId]);
  await panel.getByLabel("Materialized build").selectOption(secondId);
  const summary = panel.getByRole("region", { name: "Build statistics" });
  await expect(summary.locator(".materialization-metrics")).toContainText(
    "700",
  );
  const late = page.waitForResponse((response) =>
    response.url().endsWith(`/${buildId}/statistics`),
  );
  release();
  await late;
  await page.evaluate(() => new Promise(requestAnimationFrame));
  await expect(summary.locator(".materialization-metrics")).toContainText(
    "700",
  );
  await expect(summary.locator(".materialization-metrics")).not.toContainText(
    "21,500",
  );
  await expect(
    panel.getByText("Loading build statistics…", { exact: true }),
  ).toHaveCount(0);
  expect(state.statisticsRequests).toEqual([buildId, secondId]);
  expect(state.writes).toEqual([]);
});

test("statistics errors allow selection and a read-only retry", async ({
  page,
}) => {
  const state = await fixture(page);
  state.statisticsError = "Statistics scan is temporarily unavailable.";
  await page
    .getByRole("button", { name: "Use materialization", exact: true })
    .click();
  const panel = page.getByRole("region", {
    name: "Use materialization",
    exact: true,
  });
  await expect(
    panel.getByRole("status").filter({ hasText: "Statistics unavailable:" }),
  ).toContainText(state.statisticsError);
  await panel.getByRole("checkbox", { name: /MOT17-02/ }).check();
  await expect(
    panel.getByRole("button", { name: "Add selected recordings" }),
  ).toBeEnabled();
  state.statisticsError = "";
  await panel.getByRole("button", { name: "Retry statistics" }).click();
  await expect(
    panel.getByRole("region", { name: "Build statistics" }),
  ).toBeVisible();
  await expect(
    panel.getByRole("button", { name: "Retry statistics" }),
  ).toHaveCount(0);
  await expect(panel.getByRole("checkbox", { name: /MOT17-02/ })).toBeChecked();
  expect(state.statisticsRequests).toEqual([buildId, buildId]);
  expect(state.writes).toEqual([]);
});

test("detection-only builds show zero counts without inventing embeddings or rates", async ({
  page,
}) => {
  const state = await fixture(page);
  state.builds[0].has_embeddings = false;
  const statistics = sampleStatistics();
  Object.assign(statistics, {
    detection_count: 0,
    embedding_count: 0,
    embedding_dimension: null,
    reid: null,
    mean_detections_per_frame: 0,
    max_detections_per_frame: 0,
    empty_frame_count: 668,
  });
  statistics.sequences = statistics.sequences.map((sequence) => ({
    ...sequence,
    detection_count: 0,
    mean_detections_per_frame: 0,
    max_detections_per_frame: 0,
    empty_frame_count: sequence.frame_count,
  }));
  state.statistics.set(buildId, statistics);
  await page
    .getByRole("button", { name: "Use materialization", exact: true })
    .click();
  const panel = page.getByRole("region", {
    name: "Use materialization",
    exact: true,
  });
  const summary = panel.getByRole("region", { name: "Build statistics" });
  await expect(summary.getByText("Not stored", { exact: true })).toBeVisible();
  await summary
    .getByText("Build and sequence details", { exact: true })
    .click();
  await expect(
    summary.getByText("0 mean · 0 peak", { exact: true }),
  ).toBeVisible();
  await expect(summary.getByText("None", { exact: true })).toBeVisible();
  await expect(
    panel.getByRole("checkbox", { name: /MOT17-05/ }),
  ).toBeDisabled();
  await expect(summary).not.toContainText(
    /NaN|Infinity|inference FPS|processing FPS/,
  );
  expect(state.writes).toEqual([]);
});

test("an empty build keeps zero statistics and disables import", async ({
  page,
}) => {
  const state = await fixture(page);
  state.builds[0].sequences = [];
  state.builds[0].has_embeddings = false;
  state.statistics.set(buildId, {
    ...sampleStatistics(),
    frame_count: 0,
    detection_count: 0,
    embedding_count: 0,
    embedding_dimension: null,
    cache_size_bytes: 0,
    sequences: [],
  });
  await page
    .getByRole("button", { name: "Use materialization", exact: true })
    .click();
  const panel = page.getByRole("region", {
    name: "Use materialization",
    exact: true,
  });
  const summary = panel.getByRole("region", { name: "Build statistics" });
  await expect(summary.getByText("0 / 0", { exact: true })).toBeVisible();
  await expect(summary.getByText("0 B", { exact: true })).toBeVisible();
  await expect(
    panel.getByText("This build contains no sequences.", { exact: true }),
  ).toBeVisible();
  await expect(
    panel.getByRole("button", { name: "Select all", exact: true }),
  ).toBeDisabled();
  await expect(
    panel.getByRole("button", { name: "Add selected recordings" }),
  ).toBeDisabled();
  expect(state.writes).toEqual([]);
});
