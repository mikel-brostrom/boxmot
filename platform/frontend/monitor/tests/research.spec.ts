import { expect, test } from "@playwright/test";
import type { Page } from "@playwright/test";
import { mkdtemp, mkdir, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { openSession } from "./session";
import type {
  ResearchDataset,
  ResearchJob,
  ResearchProfile,
} from "../src/research";

const experiment = "mot17/ablation-yolox-lmbn";
const dataset: ResearchDataset = {
  id: "ds-1",
  name: "MOT17",
  version: 1,
  created_at: "2026-12-20",
  splits: ["train", "val", "test"],
  sequences: [
    {
      recording_id: "rec-1",
      name: "MOT17-02",
      split: "train",
      has_ground_truth: true,
      frame_count: 600,
    },
    {
      recording_id: "rec-2",
      name: "MOT17-04",
      split: "val",
      has_ground_truth: false,
      frame_count: 900,
    },
    {
      recording_id: "rec-3",
      name: "MOT17-05",
      split: "test",
      has_ground_truth: true,
      frame_count: 300,
    },
  ],
};
const cache: ResearchJob = {
  id: "cache-1",
  dataset_id: "ds-1",
  kind: "materialize",
  state: "succeeded",
  created_at: "2026-12-20",
  settings: { experiment, split: "train", tracker: "bytetrack" },
  progress: {},
  result: { reused: true },
};
const evaluation: ResearchJob = {
  ...cache,
  id: "eval-1",
  kind: "evaluate",
  result: {
    metrics: { HOTA: 64.93, IDF1: 77.5 },
    profile: { tracker: "bytetrack" },
    mlflow: {
      state: "logged",
      url: "https://mlflow.example/#/experiments/1/runs/2",
    },
  },
};

async function fixture(page: Page) {
  const state = {
    enabled: true,
    statusFailure: false,
    listFailure: false,
    loseJobResponse: false,
    loseDatasetResponse: false,
    datasets: [dataset],
    jobs: [cache, evaluation],
    profiles: [] as ResearchProfile[],
    writes: [] as { path: string; body: Record<string, unknown> }[],
    keys: new Set<string>(),
  };
  await page.route("**/api/**", async (route) => {
    const request = route.request();
    const path = new URL(request.url()).pathname;
    const reply = (json: unknown, status = 200) =>
      route.fulfill({ json, status });
    if (path === "/api/auth/session") return reply(openSession);
    if (path === "/api/research/status")
      return reply(
        state.statusFailure
          ? { error: "Unavailable" }
          : {
              enabled: state.enabled,
              mlflow_ui_url: "https://mlflow.example/",
              experiments: [experiment],
              max_trials: 3,
              trackers: ["bytetrack", "botsort"],
            },
        state.statusFailure ? 503 : 200,
      );
    if (request.method() === "POST" && path.startsWith("/api/research/")) {
      const body = request.postDataJSON();
      state.writes.push({ path, body });
      const key = String(body.request_id || "");
      const duplicate = key && state.keys.has(key);
      if (key) state.keys.add(key);
      if (path === "/api/research/jobs") {
        if (!duplicate)
          state.jobs = [
            {
              ...cache,
              id: `job-${state.jobs.length}`,
              state: "queued",
              dataset_id: body.dataset_id,
              kind: body.kind,
              settings: body,
              result: null,
            },
            ...state.jobs,
          ];
        if (state.loseJobResponse) {
          state.loseJobResponse = false;
          return route.abort("failed");
        }
        return reply({ job: state.jobs[0] });
      }
      if (path === "/api/research/datasets") {
        if (!duplicate)
          state.datasets = [
            {
              ...dataset,
              id: "ds-new",
              name: body.name,
              sequences: body.sequences.map(
                (sequence: Record<string, unknown>) => ({
                  ...sequence,
                  has_ground_truth: Boolean(sequence.ground_truth),
                  frame_count: 600,
                }),
              ),
              version: 2,
            },
            ...state.datasets,
          ];
        if (state.loseDatasetResponse) {
          state.loseDatasetResponse = false;
          return route.abort("failed");
        }
        return reply({ dataset: state.datasets[0] });
      }
      if (path.endsWith("/cancel")) {
        state.jobs = state.jobs.map((job) =>
          path.includes(job.id) ? { ...job, state: "cancelling" } : job,
        );
        return reply({ cancelled: true });
      }
      if (path === "/api/research/profiles") {
        state.profiles = [
          {
            id: "profile-1",
            name: body.name,
            version: 1,
            job_id: body.job_id,
            settings: { tracker: "bytetrack" },
            created_at: "2026-12-20",
          },
        ];
        return reply({ profile: state.profiles[0] });
      }
      throw new Error(`Unexpected write ${path}`);
    }
    if (path.startsWith("/api/research/") && state.listFailure)
      return reply({ error: "Unavailable" }, 503);
    if (path === "/api/research/datasets")
      return reply({ datasets: state.datasets });
    if (path === "/api/research/jobs") return reply({ jobs: state.jobs });
    if (path === "/api/research/profiles")
      return reply({ profiles: state.profiles });
    if (path === "/api/recordings")
      return reply({
        recordings: [
          {
            id: "rec-1",
            name: "MOT17-02",
            state: "ready",
            frame_count: 600,
            referenced: true,
          },
          {
            id: "rec-2",
            name: "MOT17-04",
            state: "ready",
            frame_count: 900,
            referenced: true,
          },
          {
            id: "partial",
            name: "Unfinished upload",
            state: "uploading",
            referenced: false,
          },
          {
            id: "orphan",
            name: "Unregistered upload",
            state: "ready",
            referenced: false,
          },
        ],
      });
    if (path.endsWith("/status")) return reply({ enabled: false });
    return reply({ cameras: [], groups: [] });
  });
  return state;
}
async function section(page: Page, name: string) {
  await page
    .getByRole("navigation", { name: "Research sections" })
    .getByRole("button", { name, exact: true })
    .click();
}

test("Research remains opt-in and disabled direct links never load research data", async ({
  page,
}) => {
  const state = await fixture(page);
  state.enabled = false;
  await page.goto("/");
  await expect(
    page
      .getByRole("navigation", { name: "Main navigation" })
      .getByRole("link", { name: "Research", exact: true }),
  ).toHaveCount(0);
  await page.goto("/#research");
  await expect(
    page.getByText("Research is disabled for this deployment.", {
      exact: false,
    }),
  ).toBeVisible();
  expect(state.writes).toEqual([]);
});
test("Research availability failures leave Operations usable and allow a deliberate retry", async ({
  page,
}) => {
  const state = await fixture(page);
  state.statusFailure = true;
  await page.goto("/#research");
  await expect(
    page.getByRole("alert").filter({ hasText: "Could not check Research" }),
  ).toBeVisible();
  await expect(
    page.getByRole("link", { name: "Live view", exact: true }),
  ).toBeVisible();
  state.statusFailure = false;
  await page.getByRole("button", { name: "Retry Research connection" }).click();
  await expect(
    page.getByRole("heading", { name: "Dataset versions" }),
  ).toBeVisible();
});
test("multiple recordings register a version with explicit splits and no annotation assumption", async ({
  page,
}) => {
  const state = await fixture(page);
  await page.goto("/#research");
  await expect(
    page.getByRole("checkbox", { name: "Include Unfinished upload" }),
  ).toHaveCount(0);
  await expect(
    page.getByRole("checkbox", { name: "Include Unregistered upload" }),
  ).toHaveCount(0);
  await page.getByLabel("Dataset name", { exact: true }).fill("MOT17 study");
  await page.getByRole("checkbox", { name: "Include MOT17-02" }).check();
  await page.getByRole("checkbox", { name: "Include MOT17-04" }).check();
  await page
    .getByLabel("Split for MOT17-04", { exact: true })
    .selectOption("val");
  await page.getByRole("button", { name: "Register dataset version" }).click();
  await expect(
    page.getByRole("status").filter({ hasText: "Dataset version registered" }),
  ).toBeVisible();
  const body = state.writes[0].body;
  expect(body.request_id).toBeTruthy();
  expect(body.sequences).toEqual([
    { recording_id: "rec-1", name: "MOT17-02", split: "train" },
    { recording_id: "rec-2", name: "MOT17-04", split: "val" },
  ]);
});
test("registration retry keeps the original request key after a lost response", async ({
  page,
}) => {
  const state = await fixture(page);
  state.loseDatasetResponse = true;
  await page.goto("/#research");
  await page.getByLabel("Dataset name", { exact: true }).fill("MOT17 study");
  await page.getByRole("checkbox", { name: "Include MOT17-02" }).check();
  await page.getByRole("button", { name: "Register dataset version" }).click();
  await expect(page.getByRole("alert")).toBeVisible();
  await page.getByRole("button", { name: "Register dataset version" }).click();
  await expect(
    page.getByRole("status").filter({ hasText: "Dataset version registered" }),
  ).toBeVisible();
  expect(state.writes[0].body.request_id).toEqual(
    state.writes[1].body.request_id,
  );
  expect(state.datasets).toHaveLength(2);
});
test("compatible cached materializations are reused and uncertain launches are idempotent", async ({
  page,
}) => {
  const state = await fixture(page);
  state.loseJobResponse = true;
  await page.goto("/#research");
  await section(page, "Experiments");
  await page.getByRole("button", { name: "Start evaluation" }).click();
  await expect(page.getByRole("alert")).toBeVisible();
  await page.getByRole("button", { name: "Start evaluation" }).click();
  await expect(
    page.getByRole("status").filter({ hasText: "Experiment queued" }),
  ).toBeVisible();
  expect(state.writes[0].body.request_id).toEqual(
    state.writes[1].body.request_id,
  );
  expect(state.writes[0].body.materialization_job_id).toBe("cache-1");
  expect(state.jobs).toHaveLength(3);
  const running = page.getByRole("article", {
    name: "evaluate job-2",
    exact: true,
  });
  await running.getByRole("button", { name: "Cancel job" }).click();
  await expect(
    running.getByRole("button", { name: "Cancelling…" }),
  ).toBeDisabled();
});
test("evaluation requires annotations and a matching cache; tuning keeps test data held out", async ({
  page,
}) => {
  const state = await fixture(page);
  state.jobs.push({
    ...cache,
    id: "cache-test",
    settings: { ...cache.settings, split: "test" },
  });
  await page.goto("/#research");
  await section(page, "Experiments");
  await page
    .getByRole("combobox", { name: "Dataset split", exact: true })
    .selectOption("val");
  await expect(
    page.getByRole("button", { name: "Start evaluation" }),
  ).toBeDisabled();
  await expect(
    page.getByText("This split is missing ground truth.", { exact: false }),
  ).toBeVisible();
  await page
    .getByRole("combobox", { name: "Dataset split", exact: true })
    .selectOption("test");
  await expect(
    page.getByRole("button", { name: "Start evaluation" }),
  ).toBeEnabled();
  await page
    .getByRole("combobox", { name: "Method", exact: true })
    .selectOption("tune");
  await expect(
    page.getByRole("button", { name: "Start tuning" }),
  ).toBeDisabled();
  await expect(
    page.getByRole("alert").filter({ hasText: "Keep the test split" }),
  ).toBeVisible();
  expect(state.writes).toEqual([]);
});
test("successful results show metrics and safe MLflow links and save profiles without camera writes", async ({
  page,
}) => {
  const state = await fixture(page);
  await page.goto("/#research");
  await section(page, "Experiments");
  const run = page.getByRole("article", {
    name: "evaluate eval-1",
    exact: true,
  });
  await expect(run.getByText("HOTA", { exact: true })).toBeVisible();
  await expect(run.getByText("64.93", { exact: true })).toBeVisible();
  await expect(
    run.getByRole("link", { name: "Open in MLflow" }),
  ).toHaveAttribute("href", "https://mlflow.example/#/experiments/1/runs/2");
  await run.getByRole("button", { name: "Save processing profile" }).click();
  await run.getByLabel("Profile name", { exact: true }).fill("MOT17 accuracy");
  await run.getByRole("button", { name: "Save profile version" }).click();
  await section(page, "Profiles");
  await expect(
    page.getByText("MOT17 accuracy · version 1", { exact: true }),
  ).toBeVisible();
  expect(state.writes.map((write) => write.path)).toEqual([
    "/api/research/profiles",
  ]);
});
test("polling errors preserve results and expose retry rather than stale success", async ({
  page,
}) => {
  const state = await fixture(page);
  await page.goto("/#research");
  await section(page, "Experiments");
  await expect(page.getByText("64.93", { exact: true })).toBeVisible();
  state.listFailure = true;
  await expect(
    page.getByRole("alert").filter({ hasText: "Could not refresh Research" }),
  ).toBeVisible({ timeout: 10000 });
  await expect(page.getByText("64.93", { exact: true })).toBeVisible();
  state.listFailure = false;
  await page.getByRole("button", { name: "Retry Research data" }).click();
  await expect(
    page.getByRole("alert").filter({ hasText: "Could not refresh Research" }),
  ).toHaveCount(0);
});
test("mobile Research navigation and keyboard controls remain reachable", async ({
  page,
}) => {
  await fixture(page);
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto("/");
  await page.getByRole("button", { name: "Menu", exact: true }).click();
  await page.getByRole("link", { name: "Research", exact: true }).click();
  await expect(page.getByRole("heading", { level: 1 })).toHaveText("Research");
  await expect(page.getByRole("heading", { level: 1 })).toBeFocused();
  const experiments = page
    .getByRole("navigation", { name: "Research sections" })
    .getByRole("button", { name: "Experiments" });
  await experiments.focus();
  await page.keyboard.press("Enter");
  await expect(
    page.getByRole("heading", { name: "Run an experiment" }),
  ).toBeVisible();
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= window.innerWidth,
    ),
  ).toBe(true);
});

test("MOT folder annotations are mapped to exact sequence names and only selected files are sent", async ({
  page,
}) => {
  const state = await fixture(page);
  const directory = await mkdtemp(
    join(tmpdir(), "boxmot-research-annotations-"),
  );
  const gt = "1,1,1,2,20,40,1,1,1\n";
  try {
    for (const sequence of ["MOT17-02", "MOT17-04"]) {
      await mkdir(join(directory, "train", sequence, "gt"), {
        recursive: true,
      });
      await writeFile(join(directory, "train", sequence, "gt", "gt.txt"), gt);
    }
    await writeFile(join(directory, "ignored.txt"), "not an annotation");
    await page.goto("/#research");
    await page
      .getByLabel("Dataset name", { exact: true })
      .fill("Annotated MOT17");
    await page.getByRole("checkbox", { name: "Include MOT17-02" }).check();
    await page
      .getByLabel("Ground-truth folder (optional)")
      .setInputFiles(directory);
    await expect(
      page.getByLabel("Ground truth for MOT17-02", { exact: true }),
    ).toHaveValue(/train\/MOT17-02\/gt\/gt.txt$/);
    await page
      .getByRole("button", { name: "Register dataset version" })
      .click();
    await expect(
      page
        .getByRole("status")
        .filter({ hasText: "Dataset version registered" }),
    ).toBeVisible();
    expect(state.writes[0].body.sequences).toEqual([
      {
        recording_id: "rec-1",
        name: "MOT17-02",
        split: "train",
        ground_truth: gt,
      },
    ]);
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});

test("materializations queue with explicit configuration and show bounded processing progress", async ({
  page,
}) => {
  const state = await fixture(page);
  state.jobs.push({
    ...cache,
    id: "cache-running",
    state: "running",
    progress: { completed: 25, total: 100, message: "Detecting frames" },
    result: null,
  });
  await page.goto("/#research");
  await section(page, "Materializations");
  await expect(
    page.getByRole("progressbar", { name: "Progress for cache-running" }),
  ).toHaveAttribute("value", "0.25");
  await expect(
    page.getByText("Detecting frames · 25%", { exact: true }),
  ).toBeVisible();
  await page
    .getByRole("button", { name: "Create or reuse materialization" })
    .click();
  await expect(
    page.getByRole("status").filter({ hasText: "Materialization queued" }),
  ).toBeVisible();
  expect(state.writes[0].body).toMatchObject({
    dataset_id: "ds-1",
    kind: "materialize",
    experiment,
    tracker: "bytetrack",
    split: "train",
  });
  expect(state.writes[0].body.materialization_job_id).toBeUndefined();
});

test("tuning submits trial settings and discloses partial failures alongside successful metrics", async ({
  page,
}) => {
  const state = await fixture(page);
  state.jobs.push({
    ...evaluation,
    id: "tune-partial",
    kind: "tune",
    result: {
      ...evaluation.result,
      warnings: ["1 of 2 trials completed; 1 failed."],
      trial_counts: { requested: 2, completed: 1, failed: 1 },
    },
  });
  await page.goto("/#research");
  await section(page, "Experiments");
  await expect(
    page.getByText("1 of 2 trials completed; 1 failed.", { exact: true }),
  ).toBeVisible();
  await page
    .getByRole("combobox", { name: "Method", exact: true })
    .selectOption("tune");
  await expect(page.getByLabel("Trials", { exact: true })).toHaveValue("3");
  await page.getByLabel("Trials", { exact: true }).fill("3");
  await page.getByLabel("Random seed", { exact: true }).fill("42");
  await page.getByRole("button", { name: "Start tuning" }).click();
  await expect(
    page.getByRole("status").filter({ hasText: "Experiment queued" }),
  ).toBeVisible();
  expect(state.writes[0].body).toMatchObject({
    kind: "tune",
    n_trials: 3,
    seed: 42,
    materialization_job_id: "cache-1",
  });
  await page.screenshot({
    path: "/tmp/boxmot-research-workspace.png",
    fullPage: true,
  });
});
