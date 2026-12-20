import { expect, test, type Page } from "@playwright/test";
import { openWorkspace } from "./navigation";
import { openSession } from "./session";
import type { RegisteredCamera } from "../src/Cameras";
import type { RecordingRun } from "../src/recordingPlayback";

const recording: RegisteredCamera = {
  id: "mot17-04",
  name: "MOT17-04",
  location: "",
  source_type: "recording",
  recording_id: "recording-04",
  source_secret: null,
  capture_backend: "ffmpeg",
  enabled: true,
  revision: 1,
  processing_generation: 1,
  status: { phase: "ready", message: "", observed_revision: 1 },
};
const baseRun: RecordingRun = {
  id: "run-1",
  camera_id: recording.id,
  recording_id: recording.recording_id!,
  state: "processing",
  created_at: "2026-12-12T12:00:00Z",
  finished_at: null,
  processed_frames: 100,
  frame_count: 1200,
  fps: 30,
  duration_s: 40,
  width: 640,
  height: 480,
  settings: { processing_generation: 1 },
};

async function fixture(
  page: Page,
  initial: Partial<RecordingRun> = {},
  enabled = true,
) {
  await page.clock.install();
  const state = {
    camera: { ...recording, enabled },
    runs: [{ ...baseRun, ...initial }],
    writes: [] as Record<string, unknown>[],
    failed: false,
    polls: 0,
    errors: [] as string[],
  };
  page.on("pageerror", (error) => state.errors.push(error.message));
  await page.route("**/api/**", async (route) => {
    const request = route.request();
    const path = new URL(request.url()).pathname;
    const respond = (json: unknown, status = 200) =>
      route.fulfill({ json, status });
    if (path === "/api/auth/session") return respond(openSession);
    if (path === "/api/registry/status") return respond({ enabled: true });
    if (path === "/api/registry/cameras")
      return respond({ cameras: [state.camera] });
    if (
      path === `/api/registry/cameras/${recording.id}` &&
      request.method() === "POST"
    ) {
      const body = request.postDataJSON();
      state.writes.push(body);
      if (body.action === "process") {
        state.camera = {
          ...state.camera,
          enabled: true,
          revision: state.camera.revision + 1,
          processing_generation: state.camera.processing_generation! + 1,
          status: {
            phase: "queued",
            message: "",
            observed_revision: state.camera.revision + 1,
            processing_generation: state.camera.processing_generation! + 1,
          },
        };
      } else {
        state.camera = {
          ...state.camera,
          enabled: body.enabled,
          revision: state.camera.revision + 1,
          status: {
            ...state.camera.status,
            phase: body.enabled ? "queued" : "disabled",
            observed_revision: state.camera.revision + 1,
          },
        };
      }
      return respond({ camera: state.camera });
    }
    if (path === "/api/cameras")
      return respond({
        cameras: [
          {
            ...state.camera,
            provisioning: state.camera.status,
            // Deliberately stale worker state must not overwrite new-run progress.
            status: "completed",
            health: null,
            archive: null,
          },
        ],
      });
    if (path === `/api/cameras/${recording.id}/recording-runs`) {
      state.polls++;
      return state.failed
        ? respond({ error: "Unavailable" }, 503)
        : respond({ runs: state.runs });
    }
    if (path.endsWith("/frame")) return respond({ frame: null });
    if (path === "/api/registry/groups" || path === "/api/camera-groups")
      return respond({ groups: [] });
    if (path === "/api/incidents/summary")
      return respond({ needs_review: 0, cameras: {} });
    if (path === "/api/incidents/events") return respond({ events: [] });
    if (path === "/api/association/status")
      return respond({ available: false, status: "disabled", groups: [] });
    if (path.endsWith("/status")) return respond({ enabled: false });
    return respond({}, 404);
  });
  await page.goto("/#cameras");
  await openWorkspace(page, "Cameras");
  await page.locator(".camera-registry-list button").click();
  await expect(
    page.getByRole("progressbar", {
      name: `Selected recording processing progress for ${recording.id}`,
    }),
  ).toHaveAttribute("value", String(state.runs[0].processed_frames));
  return state;
}
const workload = (page: Page) =>
  page.getByRole("region", { name: "Camera workload" });
const bar = (page: Page) => workload(page).getByRole("progressbar");
async function poll(page: Page, state: { polls: number }) {
  const before = state.polls;
  await page.clock.runFor(4100);
  await expect.poll(() => state.polls).toBeGreaterThan(before);
}

for (const [name, delta, low, high] of [
  ["faster", 600, 30, 200],
  ["slower", 4, 0.1, 2],
] as const) {
  test(`processing progress measures ${name} than source FPS using saved frames and wall time`, async ({
    page,
  }) => {
    const state = await fixture(page);
    await expect(bar(page)).toHaveAttribute("max", "1200");
    await expect(bar(page)).toHaveAttribute(
      "aria-valuetext",
      "Processing: 100 of 1,200 frames, 8%",
    );
    expect(state.writes).toEqual([]);
    state.runs = [{ ...state.runs[0], processed_frames: 100 + delta }];
    await poll(page, state);
    await expect(bar(page)).toHaveAttribute("value", String(100 + delta));
    const rate = workload(page).locator(".recording-progress-rate");
    await expect(rate).toContainText("frames/s processing");
    const measured = Number((await rate.innerText()).split(" ")[0]);
    expect(measured).toBeGreaterThan(low);
    expect(measured).toBeLessThan(high);
    await expect(workload(page)).toContainText(
      "Source FPS sets playback speed and recording timestamps, not processing speed.",
    );
    expect(state.errors).toEqual([]);
  });
}

test("run again resets progress while old results remain available, then distinguishes finalizing from completed", async ({
  page,
}) => {
  const state = await fixture(page, {
    state: "completed",
    processed_frames: 1200,
  });
  await workload(page)
    .getByRole("button", { name: "Run again", exact: true })
    .click();
  await expect(bar(page)).toHaveAttribute("value", "0");
  await expect(bar(page)).toHaveAttribute(
    "aria-valuetext",
    "Queued: 0 of 1,200 frames, 0%",
  );
  await expect(
    workload(page).getByRole("button", { name: "Play saved results" }),
  ).toBeEnabled();
  await expect(
    workload(page).getByRole("button", {
      name: "Cancel queued processing",
      exact: true,
    }),
  ).toHaveCount(1);
  expect(state.writes).toEqual([{ action: "process", revision: 1 }]);
  state.runs = [
    {
      ...baseRun,
      id: "run-2",
      processed_frames: 12,
      settings: { processing_generation: 2 },
    },
    ...state.runs,
  ];
  await poll(page, state);
  await expect(bar(page)).toHaveAttribute(
    "aria-valuetext",
    "Processing: 12 of 1,200 frames, 1%",
  );
  state.runs = [
    { ...state.runs[0], processed_frames: 1200 },
    ...state.runs.slice(1),
  ];
  await poll(page, state);
  await expect(bar(page)).toHaveAttribute(
    "aria-valuetext",
    "Finalizing results: 1,200 of 1,200 frames, 100%",
  );
  state.runs = [
    { ...state.runs[0], state: "completed" },
    ...state.runs.slice(1),
  ];
  await poll(page, state);
  await expect(bar(page)).toHaveAttribute(
    "aria-valuetext",
    "Completed: 1,200 of 1,200 frames, 100%",
  );
  await expect(
    workload(page).getByRole("button", { name: "Run again", exact: true }),
  ).toBeEnabled();
  expect(state.errors).toEqual([]);
});

test("partial and failed runs retain honest progress through polling failure and recovery", async ({
  page,
}) => {
  const state = await fixture(
    page,
    { state: "interrupted", processed_frames: 300 },
    false,
  );
  await expect(bar(page)).toHaveAttribute(
    "aria-valuetext",
    "Interrupted: 300 of 1,200 frames, 25%",
  );
  await expect(workload(page)).toContainText("Saved frames remain playable.");
  state.failed = true;
  await poll(page, state);
  await expect(bar(page)).toHaveAttribute(
    "aria-valuetext",
    "Progress unavailable: 300 of 1,200 frames, 25%",
  );
  state.failed = false;
  state.runs = [{ ...state.runs[0], state: "failed" }];
  await poll(page, state);
  await expect(bar(page)).toHaveAttribute(
    "aria-valuetext",
    "Failed: 300 of 1,200 frames, 25%",
  );
  await expect(
    workload(page).getByRole("button", { name: "Run again", exact: true }),
  ).toBeEnabled();
  expect(state.writes).toEqual([]);
  expect(state.errors).toEqual([]);
});

test("disabled camera shows completed saved progress without requiring a running worker", async ({
  page,
}) => {
  const state = await fixture(
    page,
    { state: "completed", processed_frames: 1200 },
    false,
  );
  await expect(bar(page)).toHaveAttribute(
    "aria-valuetext",
    "Completed: 1,200 of 1,200 frames, 100%",
  );
  await expect(
    page.getByRole("progressbar", {
      name: "Processing progress for mot17-04",
      exact: true,
    }),
  ).toHaveAttribute("value", "1200");
  await expect(
    workload(page).getByRole("button", { name: "Run again", exact: true }),
  ).toBeEnabled();
  expect(state.writes).toEqual([]);
});

test("queue position updates, queued work can be cancelled and saved results stay available", async ({
  page,
}) => {
  const state = await fixture(page, {
    state: "completed",
    processed_frames: 1200,
  });
  await workload(page)
    .getByRole("button", { name: "Run again", exact: true })
    .click();
  state.camera.status = { ...state.camera.status, queue_position: 2 };
  await poll(page, state);
  await expect(bar(page)).toHaveAttribute(
    "aria-valuetext",
    "Queued · position 2: 0 of 1,200 frames, 0%",
  );
  await expect(workload(page)).toContainText(
    "Waiting for a recording processing slot.",
  );
  await workload(page)
    .getByRole("button", { name: "Cancel queued processing" })
    .click();
  await expect(bar(page)).toHaveAttribute(
    "aria-valuetext",
    "Not processing: 0 of 1,200 frames, 0%",
  );
  await expect(
    workload(page).getByRole("button", {
      name: "Process recording",
      exact: true,
    }),
  ).toBeEnabled();
  await expect(
    workload(page).getByRole("button", { name: "Play saved results" }),
  ).toBeEnabled();
  expect(state.writes.at(-1)).toMatchObject({ enabled: false, revision: 2 });
  expect(state.runs[0].state).toBe("completed");
  expect(state.errors).toEqual([]);
});

test("failure before the first frame offers retry without pretending the old result completed this request", async ({
  page,
}) => {
  const state = await fixture(page, {
    state: "completed",
    processed_frames: 1200,
  });
  await workload(page)
    .getByRole("button", { name: "Run again", exact: true })
    .click();
  state.camera.status = {
    ...state.camera.status,
    phase: "error",
    message: "Worker could not start.",
  };
  await poll(page, state);
  await expect(bar(page)).toHaveAttribute(
    "aria-valuetext",
    "Failed: 0 of 1,200 frames, 0%",
  );
  await expect(workload(page)).toContainText("Worker could not start.");
  await expect(
    workload(page).getByRole("button", { name: "Run again", exact: true }),
  ).toBeEnabled();
  await expect(
    workload(page).getByRole("button", { name: "Cancel queued processing" }),
  ).toHaveCount(0);
  expect(state.errors).toEqual([]);
});
