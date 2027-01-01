import { expect, test } from "@playwright/test";
import type { Page } from "@playwright/test";
import { mkdtemp, mkdir, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { RegisteredCamera } from "../src/Cameras";
import { openWorkspace } from "./navigation";
import { openSession } from "./session";

const png = Buffer.from(
  "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=",
  "base64",
);
const limits = {
  enabled: true,
  max_frames: 10000,
  max_file_bytes: 16777216,
  max_upload_bytes: 2147483648,
  max_total_bytes: 10737418240,
  max_recordings: 64,
};

async function folder() {
  const root = await mkdtemp(join(tmpdir(), "boxmot-upload-"));
  const path = join(root, "MOT17-05");
  await mkdir(join(path, "img1"), { recursive: true });
  await mkdir(join(path, "gt"));
  await writeFile(join(path, "img1", "000002.png"), png);
  await writeFile(join(path, "img1", "000001.png"), png);
  await writeFile(
    join(path, "seqinfo.ini"),
    "[Sequence]\nname=MOT17-05\nframeRate=14\nseqLength=2\n",
  );
  await writeFile(join(path, "gt", "gt.txt"), "not uploaded");
  return { path, cleanup: () => rm(root, { recursive: true, force: true }) };
}

async function dataset() {
  const root = await mkdtemp(join(tmpdir(), "boxmot-dataset-"));
  const path = join(root, "MOT17");
  const sequences = [
    { split: "train", name: "MOT17-10-FRCNN", fps: 30 },
    { split: "test", name: "MOT17-01-FRCNN", fps: 14 },
    { split: "train", name: "MOT17-02-FRCNN", fps: 25 },
  ];
  for (const sequence of sequences) {
    const directory = join(path, sequence.split, sequence.name);
    await mkdir(join(directory, "img1"), { recursive: true });
    await mkdir(join(directory, "gt"));
    await mkdir(join(directory, "det"));
    for (const frame of [10, 2, 1, 3, 4, 5, 6, 7, 8, 9])
      await writeFile(join(directory, "img1", `${frame}.png`), png);
    await writeFile(
      join(directory, "seqinfo.ini"),
      `[Sequence]\nname=${sequence.name}\nframeRate=${sequence.fps}\nseqLength=10\n`,
    );
    await writeFile(join(directory, "gt", "gt.txt"), "not uploaded");
    await writeFile(join(directory, "det", "det.txt"), "not uploaded");
  }
  await writeFile(join(path, "README.txt"), "not uploaded");
  return {
    path,
    sequences,
    cleanup: () => rm(root, { recursive: true, force: true }),
  };
}

async function fixture(
  page: Page,
  options: {
    limits?: Partial<typeof limits>;
    cameras?: RegisteredCamera[];
  } = {},
) {
  const state = {
    cameras: [...(options.cameras ?? [])],
    manifests: [] as {
      name: string;
      fps: number;
      files: { path: string; size: number }[];
    }[],
    chunks: [] as {
      recordingId: string;
      index: number;
      bytes: Buffer | null;
    }[],
    deleted: [] as string[],
    completed: 0,
    unfinished: [] as {
      id: string;
      name: string;
      state: string;
      referenced: boolean;
      uploaded_files: number;
      file_count: number;
    }[],
    finished: false,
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
    if (path === "/api/recordings/status")
      return respond({ ...limits, ...options.limits });
    if (path === "/api/recordings" && request.method() === "GET")
      return respond({ recordings: state.unfinished });
    if (path === "/api/calibration/status") return respond({ enabled: false });
    if (path === "/api/incidents/status") return respond({ enabled: true });
    if (path === "/api/incidents/summary")
      return respond({ needs_review: 0, cameras: {} });
    if (path === "/api/incidents/events") return respond({ events: [] });
    if (path === "/api/incidents/zones") return respond({ zones: [] });
    if (path === "/api/registry/groups" || path === "/api/camera-groups")
      return respond({ groups: [] });
    if (path === "/api/association/status")
      return respond({ available: false, status: "disabled", groups: [] });
    if (path === "/api/recordings" && request.method() === "POST") {
      state.manifests.push(request.postDataJSON());
      return respond({
        recording: {
          id: `recording-${state.manifests.length}`,
          name: state.manifests.at(-1)!.name,
          state: "uploading",
        },
      });
    }
    if (/^\/api\/recordings\/recording-\d+\/files\//.test(path)) {
      expect(request.headers()["content-type"]).toBe(
        "application/octet-stream",
      );
      state.chunks.push({
        recordingId: path.split("/")[3],
        index: Number(path.split("/").at(-1)),
        bytes: request.postDataBuffer(),
      });
      return respond({ uploaded: true });
    }
    if (/^\/api\/recordings\/recording-\d+\/complete$/.test(path)) {
      state.completed++;
      const recordingId = path.split("/")[3];
      const manifest = state.manifests[Number(recordingId.split("-")[1]) - 1];
      const frameCount = manifest.files.filter((file) =>
        /\.(jpe?g|png)$/i.test(file.path),
      ).length;
      return respond({
        recording: {
          id: recordingId,
          name: manifest.name,
          state: "ready",
          fps: manifest.fps,
          frame_count: frameCount,
          duration_s: frameCount / manifest.fps,
        },
      });
    }
    if (path.startsWith("/api/recordings/") && request.method() === "DELETE") {
      const recordingId = path.split("/").at(-1)!;
      state.deleted.push(recordingId);
      state.unfinished = state.unfinished.filter(
        (item) => item.id !== recordingId,
      );
      return respond({ deleted: true });
    }
    if (/^\/api\/recordings\/recording-\d+\/preview$/.test(path))
      return route.fulfill({ contentType: "image/png", body: png });
    if (path === "/api/registry/cameras") {
      if (request.method() === "GET")
        return respond({ cameras: state.cameras });
      const body = request.postDataJSON();
      expect(body.enabled).toBe(false);
      expect(body.source_type).toBe("recording");
      expect(body.source_secret).toBeUndefined();
      const camera = {
        ...body,
        source_secret: null,
        capture_backend: "ffmpeg",
        revision: 1,
        processing_generation: 0,
        status: { phase: "disabled", message: "", observed_revision: 1 },
      };
      state.cameras.push(camera);
      return respond({ camera });
    }
    if (
      path.startsWith("/api/registry/cameras/") &&
      request.method() === "POST"
    ) {
      const body = request.postDataJSON();
      const camera = state.cameras[0];
      expect(body.revision).toBe(camera.revision);
      if (body.action === "process") {
        expect(body).toEqual({ action: "process", revision: camera.revision });
        Object.assign(camera, {
          enabled: true,
          revision: camera.revision + 1,
          processing_generation: (camera.processing_generation ?? 0) + 1,
        });
        state.finished = false;
      } else {
        expect(body.source_type).toBe("recording");
        expect(body.recording_id).toBe("recording-1");
        Object.assign(camera, body, { revision: camera.revision + 1 });
      }
      camera.status = {
        phase: camera.enabled ? "ready" : "disabled",
        message: "",
        observed_revision: camera.revision,
      };
      if (!camera.enabled) state.finished = false;
      return respond({ camera });
    }
    if (/^\/api\/cameras\/[^/]+\/recording-runs$/.test(path)) {
      const camera = state.cameras.find(
        (item) => item.id === path.split("/")[3],
      );
      const manifest =
        state.manifests.find((item) => item.name === camera?.name) ??
        state.manifests[0];
      return respond({
        runs: camera?.enabled
          ? [
              {
                id: `run-${camera.processing_generation}`,
                camera_id: camera.id,
                recording_id: camera.recording_id,
                state: state.finished ? "completed" : "processing",
                created_at: "2026-12-12T12:00:00Z",
                finished_at: state.finished ? "2026-12-12T12:00:01Z" : null,
                processed_frames: state.finished ? 2 : 1,
                frame_count: 2,
                fps: manifest?.fps ?? 14,
                width: 640,
                height: 480,
                duration_s: 2 / (manifest?.fps ?? 14),
                settings: {
                  processing_generation: camera.processing_generation,
                },
              },
            ]
          : [],
      });
    }
    if (path === "/api/cameras")
      return respond({
        cameras: state.cameras.map((camera) => ({
          ...camera,
          status: state.finished
            ? "completed"
            : camera.enabled
              ? "live"
              : "offline",
          health: null,
          archive: null,
        })),
      });
    if (path.endsWith("/frame"))
      return respond({
        frame: {
          id: "preview-1",
          camera_id: "mot17-05",
          session_id: "recording-preview",
          generation: 1,
          frame_index: 0,
          sample_id: "preview-1",
          timestamp_s: 0,
          timestamp_source: "recording_preview",
          captured_at_unix_s: Date.now() / 1000,
          width: 640,
          height: 480,
          tracks: [],
          retained: false,
          image: "/api/recordings/recording-1/preview",
        },
      });
    return respond({ error: "Unexpected fixture request" }, 404);
  });
  await page.goto("/");
  await openWorkspace(page, "Cameras");
  await page.getByRole("button", { name: "Load folder", exact: true }).click();
  return state;
}

test("upload a MOT folder, configure rules from the first frame and run a finished replay again", async ({
  page,
}) => {
  const input = await folder();
  try {
    const state = await fixture(page);
    await page
      .getByLabel("Recording folder", { exact: true })
      .setInputFiles(input.path);
    await expect(page.getByLabel("Frames per second")).toHaveValue("14");
    await expect(page.getByLabel("Frames per second")).toBeDisabled();
    await expect(page.getByLabel("Camera ID", { exact: true })).toHaveValue(
      "mot17-05",
    );
    await page
      .getByRole("button", { name: "Upload folder", exact: true })
      .click();
    await expect(
      page.getByText("Folder uploaded.", { exact: false }),
    ).toBeVisible();
    expect(state.manifests[0].files.map((file) => file.path)).toEqual([
      "MOT17-05/img1/000001.png",
      "MOT17-05/img1/000002.png",
      "MOT17-05/seqinfo.ini",
    ]);
    expect(state.manifests[0].fps).toBe(14);
    expect(state.chunks.map((chunk) => chunk.index)).toEqual([0, 1, 2]);
    expect(state.chunks[0].bytes).toEqual(png);
    expect(state.completed).toBe(1);
    expect(state.cameras[0].enabled).toBe(false);
    await page
      .getByRole("button", { name: "Set up rules", exact: true })
      .click();
    await page.getByRole("button", { name: "New rule", exact: true }).click();
    await expect(
      page.getByText("First recorded frame · ready for rules", { exact: true }),
    ).toBeVisible();
    await openWorkspace(page, "Cameras");
    await page.getByRole("button", { name: /MOT17-05 mot17-05/ }).click();
    await page
      .getByRole("button", { name: "Process recording", exact: true })
      .click();
    await expect(
      page.getByRole("button", { name: "Stop processing", exact: true }),
    ).toBeVisible();
    expect(state.cameras[0].enabled).toBe(true);
    state.finished = true;
    await expect(
      page.getByRole("region", { name: "Camera workload" }),
    ).toContainText("Completed", { timeout: 6000 });
    await page.getByRole("button", { name: "Run again", exact: true }).click();
    expect(state.cameras[0].revision).toBe(3);
    // Opening results must carry the selected camera across the workspace
    // remount, rather than showing the whole grid or its first recording.
    state.cameras.unshift({
      ...state.cameras[0],
      id: "other-recording",
      name: "Another recording",
      recording_id: "recording-other",
      enabled: false,
    });
    await page
      .getByRole("button", { name: "Play saved results", exact: true })
      .click();
    await expect(page).toHaveURL(/#recordings$/);
    await expect(
      page.getByRole("heading", { name: "Recordings", exact: true }),
    ).toBeVisible();
    await expect(
      page.getByRole("region", { name: "mot17-05", exact: true }),
    ).toBeVisible();
    await expect(
      page.getByRole("button", { name: "Show grid mot17-05", exact: true }),
    ).toBeVisible();
    await expect(page.locator(".camera-card")).toHaveCount(1);
    await expect(
      page.getByRole("region", { name: "other-recording", exact: true }),
    ).toHaveCount(0);
    expect(state.deleted).toEqual([]);
    expect(state.errors).toEqual([]);
    await page.setViewportSize({ width: 390, height: 844 });
    expect(
      await page.evaluate(
        () => document.documentElement.scrollWidth <= innerWidth,
      ),
    ).toBe(true);
  } finally {
    await input.cleanup();
  }
});

test("failed upload removes partial data and leaves the folder available to retry", async ({
  page,
}) => {
  const input = await folder();
  try {
    const state = await fixture(page);
    await page.route("**/api/recordings/recording-1/files/1", (route) =>
      route.fulfill({
        status: 400,
        json: { error: "Frame 2 is not a valid image." },
      }),
    );
    await page
      .getByLabel("Recording folder", { exact: true })
      .setInputFiles(input.path);
    await page
      .getByRole("button", { name: "Upload folder", exact: true })
      .click();
    await expect(page.getByRole("alert")).toContainText(
      "Frame 2 is not a valid image.",
    );
    await expect(
      page.getByRole("button", { name: "Upload folder", exact: true }),
    ).toBeEnabled();
    expect(state.deleted).toEqual(["recording-1"]);
    expect(state.cameras).toEqual([]);
    expect(state.completed).toBe(0);
    expect(state.errors).toEqual([]);
  } finally {
    await input.cleanup();
  }
});

test("cancel during allocation still removes the allocated upload and never adds a camera", async ({
  page,
}) => {
  const input = await folder();
  let release = () => {};
  try {
    const state = await fixture(page);
    const held = new Promise<void>((resolve) => {
      release = resolve;
    });
    let allocated = false;
    await page.route("**/api/recordings", async (route) => {
      if (route.request().method() !== "POST") return route.fallback();
      allocated = true;
      await held;
      await route.fallback();
    });
    await page
      .getByLabel("Recording folder", { exact: true })
      .setInputFiles(input.path);
    await page
      .getByRole("button", { name: "Upload folder", exact: true })
      .click();
    await expect.poll(() => allocated).toBe(true);
    await page
      .getByRole("button", { name: "Cancel upload", exact: true })
      .click();
    await expect(
      page.getByText("Canceling upload…", { exact: true }),
    ).toBeVisible();
    release();
    await expect(
      page.getByText("Upload canceled. No camera was added.", { exact: true }),
    ).toBeVisible();
    expect(state.deleted).toEqual(["recording-1"]);
    expect(state.chunks).toEqual([]);
    expect(state.cameras).toEqual([]);
    expect(state.errors).toEqual([]);
  } finally {
    release();
    await input.cleanup();
  }
});

test("incomplete and ready orphan uploads remain removable after reopening; assigned recordings are hidden", async ({
  page,
}) => {
  const state = await fixture(page);
  state.unfinished = [
    {
      id: "recording-1",
      name: "Interrupted folder",
      state: "uploading",
      referenced: false,
      uploaded_files: 1,
      file_count: 3,
    },
    {
      id: "recording-2",
      name: "Ready orphan folder",
      state: "ready",
      referenced: false,
      uploaded_files: 3,
      file_count: 3,
    },
    {
      id: "recording-3",
      name: "Assigned folder",
      state: "ready",
      referenced: true,
      uploaded_files: 3,
      file_count: 3,
    },
  ];
  await page.getByRole("button", { name: "Close", exact: true }).click();
  await page.getByRole("button", { name: "Load folder", exact: true }).click();
  await expect(
    page.getByRole("region", { name: "Unused uploads" }),
  ).toContainText("1 / 3 files");
  await expect(
    page.getByRole("region", { name: "Unused uploads" }),
  ).toContainText("Ready · not assigned to a camera");
  await expect(
    page.getByRole("button", {
      name: "Remove upload Assigned folder",
      exact: true,
    }),
  ).toHaveCount(0);
  await page
    .getByRole("button", {
      name: "Remove upload Interrupted folder",
      exact: true,
    })
    .click();
  await page
    .getByRole("button", {
      name: "Remove upload Ready orphan folder",
      exact: true,
    })
    .click();
  await expect(
    page.getByRole("region", { name: "Unused uploads" }),
  ).toHaveCount(0);
  expect(state.deleted).toEqual(["recording-1", "recording-2"]);
  expect(state.cameras).toEqual([]);
  expect(state.errors).toEqual([]);
});

test("plain image folders upload with the chosen FPS", async ({ page }) => {
  const input = await folder();
  try {
    const state = await fixture(page);
    await page
      .getByLabel("Recording folder", { exact: true })
      .setInputFiles(join(input.path, "img1"));
    await expect(page.getByLabel("Frames per second")).toHaveValue("30");
    await expect(page.getByLabel("Frames per second")).toBeEnabled();
    await page.getByLabel("Frames per second").fill("24");
    await page
      .getByRole("button", { name: "Upload folder", exact: true })
      .click();
    await expect(
      page.getByText("Folder uploaded.", { exact: false }),
    ).toBeVisible();
    expect(state.manifests[0].fps).toBe(24);
    expect(state.manifests[0].files.map((file) => file.path)).toEqual([
      "img1/000001.png",
      "img1/000002.png",
    ]);
    expect(state.cameras).toHaveLength(1);
    expect(state.errors).toEqual([]);
  } finally {
    await input.cleanup();
  }
});

test("a full MOT dataset creates a stopped camera for every train and test sequence", async ({
  page,
}) => {
  const input = await dataset();
  try {
    const state = await fixture(page);
    await page
      .getByLabel("Recording folder", { exact: true })
      .setInputFiles(input.path);
    for (const sequence of input.sequences) {
      const row = page.getByRole("group", { name: sequence.name, exact: true });
      await expect(
        row.getByLabel(`Import ${sequence.name}`, { exact: true }),
      ).toBeChecked();
      await expect(row.getByLabel("Frames per second")).toHaveValue(
        String(sequence.fps),
      );
      await expect(row.getByLabel("Frames per second")).toBeDisabled();
      await expect(row).toContainText(
        `MOT17/${sequence.split}/${sequence.name}/img1`,
      );
    }
    await page.setViewportSize({ width: 390, height: 844 });
    expect(
      await page.evaluate(
        () => document.documentElement.scrollWidth <= innerWidth,
      ),
    ).toBe(true);
    await page
      .getByRole("button", { name: "Upload folder", exact: true })
      .click();
    await expect(
      page.getByText(
        "Folder uploaded. 3 recordings added. Set up rules, then process each recording.",
        { exact: true },
      ),
    ).toBeVisible();
    expect(state.manifests).toHaveLength(3);
    expect(state.completed).toBe(3);
    expect(state.cameras).toHaveLength(3);
    expect(new Set(state.cameras.map((camera) => camera.id)).size).toBe(3);
    expect(
      new Set(state.cameras.map((camera) => camera.recording_id)).size,
    ).toBe(3);
    for (const sequence of input.sequences) {
      const manifestIndex = state.manifests.findIndex(
        (item) => item.name === sequence.name,
      );
      const manifest = state.manifests[manifestIndex];
      const directory = `MOT17/${sequence.split}/${sequence.name}`;
      expect(manifest.fps).toBe(sequence.fps);
      expect(manifest.files.map((file) => file.path)).toEqual([
        ...Array.from(
          { length: 10 },
          (_, index) => `${directory}/img1/${index + 1}.png`,
        ),
        `${directory}/seqinfo.ini`,
      ]);
      expect(
        state.cameras.find((camera) => camera.name === sequence.name),
      ).toMatchObject({
        enabled: false,
        source_type: "recording",
        recording_id: `recording-${manifestIndex + 1}`,
      });
    }
    expect(state.chunks).toHaveLength(33);
    expect(state.deleted).toEqual([]);
    expect(state.errors).toEqual([]);
  } finally {
    await input.cleanup();
  }
});

test("a dataset selection can import only chosen sequences", async ({
  page,
}) => {
  const input = await dataset();
  try {
    const state = await fixture(page);
    await page
      .getByLabel("Recording folder", { exact: true })
      .setInputFiles(input.path);
    await page.getByLabel("Import MOT17-01-FRCNN", { exact: true }).uncheck();
    await page.getByLabel("Import MOT17-10-FRCNN", { exact: true }).uncheck();
    await page
      .getByRole("button", { name: "Upload folder", exact: true })
      .click();
    await expect(
      page.getByText("Folder uploaded.", { exact: false }),
    ).toBeVisible();
    expect(state.manifests.map((manifest) => manifest.name)).toEqual([
      "MOT17-02-FRCNN",
    ]);
    expect(state.cameras.map((camera) => camera.name)).toEqual([
      "MOT17-02-FRCNN",
    ]);
    expect(state.completed).toBe(1);
    expect(state.errors).toEqual([]);
  } finally {
    await input.cleanup();
  }
});

test("retrying a partial dataset upload keeps completed cameras and skips their files", async ({
  page,
}) => {
  const input = await dataset();
  try {
    const state = await fixture(page);
    await page.route("**/api/recordings/recording-2/files/1", (route) =>
      route.fulfill({
        status: 503,
        json: { error: "Temporary storage failure." },
      }),
    );
    await page
      .getByLabel("Recording folder", { exact: true })
      .setInputFiles(input.path);
    await page
      .getByRole("button", { name: "Upload folder", exact: true })
      .click();
    await expect(page.getByRole("alert")).toContainText(
      "Temporary storage failure.",
    );
    await expect(
      page.getByRole("button", { name: "Upload folder", exact: true }),
    ).toBeEnabled();
    expect(state.cameras).toHaveLength(1);
    expect(state.completed).toBe(1);
    const imported = state.cameras[0];
    const importedRow = page.getByRole("group", {
      name: imported.name,
      exact: true,
    });
    await expect(importedRow).toContainText("Imported");
    await expect(
      importedRow.getByLabel(`Import ${imported.name}`, { exact: true }),
    ).toBeDisabled();
    expect(state.deleted).toEqual(["recording-2"]);
    await page
      .getByRole("button", { name: "Upload folder", exact: true })
      .click();
    await expect(
      page.getByText("Folder uploaded.", { exact: false }),
    ).toBeVisible();
    expect(state.cameras).toHaveLength(3);
    expect(state.completed).toBe(3);
    expect(
      state.manifests.filter((manifest) => manifest.name === imported.name),
    ).toHaveLength(1);
    expect(
      state.chunks.filter(
        (chunk) => chunk.recordingId === imported.recording_id,
      ),
    ).toHaveLength(11);
    expect(
      state.cameras.filter((camera) => camera.id === imported.id),
    ).toHaveLength(1);
    expect(new Set(state.cameras.map((camera) => camera.id)).size).toBe(3);
    expect(state.errors).toEqual([]);
  } finally {
    await input.cleanup();
  }
});

test("canceling a dataset keeps completed cameras and removes only the current upload", async ({
  page,
}) => {
  const input = await dataset();
  let release = () => {};
  try {
    const state = await fixture(page);
    const held = new Promise<void>((resolve) => {
      release = resolve;
    });
    let secondAllocation = false;
    await page.route("**/api/recordings", async (route) => {
      if (route.request().method() !== "POST" || state.manifests.length !== 1)
        return route.fallback();
      secondAllocation = true;
      await held;
      await route.fallback();
    });
    await page
      .getByLabel("Recording folder", { exact: true })
      .setInputFiles(input.path);
    await page
      .getByRole("button", { name: "Upload folder", exact: true })
      .click();
    await expect.poll(() => secondAllocation).toBe(true);
    expect(state.cameras).toHaveLength(1);
    const imported = state.cameras[0];
    await page
      .getByRole("button", { name: "Cancel upload", exact: true })
      .click();
    await expect(
      page.getByText("Canceling upload…", { exact: true }),
    ).toBeVisible();
    release();
    await expect(
      page.getByRole("button", { name: "Upload folder", exact: true }),
    ).toBeEnabled();
    await expect(
      page.getByRole("group", { name: imported.name, exact: true }),
    ).toContainText("Imported");
    expect(state.deleted).toEqual(["recording-2"]);
    expect(state.cameras).toHaveLength(1);
    expect(state.cameras[0]).toEqual(imported);
    expect(state.completed).toBe(1);
    expect(
      state.chunks.filter((chunk) => chunk.recordingId === "recording-2"),
    ).toEqual([]);
    expect(state.errors).toEqual([]);
  } finally {
    release();
    await input.cleanup();
  }
});

test("dataset storage limits are checked before uploading and allow a smaller selection", async ({
  page,
}) => {
  const input = await dataset();
  try {
    const state = await fixture(page, { limits: { max_total_bytes: 1000 } });
    await page
      .getByLabel("Recording folder", { exact: true })
      .setInputFiles(input.path);
    await expect(page.getByRole("alert")).toContainText(
      "exceed available recording storage",
    );
    await expect(
      page.getByRole("button", { name: "Upload folder", exact: true }),
    ).toBeDisabled();
    expect(state.manifests).toEqual([]);
    await page.getByLabel("Import MOT17-01-FRCNN", { exact: true }).uncheck();
    await page.getByLabel("Import MOT17-10-FRCNN", { exact: true }).uncheck();
    await expect(page.getByRole("alert")).toHaveCount(0);
    await page
      .getByRole("button", { name: "Upload folder", exact: true })
      .click();
    await expect(
      page.getByText("Folder uploaded.", { exact: false }),
    ).toBeVisible();
    expect(state.manifests.map((manifest) => manifest.name)).toEqual([
      "MOT17-02-FRCNN",
    ]);
    expect(state.errors).toEqual([]);
  } finally {
    await input.cleanup();
  }
});

test("dataset camera IDs avoid existing cameras without changing the existing source", async ({
  page,
}) => {
  const input = await dataset();
  const original: RegisteredCamera = {
    id: "mot17-02-frcnn",
    name: "Existing recording",
    location: "",
    source_type: "recording",
    recording_id: "existing-recording",
    source_secret: null,
    capture_backend: "ffmpeg",
    enabled: false,
    revision: 1,
    status: { phase: "disabled", message: "", observed_revision: 1 },
  };
  try {
    const state = await fixture(page, { cameras: [structuredClone(original)] });
    await page
      .getByLabel("Recording folder", { exact: true })
      .setInputFiles(input.path);
    await expect(
      page
        .getByRole("group", { name: "MOT17-02-FRCNN", exact: true })
        .getByLabel("Camera ID", { exact: true }),
    ).toHaveValue("mot17-02-frcnn-2");
    await page
      .getByRole("button", { name: "Upload folder", exact: true })
      .click();
    await expect(
      page.getByText("Folder uploaded.", { exact: false }),
    ).toBeVisible();
    expect(state.cameras).toHaveLength(4);
    expect(state.cameras[0]).toEqual(original);
    expect(
      state.cameras.find((camera) => camera.name === "MOT17-02-FRCNN")?.id,
    ).toBe("mot17-02-frcnn-2");
    expect(new Set(state.cameras.map((camera) => camera.id)).size).toBe(4);
    expect(state.errors).toEqual([]);
  } finally {
    await input.cleanup();
  }
});

test("dataset camera capacity includes live cameras before any upload begins", async ({
  page,
}) => {
  const input = await dataset();
  const cameras: RegisteredCamera[] = Array.from(
    { length: 63 },
    (_, index) => ({
      id: `live-${index}`,
      name: `Live camera ${index}`,
      location: "",
      source_type: "network",
      source_secret: { name: "camera-sources", key: `camera-${index}` },
      capture_backend: "ffmpeg",
      enabled: false,
      revision: 1,
      status: { phase: "disabled", message: "", observed_revision: 1 },
    }),
  );
  try {
    const state = await fixture(page, { cameras });
    await page
      .getByLabel("Recording folder", { exact: true })
      .setInputFiles(input.path);
    await expect(page.getByRole("alert")).toContainText(
      "registry allows 64 cameras, including live cameras",
    );
    await expect(
      page.getByRole("button", { name: "Upload folder", exact: true }),
    ).toBeDisabled();
    expect(state.manifests).toEqual([]);
    await page.getByLabel("Import MOT17-01-FRCNN", { exact: true }).uncheck();
    await page.getByLabel("Import MOT17-10-FRCNN", { exact: true }).uncheck();
    await expect(page.getByRole("alert")).toHaveCount(0);
    await page
      .getByRole("button", { name: "Upload folder", exact: true })
      .click();
    await expect(
      page.getByText("Folder uploaded.", { exact: false }),
    ).toBeVisible();
    expect(state.manifests).toHaveLength(1);
    expect(state.cameras).toHaveLength(64);
    expect(state.cameras.slice(0, 63)).toEqual(cameras);
    expect(state.errors).toEqual([]);
  } finally {
    await input.cleanup();
  }
});
