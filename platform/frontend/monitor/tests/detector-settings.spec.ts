import { expect, test, type Page } from "@playwright/test";
import type { RegisteredCamera } from "../src/Cameras";
import { openSession } from "./session";

const profiles = [
  {
    id: "yolo26n",
    label: "YOLO26 Nano",
    geometry: "aabb",
    classes: { "0": "person" },
    image_size: [640, 640],
    confidence_threshold: 0.25,
  },
  {
    id: "yolox-x",
    label: "YOLOX X",
    geometry: "aabb",
    classes: { "0": "person" },
    image_size: [800, 1440],
    confidence_threshold: 0.1,
  },
];

function camera(id: string): RegisteredCamera {
  return {
    id,
    name: id === "north" ? "North camera" : "South camera",
    location: "",
    source_type: "network",
    source_secret: { name: "streams", key: id },
    capture_backend: "ffmpeg",
    enabled: true,
    detector: null,
    revision: 1,
    status: { phase: "ready", message: "", observed_revision: 1 },
  };
}

async function fixture(page: Page, managed = true) {
  const state = {
    cameras: [
      camera("north"),
      camera("south"),
      {
        ...camera("recording"),
        name: "Saved recording",
        source_type: "recording" as const,
        recording_id: "uploaded",
        source_secret: null,
        enabled: false,
      },
    ],
    writes: [] as {
      id: string;
      body: { revision: number; detector: string | null };
    }[],
    catalogReads: 0,
    catalogFails: false,
    beforeSave: async (_id: string) => {},
    errors: [] as string[],
  };
  page.on("pageerror", (error) => state.errors.push(error.message));
  await page.route("**/api/**", async (route) => {
    const request = route.request();
    const path = new URL(request.url()).pathname;
    const respond = (json: unknown, status = 200) =>
      route.fulfill({ json, status });
    if (path === "/api/auth/session") return respond(openSession);
    if (path === "/api/registry/status") return respond({ enabled: managed });
    if (path.endsWith("/status")) return respond({ enabled: false });
    if (path === "/api/registry/detectors") {
      state.catalogReads++;
      return state.catalogFails
        ? respond({ error: "Unavailable" }, 503)
        : respond({ detectors: profiles });
    }
    if (path === "/api/registry/cameras")
      return respond({ cameras: state.cameras });
    if (
      path.startsWith("/api/registry/cameras/") &&
      request.method() === "POST"
    ) {
      const id = path.split("/").at(-1)!;
      const body = request.postDataJSON();
      expect(Object.keys(body).sort()).toEqual(["detector", "revision"]);
      state.writes.push({ id, body });
      await state.beforeSave(id);
      const record = state.cameras.find((item) => item.id === id)!;
      if (body.revision !== record.revision)
        return respond(
          { error: "Camera configuration changed; reload before saving." },
          409,
        );
      Object.assign(record, {
        detector: body.detector,
        revision: record.revision + 1,
      });
      record.status = {
        phase: "starting",
        message: "",
        observed_revision: body.revision,
      };
      return respond({ camera: record }).catch(() => undefined);
    }
    if (path === "/api/cameras")
      return respond({
        cameras: state.cameras.map((record) => ({
          ...record,
          status: record.enabled ? "live" : "offline",
          health: null,
          archive: null,
        })),
      });
    if (path === "/api/camera-groups" || path === "/api/registry/groups")
      return respond({ groups: [] });
    if (path === "/api/association/status")
      return respond({ available: false, status: "disabled", groups: [] });
    if (path.endsWith("/recording-runs")) return respond({ runs: [] });
    if (path.endsWith("/frame")) return respond({ frame: null });
    return respond({ error: "Unexpected fixture request" }, 404);
  });
  await page.goto("/#cameras");
  return state;
}

async function choose(page: Page, name: string) {
  await page
    .getByRole("region", { name: "Registered cameras", exact: true })
    .getByRole("button", { name: new RegExp(name) })
    .click();
}

async function openDetector(page: Page, id: string) {
  const panel = page.getByRole("region", {
    name: "Camera workload",
    exact: true,
  });
  await panel.locator("summary", { hasText: /^Detector$/ }).click();
  const selector = panel.getByRole("combobox", {
    name: `Detector for ${id}`,
    exact: true,
  });
  await expect(selector).toBeVisible();
  return {
    panel,
    selector,
    apply: panel.getByRole("button", { name: "Apply detector", exact: true }),
  };
}

test("detector selection applies only explicitly and stays pending until the camera confirms its revision", async ({
  page,
}) => {
  const state = await fixture(page);
  await choose(page, "North camera");
  expect(state.catalogReads).toBe(0);
  const { panel, selector, apply } = await openDetector(page, "north");
  await expect(selector).toHaveValue("");
  await expect(apply).toBeDisabled();
  await selector.selectOption("yolox-x");
  await expect(panel).toContainText("Image size 800 × 1440");
  await expect(panel).toContainText("Confidence threshold 0.1");
  expect(state.writes).toEqual([]);
  await apply.click();
  expect(state.writes).toEqual([
    { id: "north", body: { revision: 1, detector: "yolox-x" } },
  ]);
  expect(state.cameras[1].detector).toBeNull();
  await expect(panel).toContainText("Requested detector: YOLOX X");
  await expect(panel).not.toContainText("Running detector: YOLOX X");
  await expect(panel).toContainText(
    "The camera has not confirmed this detector setting.",
  );
  const updated = state.cameras[0];
  updated.status = {
    phase: "ready",
    message: "",
    observed_revision: updated.revision,
  };
  await expect(panel).toContainText("Running detector: YOLOX X", {
    timeout: 6000,
  });
  await expect(panel).not.toContainText("has not confirmed");
  await page.screenshot({
    path: "/tmp/boxmot-detector-desktop.png",
    fullPage: true,
  });
  await page.setViewportSize({ width: 390, height: 844 });
  await panel.scrollIntoViewIfNeeded();
  await page.screenshot({
    path: "/tmp/boxmot-detector-mobile.png",
    fullPage: true,
  });
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= innerWidth,
    ),
  ).toBe(true);
  expect(state.errors).toEqual([]);
});

test("camera switches discard drafts and ignore a previous camera's delayed submit response", async ({
  page,
}) => {
  const state = await fixture(page);
  await choose(page, "North camera");
  let editor = await openDetector(page, "north");
  await editor.selector.selectOption("yolox-x");
  await choose(page, "South camera");
  editor = await openDetector(page, "south");
  await expect(editor.selector).toHaveValue("");
  await expect(editor.apply).toBeDisabled();
  expect(state.writes).toEqual([]);
  await choose(page, "North camera");
  editor = await openDetector(page, "north");
  await expect(editor.selector).toHaveValue("");
  await editor.selector.selectOption("yolo26n");
  let release = () => {};
  const held = new Promise<void>((resolve) => {
    release = resolve;
  });
  state.beforeSave = async () => held;
  try {
    await editor.apply.click();
    await expect.poll(() => state.writes.length).toBe(1);
    await choose(page, "South camera");
    editor = await openDetector(page, "south");
    release();
    await expect.poll(() => state.cameras[0].detector).toBe("yolo26n");
    await expect(editor.selector).toHaveValue("");
    await expect(editor.panel).toContainText(
      "Running detector: Deployment default",
    );
    await expect(editor.panel).not.toContainText("Detector change requested.");
    expect(state.writes).toEqual([
      { id: "north", body: { revision: 1, detector: "yolo26n" } },
    ]);
    expect(state.cameras[1].detector).toBeNull();
    expect(state.errors).toEqual([]);
  } finally {
    release();
  }
});

test("revision conflicts require reloading before retrying against the latest camera settings", async ({
  page,
}) => {
  const state = await fixture(page);
  await choose(page, "North camera");
  const { panel, selector, apply } = await openDetector(page, "north");
  await selector.selectOption("yolox-x");
  state.beforeSave = async () => {
    state.cameras[0].revision = 6;
    state.beforeSave = async () => {};
  };
  await apply.click();
  await expect(panel.getByRole("alert")).toContainText(
    "Camera configuration changed; reload before saving.",
  );
  expect(state.cameras[0].detector).toBeNull();
  await panel
    .getByRole("button", { name: "Reload detector setting", exact: true })
    .click();
  await expect(selector).toHaveValue("");
  await expect(panel.getByRole("alert")).toHaveCount(0);
  await selector.selectOption("yolox-x");
  await apply.click();
  await expect(panel).toContainText("Detector change requested.");
  expect(state.writes.map((write) => write.body.revision)).toEqual([1, 6]);
  expect(state.writes.every((write) => write.id === "north")).toBe(true);
  expect(state.errors).toEqual([]);
});

test("a failed detector choice can return to deployment default even when the catalog is unavailable", async ({
  page,
}) => {
  const state = await fixture(page);
  state.cameras[0].detector = "yolox-x";
  state.cameras[0].status = {
    phase: "error",
    message: "Detector profile is incompatible with camera classes.",
    observed_revision: 1,
  };
  state.catalogFails = true;
  await page.reload();
  await choose(page, "North camera");
  const { panel, selector, apply } = await openDetector(page, "north");
  await expect(panel).toContainText("Detector choices could not be loaded.");
  await expect(panel).not.toContainText("Running detector:");
  await selector.selectOption("");
  await apply.click();
  await expect(panel).toContainText("Requested detector: Deployment default");
  expect(state.writes).toEqual([
    { id: "north", body: { revision: 1, detector: null } },
  ]);
  expect(state.errors).toEqual([]);
});

test("detector controls are absent for recordings and deployment-managed cameras", async ({
  page,
}) => {
  const state = await fixture(page);
  await choose(page, "Saved recording");
  await expect(
    page.getByRole("combobox", { name: /Detector for/ }),
  ).toHaveCount(0);
  await expect(page.locator("summary", { hasText: /^Detector$/ })).toHaveCount(
    0,
  );
  expect(state.catalogReads).toBe(0);
  await page.route("**/api/registry/status", (route) =>
    route.fulfill({ json: { enabled: false } }),
  );
  await page.reload();
  await choose(page, "North camera");
  await expect(page.locator("summary", { hasText: /^Detector$/ })).toHaveCount(
    0,
  );
  expect(state.catalogReads).toBe(0);
  expect(state.writes).toEqual([]);
  expect(state.errors).toEqual([]);
});
