import { test, expect, type Page } from "@playwright/test";

type FixtureFrame = Record<string, any>;

async function setup(page: Page, video = false) {
  const response = await page.request.get("/api/cameras/north-gate/frame");
  const frame: FixtureFrame = (await response.json()).frame;
  const camerasResponse = await page.request.get("/api/cameras");
  const data = await camerasResponse.json();
  await page.route("**/api/cameras", async (route) => {
    data.cameras = data.cameras.filter((camera: { id: string }) =>
      ["north-gate", "loading-bay"].includes(camera.id),
    );
    for (const camera of data.cameras)
      camera.live = {
        enabled: true,
        fps: 5,
        width: 800,
        max_age_s: 0.4,
        ...(video ? { whep_url: `/media/${camera.id}/whep` } : {}),
      };
    await route.fulfill({ json: data });
  });
  return frame;
}

function envelope(
  source: FixtureFrame,
  camera: string,
  index = 1,
  track = 42,
): Buffer {
  const { image, ...metadata } = source;
  const jpeg = Buffer.from(image.split(",")[1], "base64");
  const json = Buffer.from(
    JSON.stringify({
      ...metadata,
      id: `live-${camera}-${index}`,
      camera_id: camera,
      frame_index: index,
      retained: false,
      captured_at_unix_s: Date.now() / 1000,
      tracks: metadata.tracks.map((value: Record<string, unknown>) => ({
        ...value,
        track_id: track,
      })),
    }),
  );
  const length = Buffer.alloc(4);
  length.writeUInt32BE(json.length);
  return Buffer.concat([length, json, jpeg]);
}

async function hidden(page: Page, value: boolean) {
  await page.evaluate((value) => {
    Object.defineProperty(document, "hidden", {
      configurable: true,
      get: () => value,
    });
    document.dispatchEvent(new Event("visibilitychange"));
  }, value);
}

test("a slow camera cannot block another tile or create overlapping requests", async ({
  page,
}) => {
  const frame = await setup(page);
  let slowRequests = 0;
  let fastRequests = 0;
  await page.route("**/api/cameras/*/live*", async (route) => {
    const camera = new URL(route.request().url()).pathname.split("/")[3];
    if (camera === "north-gate") {
      slowRequests++;
      await new Promise((resolve) => setTimeout(resolve, 2000));
    } else fastRequests++;
    await route
      .fulfill({
        contentType: "application/octet-stream",
        body: envelope(frame, camera, fastRequests),
      })
      .catch(() => undefined);
  });
  await page.goto("/");
  await expect(
    page
      .getByRole("region", { name: "loading-bay", exact: true })
      .getByRole("button", { name: "Select Person track 42" }),
  ).toBeVisible({ timeout: 1500 });
  await expect.poll(() => fastRequests).toBeGreaterThanOrEqual(3);
  expect(slowRequests).toBe(1);
  await expect(
    page
      .getByRole("region", { name: "north-gate", exact: true })
      .getByRole("button", { name: "Select Person track 42" }),
  ).toHaveCount(0);
});

test("hidden tabs and enlarged views stop unnecessary subscriptions", async ({
  page,
}) => {
  const frame = await setup(page, true);
  const counts: Record<string, number> = {};
  await page.route("**/api/cameras/*/live*", async (route) => {
    const camera = new URL(route.request().url()).pathname.split("/")[3];
    counts[camera] = (counts[camera] || 0) + 1;
    await route.fulfill({
      contentType: "application/octet-stream",
      body: envelope(frame, camera, counts[camera]),
    });
  });
  await page.goto("/");
  await expect.poll(() => counts["loading-bay"] || 0).toBeGreaterThan(1);
  await hidden(page, true);
  await page.waitForTimeout(100);
  const paused = { ...counts };
  await page.waitForTimeout(500);
  expect(counts).toEqual(paused);
  await hidden(page, false);
  await expect
    .poll(() => counts["north-gate"])
    .toBeGreaterThan(paused["north-gate"]);
  await page.getByRole("button", { name: "Enlarge north-gate" }).click();
  await page.waitForTimeout(100);
  const otherCount = counts["loading-bay"];
  const selectedCount = counts["north-gate"];
  await expect
    .poll(() => counts["north-gate"])
    .toBeGreaterThan(selectedCount + 1);
  expect(counts["loading-bay"]).toBe(otherCount);
});

test("offscreen tiles stop polling and resume when visible", async ({
  page,
}) => {
  await page.addInitScript(() => {
    const observers: {
      callback: IntersectionObserverCallback;
      element?: Element;
    }[] = [];
    (window as any).setTileVisible = (camera: string, visible: boolean) => {
      for (const observer of observers)
        if (observer.element?.querySelector(`[aria-label="${camera}"]`))
          observer.callback(
            [{ isIntersecting: visible } as IntersectionObserverEntry],
            {} as IntersectionObserver,
          );
    };
    window.IntersectionObserver = class {
      callback: IntersectionObserverCallback;
      element?: Element;
      constructor(callback: IntersectionObserverCallback) {
        this.callback = callback;
        observers.push(this);
      }
      observe(element: Element) {
        this.element = element;
        this.callback(
          [{ isIntersecting: true } as IntersectionObserverEntry],
          this as unknown as IntersectionObserver,
        );
      }
      disconnect() {
        observers.splice(observers.indexOf(this), 1);
      }
      unobserve() {}
      takeRecords() {
        return [];
      }
    } as unknown as typeof IntersectionObserver;
  });
  const frame = await setup(page, true);
  const counts: Record<string, number> = {};
  await page.route("**/api/cameras/*/live*", async (route) => {
    const camera = new URL(route.request().url()).pathname.split("/")[3];
    counts[camera] = (counts[camera] || 0) + 1;
    await route.fulfill({
      contentType: "application/octet-stream",
      body: envelope(frame, camera, counts[camera]),
    });
  });
  await page.goto("/");
  await expect.poll(() => counts["loading-bay"] || 0).toBeGreaterThan(1);
  await expect(page.locator("tbody tr")).toHaveCount(2);
  await page
    .getByRole("region", { name: "loading-bay", exact: true })
    .getByRole("button", { name: "Select Person track 42" })
    .click();
  await page.screenshot({
    path: "/tmp/boxmot-live-monitor-desktop.png",
    fullPage: true,
  });
  await page.setViewportSize({ width: 760, height: 1000 });
  await page.screenshot({
    path: "/tmp/boxmot-live-monitor-narrow.png",
    fullPage: true,
  });
  await page.setViewportSize({ width: 1512, height: 1100 });
  await page.evaluate(() =>
    (window as any).setTileVisible("loading-bay", false),
  );
  await page.waitForTimeout(100);
  const paused = counts["loading-bay"];
  await page.waitForTimeout(500);
  expect(counts["loading-bay"]).toBe(paused);
  await expect(page.locator("tbody tr")).toHaveCount(2);
  await expect(
    page.locator(".inspector").getByText("Paused observation", { exact: true }),
  ).toBeVisible();
  await page.evaluate(() =>
    (window as any).setTileVisible("loading-bay", true),
  );
  await expect.poll(() => counts["loading-bay"]).toBeGreaterThan(paused);
});

test("selected live evidence survives frame replacement and stale images expire", async ({
  page,
}) => {
  const frame = await setup(page);
  let index = 1;
  let expired = false;
  await page.route("**/api/cameras/*/live*", async (route) => {
    const camera = new URL(route.request().url()).pathname.split("/")[3];
    if (expired) await route.fulfill({ status: 204 });
    else
      await route.fulfill({
        contentType: "application/octet-stream",
        body: envelope(frame, camera, index, index === 1 ? 42 : 43),
      });
  });
  await page.goto("/");
  const camera = page.getByRole("region", { name: "north-gate", exact: true });
  await camera.getByRole("button", { name: "Select Person track 42" }).click();
  const inspector = page.locator(".inspector");
  const selectedTitle = inspector.locator(".object-title h2");
  await expect(selectedTitle).toBeVisible();
  const selectedLabel = await selectedTitle.innerText();
  index = 2;
  await expect(
    camera.getByRole("button", { name: "Select Person track 43" }),
  ).toBeVisible();
  await expect(selectedTitle).toHaveText(selectedLabel);
  await expect(inspector.locator(".object-title p")).toContainText("Local L42");
  const selectedImage = await inspector
    .locator(".inspector-crop image")
    .getAttribute("href");
  expect(
    await page.evaluate(async (url) => {
      const image = new Image();
      image.src = url!;
      await image.decode();
      return image.naturalWidth;
    }, selectedImage),
  ).toBeGreaterThan(0);
  expired = true;
  await expect(
    camera.getByRole("button", { name: "Select Person track 43" }),
  ).toHaveCount(0);
  expect(
    await page.evaluate(async (url) => {
      const image = new Image();
      image.src = url!;
      await image.decode();
      return image.naturalWidth;
    }, selectedImage),
  ).toBeGreaterThan(0);
  await inspector
    .getByRole("button", { name: "Clear selected object" })
    .click();
  await expect
    .poll(() =>
      page.evaluate(async (url) => {
        try {
          const image = new Image();
          image.src = url!;
          await image.decode();
          return false;
        } catch {
          return true;
        }
      }, selectedImage),
    )
    .toBe(true);
});

test("malformed live envelopes never display stale selectable boxes", async ({
  page,
}) => {
  const frame = await setup(page);
  let malformed = false;
  await page.route("**/api/cameras/*/live*", async (route) => {
    const camera = new URL(route.request().url()).pathname.split("/")[3];
    await route.fulfill({
      contentType: "application/octet-stream",
      body: malformed ? Buffer.from([0, 0, 0, 250]) : envelope(frame, camera),
    });
  });
  await page.goto("/");
  const camera = page.getByRole("region", { name: "north-gate", exact: true });
  await expect(
    camera.getByRole("button", { name: "Select Person track 42" }),
  ).toBeVisible();
  malformed = true;
  await expect(
    camera.getByText("Preview unavailable", { exact: true }),
  ).toBeVisible();
  await expect(
    camera.getByRole("button", { name: "Select Person track 42" }),
  ).toHaveCount(0);
});

test("a stalled request cannot keep expired tracking overlays on screen", async ({
  page,
}) => {
  const frame = await setup(page);
  let stall = false;
  await page.route("**/api/cameras/*/live*", async (route) => {
    const camera = new URL(route.request().url()).pathname.split("/")[3];
    if (stall) await new Promise((resolve) => setTimeout(resolve, 1500));
    await route
      .fulfill({
        contentType: "application/octet-stream",
        body: envelope(frame, camera),
      })
      .catch(() => undefined);
  });
  await page.goto("/");
  const camera = page.getByRole("region", { name: "north-gate", exact: true });
  await expect(
    camera.getByRole("button", { name: "Select Person track 42" }),
  ).toBeVisible();
  stall = true;
  await expect(
    camera.getByRole("button", { name: "Select Person track 42" }),
  ).toHaveCount(0, { timeout: 1000 });
});

test("raw video uses same-origin WHEP, hides overlays and deletes sessions on close", async ({
  page,
}) => {
  await page.addInitScript(() => {
    window.RTCPeerConnection = class extends EventTarget {
      iceGatheringState = "complete";
      connectionState = "new";
      localDescription: any;
      onconnectionstatechange?: () => void;
      addTransceiver() {}
      async createOffer() {
        return { type: "offer", sdp: "fixture-offer" };
      }
      async setLocalDescription(description: any) {
        this.localDescription = description;
      }
      async setRemoteDescription() {
        this.connectionState = "connected";
        this.onconnectionstatechange?.();
      }
      close() {
        this.connectionState = "closed";
      }
    } as unknown as typeof RTCPeerConnection;
  });
  const frame = await setup(page, true);
  let posted = 0;
  let deleted = 0;
  await page.route("**/api/cameras/*/live*", async (route) => {
    const camera = new URL(route.request().url()).pathname.split("/")[3];
    await route.fulfill({
      contentType: "application/octet-stream",
      body: envelope(frame, camera),
    });
  });
  await page.route("**/media/**", async (route) => {
    if (route.request().method() === "DELETE") {
      deleted++;
      await route.fulfill({ status: 204 });
    } else {
      posted++;
      expect(route.request().headers()["content-type"]).toBe("application/sdp");
      expect(route.request().postData()).toBe("fixture-offer");
      await route.fulfill({
        status: 201,
        contentType: "application/sdp",
        headers: { Location: `/media/north-gate/session/${posted}` },
        body: "fixture-answer",
      });
    }
  });
  await page.goto("/");
  const camera = page.getByRole("region", { name: "north-gate", exact: true });
  await camera.getByRole("button", { name: "Live video", exact: true }).click();
  await expect.poll(() => posted).toBe(1);
  await expect(camera.locator("video")).toBeVisible();
  await expect(camera.locator(".track-box")).toHaveCount(0);
  await expect(
    camera.getByText("Live video · tracking overlays off"),
  ).toBeVisible();
  await hidden(page, true);
  await expect.poll(() => deleted).toBe(1);
  await hidden(page, false);
  await expect.poll(() => posted).toBe(2);
  await camera
    .getByRole("button", { name: "Tracked frames", exact: true })
    .click();
  await expect.poll(() => deleted).toBe(2);
  await expect(
    camera.getByRole("button", { name: "Select Person track 42" }),
  ).toBeVisible();
});
