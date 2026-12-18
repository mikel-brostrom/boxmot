import { openWorkspace } from "./navigation";
import { expect, test, type Page } from "@playwright/test";
import { openSession } from "./session";

const anonymous = { ...openSession, enabled: true };
const signedIn = {
  enabled: true,
  authenticated: true,
  user: { name: "Alex Example", email: "alex@example.test" },
  csrf_token: "synthetic-session-csrf",
};

async function mockWorkspace(page: Page) {
  const requests: string[] = [];
  await page.route("**/api/**", async (route) => {
    const path = new URL(route.request().url()).pathname;
    requests.push(path);
    if (path === "/api/auth/session")
      return route.fulfill({ json: openSession });
    if (path.endsWith("/status"))
      return route.fulfill({ json: { enabled: false } });
    return route.fulfill({ json: { cameras: [], groups: [] } });
  });
  return requests;
}

test("open deployments load normally without sign-in controls", async ({
  page,
}) => {
  const requests = await mockWorkspace(page);
  await page.goto("/");
  await expect(
    page.getByRole("link", { name: "Live view", exact: true }),
  ).toBeVisible();
  await expect(
    page.getByRole("link", { name: "Sign in", exact: true }),
  ).toHaveCount(0);
  await expect(
    page.getByRole("button", { name: "Sign out", exact: true }),
  ).toHaveCount(0);
  expect(requests[0]).toBe("/api/auth/session");
  expect(requests).toContain("/api/cameras");
});

test("anonymous sessions never load camera or evidence APIs", async ({
  page,
}) => {
  const requests = await mockWorkspace(page);
  await page.route("**/api/auth/session", (route) =>
    route.fulfill({ json: anonymous }),
  );
  await page.goto("/");
  const signIn = page.getByRole("link", { name: "Sign in", exact: true });
  await expect(signIn).toHaveAttribute("href", "/auth/login");
  await expect(
    page.getByRole("link", { name: "Live view", exact: true }),
  ).toHaveCount(0);
  await page.waitForTimeout(500);
  expect(requests).toEqual([]);
});

test("bootstrap errors stay closed and can be retried", async ({ page }) => {
  const requests = await mockWorkspace(page);
  let working = false;
  await page.route("**/api/auth/session", (route) =>
    route.fulfill(working ? { json: anonymous } : { status: 503 }),
  );
  await page.goto("/");
  await expect(page.getByRole("alert")).toHaveText(
    "We couldn’t check your session. Try again to continue.",
  );
  expect(requests).toEqual([]);
  working = true;
  await page.getByRole("button", { name: "Retry connection" }).click();
  await expect(
    page.getByRole("link", { name: "Sign in", exact: true }),
  ).toBeVisible();
  expect(requests).toEqual([]);
});

test("signed-in sessions show identity and send CSRF on sign-out", async ({
  page,
}) => {
  const requests = await mockWorkspace(page);
  await page.route("**/api/auth/session", (route) =>
    route.fulfill({ json: signedIn }),
  );
  let loggedOut = false;
  await page.route("**/auth/logout", (route) => {
    expect(route.request().method()).toBe("POST");
    expect(route.request().headers()["x-csrf-token"]).toBe(signedIn.csrf_token);
    loggedOut = true;
    return route.fulfill({ status: 204 });
  });
  await page.goto("/");
  await expect(page.getByText("Signed in as Alex Example")).toBeVisible();
  await page.getByRole("button", { name: "Sign out", exact: true }).click();
  await expect(
    page.getByRole("link", { name: "Sign in", exact: true }),
  ).toBeVisible();
  expect(loggedOut).toBe(true);
  const before = requests.length;
  await page.waitForTimeout(4300);
  expect(requests.length).toBe(before);
  expect(await page.evaluate(() => JSON.stringify(localStorage))).not.toContain(
    signedIn.csrf_token,
  );
  expect(
    await page.evaluate(() => JSON.stringify(sessionStorage)),
  ).not.toContain(signedIn.csrf_token);
});

test("expired sessions remove the workspace and stop polling", async ({
  page,
}) => {
  const requests = await mockWorkspace(page);
  await page.route("**/api/auth/session", (route) =>
    route.fulfill({ json: signedIn }),
  );
  let expired = false;
  let cameraRequests = 0;
  await page.route("**/api/cameras", (route) => {
    cameraRequests++;
    return route.fulfill(expired ? { status: 401 } : { json: { cameras: [] } });
  });
  await page.goto("/");
  await expect(page.getByText("Signed in as Alex Example")).toBeVisible();
  expired = true;
  await expect(page.getByRole("alert")).toHaveText(
    "Your session has ended. Sign in again to continue.",
    { timeout: 8000 },
  );
  await expect(
    page.getByRole("link", { name: "Live view", exact: true }),
  ).toHaveCount(0);
  const before = requests.length;
  const cameraBefore = cameraRequests;
  await page.waitForTimeout(4300);
  expect(requests.length).toBe(before);
  expect(cameraRequests).toBe(cameraBefore);
});

test("callback failures show a generic retry without reflecting provider input", async ({
  page,
}) => {
  await mockWorkspace(page);
  await page.route("**/api/auth/session", (route) =>
    route.fulfill({ json: anonymous }),
  );
  await page.goto(
    "/?auth_error=login_failed&error_description=private-provider-error",
  );
  await expect(page.getByRole("alert")).toHaveText(
    "Sign-in could not be completed. Please try again.",
  );
  await expect(
    page.getByRole("link", { name: "Sign in", exact: true }),
  ).toHaveAttribute("href", "/auth/login");
  await expect(page.getByText("private-provider-error")).toHaveCount(0);
});

test("signed-in camera changes carry the session CSRF token", async ({
  page,
}) => {
  await mockWorkspace(page);
  await page.route("**/api/auth/session", (route) =>
    route.fulfill({ json: signedIn }),
  );
  await page.route("**/api/registry/status", (route) =>
    route.fulfill({ json: { enabled: true } }),
  );
  const cameras: Record<string, unknown>[] = [];
  let saved = false;
  await page.route("**/api/registry/cameras", async (route) => {
    const request = route.request();
    if (request.method() === "POST") {
      expect(request.headers()["x-csrf-token"]).toBe(signedIn.csrf_token);
      expect(request.headers()["content-type"]).toBe("application/json");
      const camera = {
        ...request.postDataJSON(),
        revision: 1,
        status: {
          phase: "disabled",
          message: "Tracking is disabled.",
          observed_revision: 1,
        },
      };
      cameras.push(camera);
      saved = true;
      return route.fulfill({ json: { camera } });
    }
    return route.fulfill({ json: { cameras } });
  });
  await page.goto("/");
  await openWorkspace(page, "Cameras");
  await page
    .getByRole("button", { name: "Register camera", exact: true })
    .click();
  await page.getByLabel("Camera ID", { exact: true }).fill("north-gate");
  await page.getByLabel("Display name").fill("North entrance");
  await page.getByLabel("Stream Secret name").fill("camera-streams");
  await page.getByLabel("Stream Secret key").fill("NORTH_GATE_URL");
  await page.getByRole("button", { name: "Save camera", exact: true }).click();
  await expect(page.getByRole("status")).toContainText("tracking disabled");
  expect(saved).toBe(true);
});
