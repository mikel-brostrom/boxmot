import { expect, test } from "@playwright/test";

test("retained global identities link camera-local tracks while association is offline", async ({
  page,
}) => {
  const errors: string[] = [];
  page.on("pageerror", (error) => errors.push(error.message));
  await page.goto("/");
  await expect(
    page.getByLabel("Cross-camera association status"),
  ).toContainText("Unavailable");
  await page
    .getByRole("region", { name: "north-gate", exact: true })
    .getByRole("button", { name: "Select Person track 42" })
    .click();
  const identity = page.getByRole("region", {
    name: "Global identity",
    exact: true,
  });
  await expect(
    identity.getByText("fixture-glob", { exact: true }),
  ).toBeVisible();
  await expect(
    identity.getByRole("list", { name: "Linked camera tracks" }).locator("li"),
  ).toHaveCount(4);
  await expect(identity.getByText("No retained frame")).toBeVisible();
  await expect(
    identity.getByText(
      "Recorded links may remain available while association is offline.",
    ),
  ).toBeVisible();
  await page.screenshot({
    path: "/tmp/boxmot-association-desktop.png",
    fullPage: true,
  });
  await identity
    .getByRole("button", { name: "View loading-bay track 42" })
    .click();
  const inspector = page.locator(".inspector");
  await expect(inspector.locator(".object-title")).toContainText("loading-bay");
  await inspector
    .getByRole("tab", { name: "diagnostics", exact: true })
    .click();
  await expect(
    inspector.getByText("fixture-loading-bay", { exact: true }),
  ).toBeVisible();
  await expect(
    identity.getByText("fixture-glob", { exact: true }),
  ).toBeVisible();
  await identity
    .getByRole("button", { name: "View west-lane track 42" })
    .click();
  await expect(inspector.locator(".object-title")).toContainText("west-lane");
  await inspector.getByRole("tab", { name: "history", exact: true }).click();
  await inspector.locator(".history-list button").last().click();
  // The same local ID existed before confirmation, but it must not inherit a
  // later global identity when playing an earlier observation.
  await expect(identity).toHaveCount(0);
  await expect(inspector.locator(".object-title")).toContainText("west-lane");
  expect(errors).toEqual([]);
});

test("a failed linked-identity request reports unavailable evidence and can recover", async ({
  page,
}) => {
  await page.route("**/api/association/identities/*", (route) =>
    route.fulfill({ status: 503, body: "{}" }),
  );
  await page.goto("/");
  await page
    .getByRole("region", { name: "north-gate", exact: true })
    .getByRole("button", { name: "Select Person track 42" })
    .click();
  const identity = page.getByRole("region", {
    name: "Global identity",
    exact: true,
  });
  await expect(
    identity.getByText("Linked camera tracks are unavailable."),
  ).toBeVisible();
  await expect(
    identity.getByText("fixture-glob", { exact: true }),
  ).toBeVisible();
  await page.unroute("**/api/association/identities/*");
  await expect(
    identity.getByRole("button", { name: "View loading-bay track 42" }),
  ).toBeVisible({ timeout: 10000 });
  await page.setViewportSize({ width: 760, height: 1000 });
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= window.innerWidth,
    ),
  ).toBe(true);
  await page.screenshot({
    path: "/tmp/boxmot-association-ui.png",
    fullPage: true,
  });
});
