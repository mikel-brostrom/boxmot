import { expect, test } from "@playwright/test";
import { openSession } from "./session";

test.beforeEach(async ({ page }) => {
  await page.route("**/api/**", async (route) => {
    const path = new URL(route.request().url()).pathname;
    if (path === "/api/auth/session")
      return route.fulfill({ json: openSession });
    if (path.endsWith("/status"))
      return route.fulfill({ json: { enabled: false } });
    return route.fulfill({ json: { cameras: [], groups: [] } });
  });
});

test("navigation separates daily work, setup and advanced tools", async ({
  page,
}) => {
  await page.goto("/");
  const nav = page.getByRole("navigation", { name: "Main navigation" });
  await expect(
    nav.getByRole("group", { name: "Daily use" }).getByRole("link"),
  ).toHaveText(["Live view", "Incidents", "Search"]);
  await expect(
    nav.getByRole("group", { name: "Setup" }).getByRole("link"),
  ).toHaveText(["Cameras", "Analysis"]);
  await expect(nav.getByRole("link", { name: "Live view" })).toHaveAttribute(
    "aria-current",
    "page",
  );
  await expect(page.getByRole("heading", { level: 1 })).toHaveText("Live view");
  await expect(nav.getByRole("link", { name: "Calibration" })).toBeHidden();
  await expect(page.locator(".inspector")).toHaveCount(0);
  await expect(page.getByRole("button", { name: "Live monitor" })).toHaveCount(
    0,
  );
  await nav.getByRole("link", { name: "Analysis" }).click();
  await expect(page.getByRole("heading", { level: 1 })).toHaveText("Analysis");
  await expect(nav.locator('[aria-current="page"]')).toHaveText("Analysis");
  await expect(page.getByRole("heading", { level: 1 })).toBeFocused();
});

test("page URLs survive reload and browser back and forward", async ({
  page,
}) => {
  await page.goto("/#search");
  const nav = page.getByRole("navigation", { name: "Main navigation" });
  await expect(page.getByRole("heading", { level: 1 })).toHaveText("Search");
  await nav.getByRole("link", { name: "Cameras", exact: true }).click();
  await expect(page).toHaveURL(/#cameras$/);
  await nav.getByRole("link", { name: "Incidents", exact: true }).click();
  await expect(page).toHaveURL(/#incidents$/);
  await page.goBack();
  await expect(page.getByRole("heading", { level: 1 })).toHaveText("Cameras");
  await expect(nav.locator('[aria-current="page"]')).toHaveText("Cameras");
  await page.goForward();
  await expect(page.getByRole("heading", { level: 1 })).toHaveText("Incidents");
  await page.reload();
  await expect(page.getByRole("heading", { level: 1 })).toHaveText("Incidents");
});

test("advanced tools can be opened with a keyboard and linked directly", async ({
  page,
}) => {
  await page.goto("/");
  const nav = page.getByRole("navigation", { name: "Main navigation" });
  const advanced = nav.locator("summary", { hasText: "Advanced" });
  await advanced.focus();
  await page.keyboard.press("Enter");
  const calibration = nav.getByRole("link", { name: "Calibration" });
  await expect(calibration).toBeVisible();
  await page.keyboard.press("Tab");
  await expect(calibration).toBeFocused();
  await page.keyboard.press("Enter");
  await expect(page).toHaveURL(/#calibration$/);
  await expect(page.getByRole("heading", { level: 1 })).toHaveText(
    "Calibration",
  );
  await page.reload();
  await expect(calibration).toBeVisible();
  await expect(calibration).toHaveAttribute("aria-current", "page");
});

test("mobile menu opens, closes on Escape and follows the selected workflow", async ({
  page,
}) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto("/");
  const nav = page.getByRole("navigation", { name: "Main navigation" });
  const menu = page.getByRole("button", { name: "Menu", exact: true });
  await expect(menu).toHaveAttribute("aria-expanded", "false");
  await expect(nav).toBeHidden();
  await menu.click();
  await expect(nav).toBeVisible();
  await nav.getByRole("link", { name: "Cameras", exact: true }).focus();
  await page.keyboard.press("Escape");
  await expect(nav).toBeHidden();
  await expect(menu).toBeFocused();
  await page.keyboard.press("Enter");
  await nav.getByRole("link", { name: "Analysis" }).click();
  await expect(nav).toBeHidden();
  await expect(page.getByRole("heading", { level: 1 })).toHaveText("Analysis");
  await expect(page.getByRole("heading", { level: 1 })).toBeFocused();
  expect(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= window.innerWidth,
    ),
  ).toBe(true);
});

test("skip link goes to the current page without changing its URL", async ({
  page,
}) => {
  await page.goto("/#incidents");
  const skip = page.getByRole("link", { name: "Skip to content" });
  await skip.focus();
  await page.keyboard.press("Enter");
  await expect(page.getByRole("heading", { level: 1 })).toBeFocused();
  await expect(page).toHaveURL(/#incidents$/);
});
