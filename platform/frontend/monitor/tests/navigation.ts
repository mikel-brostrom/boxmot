import type { Page } from "@playwright/test";

/** Navigate through the same desktop or mobile controls available to users. */
export async function openWorkspace(page: Page, name: string) {
  const menu = page.getByRole("button", { name: "Menu", exact: true });
  if (await menu.isVisible()) await menu.click();
  const link = page.getByRole("link", { name, exact: true });
  if (name === "Calibration" && !(await link.isVisible()))
    await page.getByText("Advanced", { exact: true }).click();
  await link.click();
}

/** Edit the selected camera, including its optional capture configuration. */
export async function openConnectionSettings(page: Page) {
  if (!(await page.getByRole("form", { name: "Camera settings" }).isVisible()))
    await page
      .getByRole("button", { name: "Edit connection", exact: true })
      .click();
  const advanced = page.getByText("Advanced capture settings", { exact: true });
  if ((await advanced.locator("..").getAttribute("open")) === null)
    await advanced.click();
}
