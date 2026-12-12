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

/** Existing camera connection fields are secondary to day-to-day controls. */
export async function openConnectionSettings(page: Page) {
  const connection = page.getByText("Connection settings", { exact: true });
  if ((await connection.locator("..").getAttribute("open")) === null)
    await connection.click();
}
