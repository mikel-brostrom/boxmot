import { defineConfig } from "@playwright/test";
import { fileURLToPath } from "node:url";

const port = Number(process.env.BOXMOT_MONITOR_TEST_PORT || "8090");
if (!Number.isInteger(port) || port < 1 || port > 65535)
  throw new Error("BOXMOT_MONITOR_TEST_PORT must be a valid TCP port.");
const baseURL = `http://127.0.0.1:${port}`;

export default defineConfig({
  testDir: "./tests",
  workers: 1,
  use: {
    baseURL,
    viewport: { width: 1512, height: 1100 },
    browserName: "chromium",
    screenshot: "only-on-failure",
  },
  webServer: {
    command: `.venv/bin/python -m tests.e2e.monitor_fixture --port ${port}`,
    cwd: fileURLToPath(new URL("../../..", import.meta.url)),
    url: `${baseURL}/healthz`,
    timeout: 30000,
    reuseExistingServer: false,
    gracefulShutdown: { signal: "SIGTERM", timeout: 10000 },
  },
});
