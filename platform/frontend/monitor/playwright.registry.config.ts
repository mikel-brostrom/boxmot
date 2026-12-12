import { defineConfig } from "@playwright/test";

const port = Number(process.env.BOXMOT_MONITOR_TEST_PORT || "8091");
if (!Number.isInteger(port) || port < 1 || port > 65535)
  throw new Error("BOXMOT_MONITOR_TEST_PORT must be a valid TCP port.");
const baseURL = `http://127.0.0.1:${port}`;

export default defineConfig({
  testDir: "./tests",
  testMatch: ["registry.spec.ts"],
  workers: 1,
  use: {
    baseURL,
    viewport: { width: 1512, height: 1100 },
    browserName: "chromium",
  },
  webServer: {
    command: `node node_modules/vite/bin/vite.js preview --host 127.0.0.1 --port ${port} --strictPort`,
    cwd: import.meta.dirname,
    url: baseURL,
    timeout: 30000,
    reuseExistingServer: false,
    gracefulShutdown: { signal: "SIGTERM", timeout: 10000 },
  },
});
