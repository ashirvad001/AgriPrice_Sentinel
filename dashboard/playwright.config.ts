import { defineConfig, devices } from "@playwright/test";

const production = process.env.PLAYWRIGHT_PRODUCTION === "1";
const pilot = process.env.PILOT_API_URL;
if (pilot && !/^http:\/\/127\.0\.0\.1:\d+$/.test(pilot)) throw new Error("Use a local isolated pilot only");
const port = 3101;
const baseURL = `http://127.0.0.1:${port}`;

export default defineConfig({
  testDir: pilot ? (process.env.COPILOT_TEST === "1" ? "./tests/copilot" : "./tests/pilot") : "./tests/e2e",
  forbidOnly: !!process.env.CI,
  workers: 2,
  reporter: "list",
  use: {
    baseURL,
    trace: "retain-on-failure",
    ...devices["Desktop Chrome"],
    channel: process.env.PLAYWRIGHT_CHANNEL || undefined,
  },
  webServer: {
    command: `node node_modules/next/dist/bin/next ${production ? "start" : "dev"} --hostname 127.0.0.1 --port ${port}`,
    url: baseURL,
    reuseExistingServer: false,
    timeout: 120_000,
    env: { NEXT_TELEMETRY_DISABLED: "1", NEXT_PUBLIC_API_URL: pilot || baseURL, NEXT_PUBLIC_WS_URL: "" },
  },
});
