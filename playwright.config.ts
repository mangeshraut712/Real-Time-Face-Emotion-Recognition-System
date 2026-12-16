import { defineConfig } from "@playwright/test";
export default defineConfig({
  testDir: "./lab/tests",
  testMatch: "**/*.spec.ts",
  workers: 1,
  use: { baseURL: "http://127.0.0.1:4187", browserName: "chromium" },
  expect: { timeout: 12000 },
  webServer: {
    command:
      "npm run preview -- --host 127.0.0.1 --port 4187 --strictPort --bypass-lock",
    url: "http://127.0.0.1:4187",
  },
});
