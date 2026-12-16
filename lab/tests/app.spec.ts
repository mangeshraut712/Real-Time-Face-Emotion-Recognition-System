import { test, expect, type Page } from "@playwright/test";
import { readFile } from "node:fs/promises";

async function result(page: Page) {
  const event = page.waitForEvent("download");
  await page.locator("#export").click();
  const download = await event;
  return JSON.parse(await readFile(await download.path(), "utf8"));
}
test("production assets stay on origin and both classifiers execute", async ({
  page,
  context,
}) => {
  const errors: string[] = [];
  context.on("request", (req) => {
    if (
      !req.url().startsWith("http://127.0.0.1:4187/") ||
      req.method() !== "GET"
    )
      errors.push(req.url());
  });
  page.on("pageerror", (e) => errors.push(e.message));
  page.on("console", (m) => {
    if (m.type() === "error") errors.push(m.text());
  });
  await page.goto("/");
  await expect(page.locator("#modern")).toHaveText("Happy");
  await page.locator("#compare").click();
  await expect(page.locator("#original")).toHaveText("Happy");
  await expect(page.locator(".score")).toHaveCount(7);
  await page.locator("#marks").click();
  await expect(page.locator("#marks")).toHaveAttribute("aria-pressed", "false");
  await page.locator("#next").click();
  await expect(page.locator("#source")).toHaveText("Demo 2 / 2");
  await expect(page.locator("#faces")).toHaveText("1 face");
  const payload = await result(page);
  expect(payload.samples).toHaveLength(1);
  const sample = payload.samples[0];
  expect(Object.keys(sample).sort()).toEqual([
    "elapsedMs",
    "inferenceMs",
    "modern",
    "original",
  ]);
  for (const probs of [sample.modern, sample.original]) {
    expect(probs).toHaveLength(7);
    expect(probs.reduce((a: number, b: number) => a + b)).toBeCloseTo(1, 5);
  }
  expect(sample.modern[3]).toBeGreaterThan(0.9);
  expect(sample.original[6]).toBeGreaterThan(sample.original[3]);
  await page.locator("#about").click();
  await expect(page.getByRole("dialog")).toBeVisible();
  await page.keyboard.press("Escape");
  for (const width of [320, 390, 768, 950, 1280]) {
    await page.setViewportSize({ width, height: 820 });
    expect(
      await page.evaluate(() => document.documentElement.scrollWidth),
    ).toBeLessThanOrEqual(width);
  }
  expect(errors).toEqual([]);
});

test("no face and group inputs clear scores and disable export", async ({
  page,
}) => {
  await page.goto("/");
  await expect(page.locator("#modern")).toHaveText("Happy");
  for (const n of [0, 2]) {
    const png = await page.evaluate(async (count) => {
      const img = new Image();
      img.src = "./portrait.webp";
      await img.decode();
      const canvas = document.createElement("canvas");
      canvas.width = 960;
      canvas.height = 320;
      for (let i = 0; i < count; i++)
        canvas.getContext("2d")!.drawImage(img, 480 * i, 0, 480, 320);
      return canvas.toDataURL().split(",")[1];
    }, n);
    await page.locator("#file").setInputFiles({
      name: "test.png",
      mimeType: "image/png",
      buffer: Buffer.from(png, "base64"),
    });
    await expect(page.locator("#faces")).toHaveText(n + " faces");
    await expect(page.locator("#export")).toBeDisabled();
    await expect(page.locator(".score b:not(.old)").first()).toHaveText("—");
  }
  await page.locator("#file").setInputFiles({
    name: "bad.jpg",
    mimeType: "image/jpeg",
    buffer: Buffer.from("bad"),
  });
  await expect(page.getByRole("alert")).toContainText("Cannot decode");
  await page.locator("#demo").click();
  await expect(page.locator("#modern")).toHaveText("Happy");
});
test("camera permission failure is recoverable", async ({ page }) => {
  await page.addInitScript(() => {
    navigator.mediaDevices.getUserMedia = async () => {
      throw new DOMException("denied", "NotAllowedError");
    };
  });
  await page.goto("/");
  await page.locator("#start").click();
  await expect(page.getByRole("alert")).toContainText("Camera unavailable");
  await page.locator("#demo").click();
  await expect(page.locator("#modern")).toHaveText("Happy");
});
test("a synthetic video stream drives real inference and stops cleanly", async ({
  page,
}) => {
  await page.addInitScript(() => {
    navigator.mediaDevices.getUserMedia = async () => {
      const img = new Image();
      img.src = "./portrait.webp";
      await img.decode();
      const canvas = document.createElement("canvas");
      canvas.width = 720;
      canvas.height = 480;
      const draw = () =>
        canvas.getContext("2d")!.drawImage(img, 0, 0, 720, 480);
      draw();
      const stream = canvas.captureStream(12);
      const timer = setInterval(() => {
        if (stream.active) draw();
        else clearInterval(timer);
      }, 80);
      Object.assign(window, { testStream: stream });
      return stream;
    };
  });
  await page.goto("/");
  await page.locator("#start").click();
  await expect(page.locator(".timeline")).toBeVisible();
  await expect(page.locator("#modern")).toHaveText("Happy");
  await page.locator("#stop").click();
  await expect(page.locator("#modern")).toHaveText("Stopped");
  expect(
    await page.evaluate(() => Reflect.get(window, "testStream").active),
  ).toBe(false);
  expect((await result(page)).samples.length).toBeGreaterThanOrEqual(2);
  await page.locator("#demo").click();
  await expect(page.locator(".timeline")).toBeHidden();
});
test("late camera permission cannot overwrite a reset", async ({ page }) => {
  await page.addInitScript(() => {
    navigator.mediaDevices.getUserMedia = () =>
      new Promise((resolve) => {
        const stream = document.createElement("canvas").captureStream();
        Object.assign(window, {
          lateStream: stream,
          allow: () => resolve(stream),
        });
      });
  });
  await page.goto("/");
  await page.locator("#start").click();
  await page.locator("#demo").click();
  await page.evaluate(() => Reflect.get(window, "allow")());
  await expect(page.locator("#modern")).toHaveText("Happy");
  expect(
    await page.evaluate(() => Reflect.get(window, "lateStream").active),
  ).toBe(false);
});
test("benchmark changes protocols and identifies recall gaps", async ({
  page,
}) => {
  await page.goto("/");
  await page.locator("#about").click();
  const first = page.locator("#metrics tbody tr").first();
  await expect(first).toContainText("52.35%");
  await page.locator("#protocol").selectOption({ index: 2 });
  await expect(first).toContainText("53.97%");
  await page.locator("#protocol").selectOption({ index: 3 });
  await expect(
    page
      .locator("#metrics tbody tr")
      .filter({ hasText: "Disgust" })
      .locator("td")
      .last(),
  ).toHaveText("0.00%");
  await expect(page.locator("#period")).toHaveText("31.46%");
});
