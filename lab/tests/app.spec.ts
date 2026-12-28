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
  await expect(
    page.getByRole("dialog", { name: "Project notes", exact: true }),
  ).toBeVisible();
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

test("occlusion scans a fixed face, redraws shared labels and exports only numeric scores and protocol", async ({
  page,
}) => {
  await page.goto("/#experiment");
  const dialog = page.locator("#experiment");
  await expect(dialog).toBeVisible();
  const save = page.locator("#save-map");
  await expect(save).toBeEnabled({ timeout: 25000 });
  const d = page.waitForEvent("download");
  await save.click();
  const run = JSON.parse(await readFile(await (await d).path(), "utf8"));
  expect(Object.keys(run).sort()).toEqual([
    "baseline",
    "fill",
    "grid",
    "labels",
    "masks",
    "models",
    "patchFraction",
  ]);
  expect(run.masks.length).toBe(81);
  expect(run.masks[80].offset).toEqual({ x: 0.75, y: 0.75 });
  expect(run.baseline.modern[3]).toBeGreaterThan(0.9);
  for (const sample of [run.baseline, ...run.masks]) {
    for (const key of ["original", "modern"]) {
      expect(sample[key]).toHaveLength(7);
      expect(
        sample[key].reduce((a: number, b: number) => a + b, 0),
      ).toBeCloseTo(1, 5);
    }
  }
  const first = dialog.locator("canvas").first();
  await first.click({ position: { x: 20, y: 20 } });
  await expect(page.locator("#mask-index")).toHaveText("Mask 1 / 81");
  await first.press("ArrowRight");
  await expect(page.locator("#mask-index")).toHaveText("Mask 2 / 81");
  await page.locator("#target").selectOption({ label: "Neutral" });
  await expect(page.locator("#insight")).toContainText("Neutral");
  const strongest = run.masks.map((row: Record<string, number[]>) =>
    Math.max(
      ...["modern", "original"].map((k) =>
        Math.abs(row[k][6] - run.baseline[k][6]),
      ),
    ),
  );
  await expect(page.locator("#mask-index")).toHaveText(
    "Mask " + (strongest.indexOf(Math.max(...strongest)) + 1) + " / 81",
  );
  await page.locator("#flip").click();
  const ix =
    Number((await page.locator("#mask-index").innerText()).split(" ")[1]) - 1;
  const top = (s: number[]) => s.indexOf(Math.max(...s));
  expect(
    ["original", "modern"].some(
      (k) => top(run.masks[ix][k]) !== top(run.baseline[k]),
    ),
  ).toBe(true);
  for (const width of [320, 390, 768, 1280]) {
    await page.setViewportSize({ width, height: 810 });
    expect(await dialog.evaluate((n) => n.scrollWidth <= n.clientWidth)).toBe(
      true,
    );
  }
  await page.keyboard.press("Escape");
  await expect(dialog).toBeHidden();
  await page.locator("#explain").click();
  await page.locator("#dismiss").click();
  await expect(dialog).toBeHidden();
  await expect(page.locator("#modern")).toHaveText("Happy");
});

test("freeze ends camera capture and discards the snapshot when closed", async ({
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
      const stream = canvas.captureStream(15);
      const timer = setInterval(
        () => (stream.active ? draw() : clearInterval(timer)),
        65,
      );
      Object.assign(window, { testStream: stream });
      return stream;
    };
  });
  await page.goto("/");
  await page.locator("#start").click();
  await expect(page.locator("#stability")).toContainText("Models agree");
  await page.locator("#explain").click();
  expect(
    await page.evaluate(() => Reflect.get(window, "testStream").active),
  ).toBe(false);
  await expect(page.locator("#save-map")).toBeEnabled({ timeout: 25000 });
  await page.locator("#dismiss").click();
  expect(
    await page
      .locator("#experiment canvas")
      .first()
      .evaluate(
        (c) =>
          (c as HTMLCanvasElement)
            .getContext("2d")!
            .getImageData(200, 200, 1, 1).data[3],
      ),
  ).toEqual(0);
  await expect(page.locator("#modern")).toHaveText("Stopped");
  await page.locator("#demo").click();
  await expect(page.locator("#modern")).toHaveText("Happy");
});

test("rejecting an upload clears the previous preview and its export", async ({
  page,
}) => {
  await page.goto("/");
  await expect(page.locator("#modern")).toHaveText("Happy");
  await page.locator("#file").setInputFiles({
    name: "unsupported.gif",
    mimeType: "image/gif",
    buffer: Buffer.from("GIF89a"),
  });
  await expect(page.locator("#notice")).toContainText("16 MB");
  await expect(page.locator("#export")).toBeDisabled({ timeout: 1500 });
  await expect(page.locator("#modern")).toHaveText("Stopped");
  await page.locator("#demo").click();
  await expect(page.locator("#modern")).toHaveText("Happy");
  await expect(page.locator("#export")).toBeEnabled();
});

test("example comparison follows the selected label and leaves exports unchanged", async ({
  page,
}) => {
  await page.goto("/");
  await expect(page.locator("#old-bar")).toBeVisible();
  await expect(page.locator(".results .summary.old")).toBeHidden();
  await page.locator("#second-sample").click();
  await expect(page.locator("#second-sample")).toHaveAttribute(
    "aria-pressed",
    "true",
  );
  await expect(page.locator("#compare")).toHaveAttribute(
    "aria-pressed",
    "true",
  );
  await expect(page.locator("#lesson")).toBeVisible();
  const before = await result(page);
  const { modern, original } = before.samples[0];
  await page.locator("#label").selectOption({ label: "Neutral" });
  const points = Math.abs(
    Number((modern[6] * 100).toFixed(1)) -
      Number((original[6] * 100).toFixed(1)),
  );
  await expect(page.locator("#gap")).toContainText(
    "Neutral · " + points.toFixed(1),
  );
  await page.locator("#largest").click();
  await expect(page.locator("#label")).toHaveValue("3");
  await page.locator("#sort").selectOption("name");
  await expect(page.locator(".score > span").first()).toHaveText("Angry");
  await expect(page.locator("#sort")).toHaveValue("name");
  expect(await result(page)).toEqual(before);
  await page.locator("#first-sample").click();
  await expect(page.locator("#source")).toHaveText("Demo 1 / 2");
  await expect(page.locator("#gap")).toContainText("<0.1");
  await page.locator("#analysis").click();
  await expect(page.locator("#sort")).toHaveValue("modern");
  await expect(page.locator("#old-bar")).toBeVisible();
  await expect(page.locator(".results .summary.old")).toBeHidden();
});

test("switching away from a sorted example keeps the DOM and visual order aligned", async ({
  page,
}) => {
  await page.goto("/");
  await expect(page.locator("#lesson")).toBeVisible();
  await page.locator("#sort").selectOption("name");
  const items = page.locator(".score > span");
  await expect(items.first()).toHaveText("Angry");
  await page.locator("#file").setInputFiles("lab/public/portrait.webp");
  await expect(page.locator("#lesson")).toBeHidden();
  await expect(items.first()).toHaveText("Happy");
  const tops = await items.evaluateAll((nodes) =>
    nodes.map((node) => node.getBoundingClientRect().top),
  );
  expect(tops).toEqual([...tops].sort((a, b) => a - b));
  await page
    .locator("#file")
    .setInputFiles({
      name: "invalid.jpg",
      mimeType: "image/jpeg",
      buffer: Buffer.from("bad"),
    });
  await expect(page.locator("#modern")).toHaveText("Stopped");
  await expect(items).toHaveText([
    "Angry",
    "Disgust",
    "Fear",
    "Happy",
    "Sad",
    "Surprised",
    "Neutral",
  ]);
});
