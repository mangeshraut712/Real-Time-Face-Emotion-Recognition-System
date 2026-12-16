import { chromium } from "playwright";
import { createInterface } from "node:readline";
import { readdirSync } from "node:fs";
const file = readdirSync("dist/assets").find(
  (s) => s.startsWith("inference.worker-") && s.endsWith(".js"),
);
const browser = await chromium.launch();
try {
  const page = await browser.newPage();
  await page.route("**/*", (r) =>
    new URL(r.request().url()).origin === "http://127.0.0.1:4174" &&
    r.request().method() === "GET"
      ? r.continue()
      : r.abort(),
  );
  await page.goto("http://127.0.0.1:4174/");
  await page.evaluate((file) => {
    window.runner = new Worker("/assets/" + file);
  }, file);
  for await (const line of createInterface({ input: process.stdin })) {
    const batch = await page.evaluate(async (images) => {
      const values = [];
      for (const data of images) {
        const bytes = Uint8Array.from(atob(data), (c) => c.charCodeAt(0));
        const frame = await createImageBitmap(
          new Blob([bytes], { type: "image/png" }),
        );
        const out = await new Promise((resolve, reject) => {
          const timer = setTimeout(
            () => reject(Error("Worker timed out")),
            20000,
          );
          window.runner.onmessage = (e) => {
            clearTimeout(timer);
            resolve(e.data);
          };
          window.runner.onerror = () => reject(Error("Worker failed"));
          window.runner.postMessage(
            { frame, id: 1, base: location.origin + "/weights/" },
            [frame],
          );
        });
        if (out.error) throw Error("Inference error");
        const top = (s) => s.indexOf(Math.max(...s));
        values.push(
          out.reading
            ? [top(out.reading.original), top(out.reading.modern)]
            : [null, null],
        );
      }
      return values;
    }, JSON.parse(line));
    console.log(JSON.stringify(batch));
  }
} finally {
  await browser.close();
}
