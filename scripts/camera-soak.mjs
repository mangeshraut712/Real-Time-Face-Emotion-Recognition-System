// Run only with consent. Reads one local camera, records aggregate timing only.
import { chromium } from "playwright";
const [mode, seconds = "120"] = process.argv.slice(2);
if (
  !["--physical", "--synthetic"].includes(mode) ||
  !Number.isInteger(+seconds) ||
  +seconds < 1
)
  throw Error("Pass --physical or --synthetic and a duration in seconds");
const browser = await chromium.launch(
  mode === "--physical" ? { channel: "chrome" } : {},
);
try {
  const page = await browser.newPage({
    permissions: mode === "--physical" ? ["camera"] : [],
  });
  let unexpected = 0;
  await page.route("**/*", (route) => {
    if (
      new URL(route.request().url()).origin !== "http://127.0.0.1:4174" ||
      route.request().method() !== "GET"
    ) {
      unexpected++;
      return route.abort();
    }
    return route.continue();
  });
  if (mode === "--synthetic") {
    await page.addInitScript(() => {
      navigator.mediaDevices.getUserMedia = async () => {
        const image = new Image();
        image.src = "./second.webp";
        await image.decode();
        const canvas = document.createElement("canvas");
        canvas.width = 960;
        canvas.height = 640;
        const ctx = canvas.getContext("2d");
        const stream = canvas.captureStream(15);
        const timer = setInterval(() => {
          if (!stream.active) {
            clearInterval(timer);
            return;
          }
          ctx.drawImage(image, 0, 0, 960, 640);
        }, 65);
        return stream;
      };
    });
  }
  await page.goto("http://127.0.0.1:4174/");
  await page.waitForFunction(
    () => document.querySelector("#faces").textContent === "1 face",
  );
  await page.evaluate(() => {
    window.counts = { ms: [], single: 0 };
    const Native = Worker.prototype.postMessage;
    Worker.prototype.postMessage = function (...args) {
      if (!this.observed) {
        this.observed = true;
        this.addEventListener("message", ({ data }) => {
          if (Number.isFinite(data.ms)) window.counts.ms.push(data.ms);
          if (data.count === 1) window.counts.single++;
        });
      }
      return Native.apply(this, args);
    };
  });
  await page.locator("#start").click();
  await page.waitForFunction(
    () =>
      window.counts.ms.length > 0 || !document.querySelector("#notice").hidden,
  );
  const info = await page.evaluate(() => {
    const video = document.querySelector("video");
    if (!video.srcObject)
      throw Error(document.querySelector("#notice").textContent);
    window.stream = video.srcObject;
    window.counts = { ms: [], single: 0 };
    window.t0 = performance.now();
    return { width: video.videoWidth, height: video.videoHeight };
  });
  await page.waitForTimeout(+seconds * 1000);
  const result = await page.evaluate(() => {
    const elapsed = (performance.now() - window.t0) / 1000;
    document.querySelector("#stop").click();
    const { ms, single } = window.counts;
    ms.sort((a, b) => a - b);
    return {
      elapsed,
      frames: ms.length,
      single,
      Hz: ms.length / elapsed,
      median: ms[Math.floor(0.5 * ms.length)],
      p95: ms[Math.floor(0.95 * ms.length)],
      released: !window.stream.active,
      stopped: document.querySelector("#modern").textContent === "Stopped",
    };
  });
  if (mode === "--physical") delete result.single;
  console.log(
    JSON.stringify(
      { mode, browser: browser.version(), ...info, ...result, unexpected },
      null,
      2,
    ),
  );
  if (unexpected || !result.frames || !result.released || !result.stopped)
    throw Error("Incomplete run");
} finally {
  await browser.close();
}
