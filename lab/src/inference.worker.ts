import { patch, patchFraction, total } from "./experiment.ts";
import * as ort from "onnxruntime-web/wasm";
import binary from "onnxruntime-web/ort-wasm-simd-threaded.wasm?url";
import { alignment, detect, size, probabilities, type Face } from "./vision.ts";

ort.env.wasm.numThreads = 1;
ort.env.wasm.wasmPaths = { wasm: new URL(binary, self.location.href).href };
ort.env.logLevel = "error";

function surface(n: number) {
  return new OffscreenCanvas(n, n).getContext("2d", {
    willReadFrequently: true,
  })!;
}
const detector = surface(size),
  aligned = surface(112),
  gray = surface(64);
const load = (url: string) =>
  ort.InferenceSession.create(url, { executionProviders: ["wasm"] });
let sessions: ReturnType<typeof initialize> | undefined;
async function initialize(base: string) {
  return Promise.all(
    ["yunet", "mobilefacenet", "mini-xception"].map((name) =>
      load(base + name + ".onnx"),
    ),
  );
}
function channels(ctx: OffscreenCanvasRenderingContext2D, bgr = false) {
  const n = ctx.canvas.width,
    plane = n * n;
  const pixels = ctx.getImageData(0, 0, n, n).data;
  const result = new Float32Array(plane * 3);
  for (let i = 0; i < plane; i++) {
    for (let c = 0; c < 3; c++) {
      result[plane * c + i] = bgr
        ? pixels[i * 4 + 2 - c]
        : pixels[i * 4 + c] / 127.5 - 1;
    }
  }
  return new ort.Tensor("float32", result, [1, 3, n, n]);
}
function baseline(frame: ImageBitmap | OffscreenCanvas, face: Face) {
  gray.clearRect(0, 0, 64, 64);
  gray.drawImage(frame, face.x, face.y, face.w, face.h, 0, 0, 64, 64);
  const rgba = gray.getImageData(0, 0, 64, 64).data;
  const data = new Float32Array(4096);
  for (let i = 0; i < data.length; i++) {
    const j = i * 4;
    data[i] =
      Math.round(0.299 * rgba[j] + 0.587 * rgba[j + 1] + 0.114 * rgba[j + 2]) /
      255;
  }
  return new ort.Tensor("float32", data, [1, 64, 64, 1]);
}
async function analyze(
  frame: ImageBitmap,
  models: Awaited<ReturnType<typeof initialize>>,
) {
  const [yunet] = models;
  const { width, height } = frame;
  const ratio = size / Math.max(width, height);
  const w = width * ratio,
    h = height * ratio;
  detector.fillStyle = "black";
  detector.fillRect(0, 0, size, size);
  detector.drawImage(frame, (size - w) / 2, (size - h) / 2, w, h);
  const outputs = await yunet.run({ input: channels(detector, true) });
  const faces = detect(
    Object.fromEntries(
      Object.entries(outputs).map(([k, v]) => [k, v.data as Float32Array]),
    ),
    width,
    height,
  );
  // Never assign a shared score to a group or alternate between people.
  if (faces.length !== 1) return { count: faces.length };
  const face = faces[0];
  return {
    count: 1,
    reading: { face, ...(await classify(frame, face, models)) },
  };
}
type Models = Awaited<ReturnType<typeof initialize>>;
async function classify(
  frame: ImageBitmap | OffscreenCanvas,
  face: Face,
  models: Models,
) {
  const [, mobile, mini] = models;
  aligned.resetTransform();
  aligned.fillStyle = "black";
  aligned.fillRect(0, 0, 112, 112);
  aligned.setTransform(...alignment(face.points));
  aligned.drawImage(frame, 0, 0);
  const logits = (await mobile.run({ data: channels(aligned) })).label
    .data as Float32Array;
  const output = await mini.run({
    [mini.inputNames[0]]: baseline(frame, face),
  });
  const original = Array.from(output[mini.outputNames[0]].data as Float32Array);
  return { modern: probabilities(logits), original };
}

// Run once per explicitly requested snapshot in a disposable worker.
// Keep the face geometry fixed. Only the source pixels change between trials.
async function experiment(frame: ImageBitmap, models: Models) {
  const { reading } = await analyze(frame, models);
  if (!reading) {
    self.postMessage({
      error: "The snapshot needs one detectable face. Try a different frame.",
    });
    return;
  }
  const { face, original, modern } = reading;
  const { x, y, w, h } = face;
  const ctx = new OffscreenCanvas(frame.width, frame.height).getContext("2d")!;
  const crop = surface(420);
  crop.drawImage(frame, x, y, w, h, 0, 0, 420, 420);
  const preview = crop.canvas.transferToImageBitmap();
  self.postMessage(
    { preview, ratio: w / h, baseline: { original, modern } },
    { transfer: [preview] },
  );
  ctx.fillStyle = "#808080";
  for (let i = 0; i < total; i++) {
    const offset = patch(i);
    ctx.clearRect(0, 0, frame.width, frame.height);
    ctx.drawImage(frame, 0, 0);
    ctx.fillRect(
      x + w * offset.x,
      y + h * offset.y,
      w * patchFraction,
      h * patchFraction,
    );
    const scores = await classify(ctx.canvas, face, models);
    self.postMessage({ index: i, scores, done: i === total - 1 });
  }
}
self.onmessage = async ({
  data: { frame, base, id, experiment: runExperiment },
}) => {
  try {
    const models = await (sessions ??= initialize(base));
    if (runExperiment) return await experiment(frame, models);
    const start = performance.now();
    const result = await analyze(frame, models);
    self.postMessage({ id, ...result, ms: performance.now() - start });
  } catch (error) {
    console.error(error);
    sessions = undefined;
    self.postMessage({ id, error: true });
  } finally {
    frame.close();
  }
};
