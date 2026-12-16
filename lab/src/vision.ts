// Canonical order follows the archived FER2013 model.
export const labels = [
  "Angry",
  "Disgust",
  "Fear",
  "Happy",
  "Sad",
  "Surprised",
  "Neutral",
];
export type Box = { x: number; y: number; w: number; h: number };
export type Face = Box & { points: number[]; score: number };
export type Reading = { face: Face; modern: number[]; original: number[] };
export type Analysis = { count: number; reading?: Reading; ms: number };
export const size = 320;

export function probabilities(logits: ArrayLike<number>) {
  const ordered = [0, 1, 2, 3, 5, 6, 4].map((i) => logits[i]);
  const max = Math.max(...ordered);
  const exp = ordered.map((v) => Math.exp(v - max));
  const sum = exp.reduce((a, b) => a + b, 0);
  if (!Number.isFinite(sum)) throw Error("Invalid model output");
  return exp.map((v) => v / sum);
}

export function overlap(a: Box, b: Box) {
  const width = Math.max(
    0,
    Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x),
  );
  const height = Math.max(
    0,
    Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y),
  );
  const common = width * height;
  return common / (a.w * a.h + b.w * b.h - common);
}

export function suppress(boxes: Face[]) {
  const faces: Face[] = [];
  for (const box of boxes.sort((a, b) => b.score - a.score)) {
    if (!faces.some((other) => overlap(box, other) > 0.3)) faces.push(box);
  }
  return faces;
}

// Decode the three YuNet feature maps, removing the letterbox padding.
export function detect(
  outputs: Record<string, Float32Array>,
  width: number,
  height: number,
) {
  const scale = Math.max(width, height) / size;
  const dx = (size * scale - width) / 2,
    dy = (size * scale - height) / 2;
  const candidates: Face[] = [];
  for (const stride of [8, 16, 32]) {
    const cls = outputs["cls_" + stride],
      obj = outputs["obj_" + stride];
    const boxes = outputs["bbox_" + stride],
      kps = outputs["kps_" + stride];
    const cols = size / stride,
      unit = stride * scale;
    for (let i = 0; i < cls.length; i++) {
      const score = Math.sqrt(
        Math.max(0, Math.min(1, cls[i])) * Math.max(0, Math.min(1, obj[i])),
      );
      if (score < 0.75) continue;
      const col = i % cols,
        row = Math.floor(i / cols);
      const cx = (col + boxes[i * 4]) * unit - dx,
        cy = (row + boxes[i * 4 + 1]) * unit - dy;
      const w = Math.exp(boxes[i * 4 + 2]) * unit,
        h = Math.exp(boxes[i * 4 + 3]) * unit;
      const x = Math.max(0, cx - w / 2),
        y = Math.max(0, cy - h / 2);
      const right = Math.min(width, cx + w / 2),
        bottom = Math.min(height, cy + h / 2);
      if (right - x < 24 || bottom - y < 24) continue;
      const points = Array.from(
        { length: 10 },
        (_, j) =>
          kps[i * 10 + j] * unit + (j % 2 ? row * unit - dy : col * unit - dx),
      );
      candidates.push({ x, y, w: right - x, h: bottom - y, score, points });
    }
  }
  return suppress(candidates);
}

// Least squares similarity transform from five landmarks into a 112 px crop.
export const template = [
  38.2946, 51.6963, 73.5318, 51.5014, 56.0252, 71.7366, 41.5493, 92.3655,
  70.7299, 92.2041,
];
export function alignment(
  src: number[],
): [number, number, number, number, number, number] {
  const mean = (p: number[], i: number) =>
    (p[i] + p[i + 2] + p[i + 4] + p[i + 6] + p[i + 8]) / 5;
  const x = mean(src, 0),
    y = mean(src, 1),
    u = mean(template, 0),
    v = mean(template, 1);
  let dot = 0,
    cross = 0,
    norm = 0;
  for (let i = 0; i < 10; i += 2) {
    const X = src[i] - x,
      Y = src[i + 1] - y,
      U = template[i] - u,
      V = template[i + 1] - v;
    dot += X * U + Y * V;
    cross += X * V - Y * U;
    norm += X * X + Y * Y;
  }
  if (!(norm > 0)) throw Error("Invalid landmarks");
  const a = dot / norm,
    b = cross / norm;
  return [a, b, -b, a, u - a * x + b * y, v - b * x - a * y];
}
