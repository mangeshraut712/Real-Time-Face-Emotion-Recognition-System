import { test } from "node:test";
import assert from "node:assert/strict";
import {
  alignment,
  template,
  detect,
  probabilities,
  suppress,
} from "../src/vision.ts";

test("MobileFaceNet class order maps into the FER2013 order and handles large logits", () => {
  for (const [i, target] of [0, 1, 2, 3, 6, 4, 5].entries()) {
    const scores = probabilities(
      Array.from({ length: 7 }, (_, j) => (i === j ? 1000 : -1000)),
    );
    assert.equal(scores[target], 1);
    assert.equal(
      scores.reduce((a, b) => a + b),
      1,
    );
  }
  assert.throws(() => probabilities([NaN]));
});
test("five landmark transform recovers a rotated, scaled and translated template", () => {
  const data = template.map((_, i) =>
    i % 2 ? 2 * template[i - 1] + 15 : 200 - 2 * template[i + 1],
  );
  const [a, b, c, d, e, f] = alignment(data);
  for (let i = 0; i < 10; i += 2) {
    assert.ok(Math.abs(a * data[i] + c * data[i + 1] + e - template[i]) < 1e-5);
    assert.ok(
      Math.abs(b * data[i] + d * data[i + 1] + f - template[i + 1]) < 1e-5,
    );
  }
  assert.throws(() => alignment(new Array(10).fill(0)));
});
test("nonmaximum suppression drops duplicates and keeps distinct faces", () => {
  const box = { x: 0, y: 0, w: 100, h: 100, score: 0.9 };
  const other = { ...box, x: 102 };
  assert.deepEqual(suppress([{ ...box, x: 2, score: 0.85 }, box, other]), [
    box,
    other,
  ]);
});
test("YuNet decoder removes vertical padding and clips boxes", () => {
  const out = {};
  for (const s of [8, 16, 32]) {
    for (const [prefix, length] of Object.entries({
      cls: 1,
      obj: 1,
      bbox: 4,
      kps: 10,
    }))
      out[prefix + "_" + s] = new Float32Array(length);
  }
  out.cls_32[0] = out.obj_32[0] = 0.9;
  out.bbox_32.set([0.25, 3, 0, 0]);
  out.kps_32.set([0.5, 3]);
  const [face] = detect(out, 640, 320);
  assert.deepEqual([face.x, face.y, face.w, face.h], [0, 0, 48, 64]);
  assert.deepEqual(face.points.slice(0, 2), [32, 32]);
});
