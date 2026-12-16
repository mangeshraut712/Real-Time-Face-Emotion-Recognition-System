import { test } from "node:test";
import assert from "node:assert/strict";
import {
  patch,
  patchFraction,
  cell,
  flipped,
  effect,
  total,
  stability,
} from "../src/experiment.ts";
test("all masks stay inside the face and map back to their centers", () => {
  assert.equal(total, 81);
  for (let i = 0; i < total; i++) {
    const { x, y } = patch(i);
    assert(
      x >= 0 && y >= 0 && x + patchFraction <= 1 && y + patchFraction <= 1,
    );
    assert.equal(cell(x + patchFraction / 2, y + patchFraction / 2), i);
  }
  assert.equal(cell(-2, -2), 0);
  assert.equal(cell(2, 2), 80);
});
test("signed percentage points, strongest change across models and label flips", () => {
  const start = { original: [0.75, 0.25], modern: [0.25, 0.75] };
  const a = { original: [0.5, 0.5], modern: [0.25, 0.75] };
  const b = { original: [0.875, 0.125], modern: [1, 0] };
  assert.deepEqual(effect(start, [a, b], 0), {
    changes: [
      [-25, 12.5],
      [0, 75],
    ],
    strongest: 1,
    scale: 75,
  });
  assert.deepEqual(flipped(start, [a, b]), [1]);
  assert.equal(effect(start, [start], 0).scale, 0);
  assert.equal(stability([a]), "");
  assert.match(stability([a, b]), /agree on 1\/2/);
});
