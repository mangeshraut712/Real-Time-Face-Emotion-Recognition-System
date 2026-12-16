import { test } from "node:test";
import assert from "node:assert/strict";
import { displayGap, scoreDifference, sortLabels } from "../src/score-guide.ts";

const scores = {
  modern: [0.2, 0.5, 0.125, 0.175, 0, 0, 0],
  original: [0.3, 0.375, 0.25, 0.075, 0, 0, 0],
};

test("gaps use absolute percentage points without modifying either vector", () => {
  const copy = structuredClone(scores);
  assert.deepEqual(scoreDifference(scores, 2), {
    modern: 0.125,
    original: 0.25,
    points: 12.5,
  });
  assert.deepEqual(sortLabels(scores, "gap").slice(0, 2), [1, 2]);
  assert.deepEqual(scores, copy);
});

test("each sort uses the selected column and keeps label indices", () => {
  assert.deepEqual(sortLabels(scores, "modern"), [1, 0, 3, 2, 4, 5, 6]);
  assert.deepEqual(sortLabels(scores, "original"), [1, 0, 2, 3, 4, 5, 6]);
  assert.deepEqual(sortLabels(scores, "name"), [0, 1, 2, 3, 6, 4, 5]);
});

test("displayed gaps use rounded score operands and preserve small bounds", () => {
  assert.equal(displayGap(0.3646, 0.0194), "34.6");
  assert.equal(displayGap(0.0194, 0.3646), "34.6");
  assert.equal(displayGap(0.99996, 0.99999), "<0.1");
  assert.equal(displayGap(0, 0), "0.0");
});

test("largest gap follows the displayed difference when rounding reverses the raw order", () => {
  const close = {
    modern: [0.3646, 0.0196, 0.3079, 0.3079, 0, 0, 0],
    original: [0.0194, 0.3654, 0.3076, 0.3076, 0, 0, 0],
  };
  assert.equal(displayGap(0.3646, 0.0194), "34.6");
  assert.equal(displayGap(0.0196, 0.3654), "34.5");
  assert.deepEqual(sortLabels(close, "gap").slice(0, 2), [0, 1]);
});

test("bounded gaps rank between zero and a full tenth", () => {
  const close = {
    modern: [0, 0.0002, 0.0011, 0.9987, 0, 0, 0],
    original: [0, 0.0004, 0.00209, 0.99751, 0, 0, 0],
  };
  assert.equal(displayGap(0.0002, 0.0004), "<0.1");
  assert.deepEqual(sortLabels(close, "gap"), [2, 3, 1, 0, 4, 5, 6]);
});
