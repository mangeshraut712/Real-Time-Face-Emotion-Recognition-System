import type { Reading } from "./vision.ts";

export type Scores = Pick<Reading, "modern" | "original">;
export const sides = ["original", "modern"] as const;
export const across = 9;
export const total = across * across;
export const patchFraction = 0.25;

// Move the mask from edge to edge without sampling outside the detected face.
export function patch(index: number) {
  const step = (1 - patchFraction) / (across - 1);
  return { x: (index % across) * step, y: Math.floor(index / across) * step };
}
export function cell(x: number, y: number) {
  const coordinate = (v: number) =>
    Math.max(
      0,
      Math.min(
        across - 1,
        Math.round(
          ((v - patchFraction / 2) * (across - 1)) / (1 - patchFraction),
        ),
      ),
    );
  return coordinate(y) * across + coordinate(x);
}
export function peak(values: number[]) {
  return values.indexOf(Math.max(...values));
}
export function effect(baseline: Scores, masks: Scores[], target: number) {
  const changes = sides.map((key) =>
    masks.map((row) => 100 * (row[key][target] - baseline[key][target])),
  );
  const strength = masks.map((_, i) =>
    Math.max(Math.abs(changes[0][i]), Math.abs(changes[1][i])),
  );
  return {
    changes,
    strongest: peak(strength),
    scale: Math.max(0, ...strength),
  };
}

// The activity prototype analyzed rolling clips of 16 frames. Here a window
// measures output stability without retaining frames or smoothing predictions.
export function stability(recent: Scores[]) {
  if (recent.length < 2) return "";
  const changes = sides.map(
    (key) =>
      recent.slice(1).filter((v, i) => peak(v[key]) !== peak(recent[i][key]))
        .length,
  );
  const agree = recent.filter(
    (r) => peak(r.original) === peak(r.modern),
  ).length;
  return `Last ${recent.length} consecutive scores · Models agree on ${agree}/${recent.length} · ${changes[0]} label changes in 2020 · ${changes[1]} in 2026`;
}

export function flipped(baseline: Scores, masks: Scores[]) {
  return masks.flatMap((r, i) =>
    sides.some((key) => peak(r[key]) !== peak(baseline[key])) ? [i] : [],
  );
}
