import type { Scores } from "./experiment.ts";
import { labels } from "./vision.ts";

export function scoreDifference(scores: Scores, i: number) {
  const modern = scores.modern[i];
  const original = scores.original[i];
  return { modern, original, points: Math.abs(modern - original) * 100 };
}

export function sortLabels(scores: Scores, order: string) {
  const value = (i: number) => {
    if (order === "gap") return scoreDifference(scores, i).points;
    return order === "original" ? scores.original[i] : scores.modern[i];
  };
  return labels
    .map((_, index) => index)
    .sort((a, b) =>
      order === "name"
        ? labels[a].localeCompare(labels[b])
        : value(b) - value(a),
    );
}
