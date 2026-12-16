import type { Scores } from "./experiment.ts";
import { labels } from "./vision.ts";

export function scoreDifference(scores: Scores, index: number) {
  const modern = scores.modern.at(index);
  const original = scores.original.at(index);
  if (index < 0 || modern === undefined || original === undefined) {
    throw new RangeError("Expected a score from each model for this label");
  }
  return { modern, original, points: Math.abs(modern - original) * 100 };
}

export function sortLabels(scores: Scores, order: string) {
  return labels
    .map((name, index) => {
      const { modern, original, points } = scoreDifference(scores, index);
      const value =
        order === "gap" ? points : order === "original" ? original : modern;
      return { name, index, value };
    })
    .sort((a, b) =>
      order === "name" ? a.name.localeCompare(b.name) : b.value - a.value,
    )
    .map(({ index }) => index);
}
