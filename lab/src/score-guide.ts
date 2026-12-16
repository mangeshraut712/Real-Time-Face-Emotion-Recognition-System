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
      const { modern, original } = scoreDifference(scores, index);
      const value =
        order === "gap"
          ? gapPoints(modern, original)
          : order === "original"
            ? original
            : modern;
      return { name, index, value };
    })
    .sort((a, b) =>
      order === "name" ? a.name.localeCompare(b.name) : b.value - a.value,
    )
    .map(({ index }) => index);
}

// For ordinary scores, subtract the same one-decimal percentages the reader
// sees. At the scale limits pct() uses inequalities, so compare raw values.
function gapPoints(modern: number, original: number) {
  const limited = [modern, original].some(
    (score) => score >= 0.9995 || (score > 0 && score < 0.0005),
  );
  const shown = (score: number) => Number((score * 100).toFixed(1));
  const gap = limited
    ? Math.abs(modern - original) * 100
    : Math.abs(shown(modern) - shown(original));
  // Keep bounded gaps above zero and below a displayed tenth. Round other
  // gaps before sorting so equal displayed values keep their label order.
  return limited && gap > 0 && gap < 0.1 ? gap : Number(gap.toFixed(1));
}

export function displayGap(modern: number, original: number) {
  const gap = gapPoints(modern, original);
  return gap > 0 && gap < 0.1 ? "<0.1" : gap.toFixed(1);
}
