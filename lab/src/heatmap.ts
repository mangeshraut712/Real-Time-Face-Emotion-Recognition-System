import { labels } from "./vision.ts";
import {
  across,
  cell,
  patch,
  patchFraction,
  total,
  sides,
  peak,
  effect,
  flipped,
  type Scores,
} from "./experiment.ts";
import "./heatmap.css";

const el = <T extends HTMLElement = HTMLElement>(s: string) =>
  document.querySelector<T>(s)!;
const popup = el<HTMLDialogElement>("#experiment");
const canvases = Array.from(popup.querySelectorAll("canvas"));
const controls = el<HTMLSelectElement>("#target");
const info = el("#insight");
const progress = el<HTMLProgressElement>("#scan-progress");
const nextFlip = el<HTMLButtonElement>("#flip");
const largest = el<HTMLButtonElement>("#strongest");
const save = el<HTMLButtonElement>("#save-map");
const side = canvases[0].width;
const tiles = Array.from(popup.querySelectorAll<HTMLElement>(".ex-info"));
const mapColors = ["#ff526d", "#21e5c4"];
const overlay = document.createElement("canvas");
overlay.width = overlay.height = across;
let baseline: Scores | undefined;
let crop: ImageBitmap | undefined;
let masks: Scores[] = [];
let task: Worker | undefined;
let selected = 0;
let version = 0;

labels.forEach((label, i) => controls.add(new Option(label, String(i))));
const percent = (v: number) => (v * 100).toFixed(2) + "%";
function delta(v: number) {
  return (
    (v > 0 ? "+" : "") +
    (Math.abs(v) < 0.01 && v !== 0 ? v.toPrecision(2) : v.toFixed(2)) +
    " pp"
  );
}
function paint() {
  if (!baseline || !crop) return;
  const target = controls.selectedIndex;
  const { changes, scale } = effect(baseline, masks, target);
  const offset = patch(selected);
  const left = offset.x * side,
    top = offset.y * side,
    span = patchFraction * side;
  const sample = masks[selected];
  el("#mask-index").textContent = `Mask ${selected + 1} / ${total}`;
  el("#ex-scale").textContent = `±${delta(scale).replace("+", "")}`;
  canvases.forEach((canvas, i) => {
    const ctx = canvas.getContext("2d")!;
    ctx.drawImage(crop!, 0, 0);
    if (i === 0) {
      ctx.fillStyle = "#808080";
      ctx.fillRect(left, top, span, span);
    } else {
      const layer = overlay.getContext("2d")!;
      layer.clearRect(0, 0, across, across);
      changes[i - 1].forEach((v, k) => {
        layer.globalAlpha = scale
          ? Math.min(1, Math.abs(v) / scale) ** 0.55
          : 0;
        layer.fillStyle = mapColors[v < 0 ? 0 : 1];
        layer.fillRect(k % across, Math.floor(k / across), 1, 1);
      });
      ctx.fillStyle = "rgba(12,14,40,.46)";
      ctx.fillRect(0, 0, side, side);
      const step = (side - span) / (across - 1);
      const origin = (span - step) / 2;
      ctx.drawImage(overlay, origin, origin, across * step, across * step);
      const key = sides[i - 1],
        before = baseline![key][target];
      const title = document.createElement("strong"),
        detail = document.createElement("small");
      title.textContent =
        percent(before) + " → " + (sample ? percent(sample[key][target]) : "…");
      if (sample) {
        const d = changes[i - 1][selected];
        const prev = labels[peak(baseline![key])],
          next = labels[peak(sample[key])];
        detail.textContent =
          delta(d) +
          " · " +
          (prev === next ? next + " leads" : prev + " → " + next);
      } else detail.textContent = "Computing score change…";
      tiles[i].replaceChildren(title, detail);
    }
    ctx.lineWidth = 6;
    ctx.strokeStyle = "#111832aa";
    ctx.strokeRect(left + 3, top + 3, span - 6, span - 6);
    ctx.lineWidth = 3;
    ctx.strokeStyle = "white";
    ctx.strokeRect(left + 3, top + 3, span - 6, span - 6);
  });
  if (masks.length === total) {
    const flips = sides.map(
      (k) => masks.filter((row) => peak(row[k]) !== peak(baseline![k])).length,
    );
    info.textContent = `Of 81 masks, ${flips[0]} changed the 2020 model’s top label and ${flips[1]} changed the 2026 model’s. Changes in ${labels[target]} are in percentage points (pp).`;
  }
}
function strongest() {
  if (!baseline || masks.length !== total) return;
  selected = effect(baseline, masks, controls.selectedIndex).strongest;
  paint();
}
controls.onchange = strongest;
largest.onclick = strongest;
nextFlip.onclick = () => {
  if (!baseline || masks.length !== total) return;
  const flips = flipped(baseline, masks);
  selected = flips.find((i) => i > selected) ?? flips[0] ?? selected;
  paint();
};
for (const canvas of canvases) {
  function choose(e: PointerEvent) {
    if (!baseline || masks.length !== total) return;
    const rect = canvas.getBoundingClientRect();
    selected = cell(
      (e.clientX - rect.x) / rect.width,
      (e.clientY - rect.y) / rect.height,
    );
    paint();
  }
  canvas.onpointerdown = choose;
  canvas.onpointermove = (e) => {
    if (e.buttons === 1) choose(e);
  };
}
canvases[0].onkeydown = (e) => {
  if (masks.length !== total) return;
  const x = selected % across;
  switch (e.key) {
    case "ArrowUp":
      if (selected >= across) selected -= across;
      break;
    case "ArrowDown":
      if (selected < total - across) selected += across;
      break;
    case "ArrowRight":
      if (x < across - 1) selected++;
      break;
    case "ArrowLeft":
      if (x > 0) selected--;
      break;
    default:
      return;
  }
  e.preventDefault();
  paint();
};
save.onclick = () => {
  if (!baseline || masks.length !== total) return;
  const result = {
    labels,
    models: { original: "mini-XCEPTION", modern: "MobileFaceNet" },
    grid: across,
    patchFraction,
    fill: "#808080",
    baseline,
    masks: masks.map((r, i) => ({ offset: patch(i), ...r })),
  };
  const a = document.createElement("a");
  a.href = URL.createObjectURL(
    new Blob([JSON.stringify(result, null, 2)], { type: "application/json" }),
  );
  a.download = "expression-occlusion.json";
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
};
function clear() {
  version++;
  task?.terminate();
  task = undefined;
  crop?.close();
  crop = undefined;
  baseline = undefined;
  masks = [];
  selected = Math.floor(total / 2);
  for (const canvas of canvases)
    canvas.getContext("2d")!.clearRect(0, 0, side, side);
  for (const tile of tiles.slice(1)) tile.replaceChildren();
  el("#mask-index").textContent = "Preparing…";
  el("#ex-scale").textContent = "";
  nextFlip.disabled = true;
  controls.selectedIndex = 0;
  controls.disabled = largest.disabled = save.disabled = true;
  progress.value = 0;
  progress.hidden = false;
}
function close() {
  clear();
  popup.close();
}
el("#dismiss").onclick = close;
popup.oncancel = (e) => {
  e.preventDefault();
  close();
};
document.addEventListener("visibilitychange", () => {
  if (document.hidden && popup.open) close();
});
window.addEventListener("pagehide", () => {
  if (popup.open) close();
});
export async function explore(snapshot: Promise<ImageBitmap>, base: string) {
  clear();
  const token = version;
  popup.showModal();
  popup.scrollTop = 0;
  info.textContent = "Preparing the snapshot on this device…";
  const failed = (message: string) => {
    if (token !== version) return;
    clear();
    progress.hidden = true;
    el("#mask-index").textContent = "No result";
    info.textContent = message;
  };
  try {
    const frame = await snapshot;
    if (token !== version) {
      frame.close();
      return;
    }
    task = new Worker(new URL("./inference.worker.ts", import.meta.url), {
      type: "module",
    });
    task.onerror = () =>
      failed("Cannot run the experiment. Close it and try again.");
    task.onmessage = ({ data }) => {
      if (token !== version) {
        data.preview?.close();
        return;
      }
      if (data.error) {
        failed(
          typeof data.error === "string"
            ? data.error
            : "Could not compute these maps. Please retry.",
        );
        return;
      }
      if (data.preview) {
        crop = data.preview;
        canvases.forEach((c) => (c.style.aspectRatio = String(data.ratio)));
        const scores: Scores = data.baseline;
        baseline = scores;
        controls.selectedIndex = peak(scores.modern);
        paint();
        return;
      }
      if (data.index !== masks.length || !baseline) {
        failed("The run was interrupted. Please retry.");
        return;
      }
      masks.push(data.scores);
      progress.value = masks.length;
      if (data.done) {
        task?.terminate();
        task = undefined;
        progress.hidden = true;
        controls.disabled = largest.disabled = save.disabled = false;
        nextFlip.disabled = flipped(baseline, masks).length === 0;
        strongest();
      } else if (masks.length % across === 0) {
        info.textContent = `Comparing ${masks.length} of ${total} masks…`;
        paint();
      }
    };
    task.postMessage({ experiment: true, frame, base }, [frame]);
  } catch {
    failed("Could not read the snapshot. Please try another image.");
  }
}
