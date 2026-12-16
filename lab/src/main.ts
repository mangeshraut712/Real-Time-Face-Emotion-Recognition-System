import { explore } from "./heatmap.ts";
import { stability, type Scores } from "./experiment.ts";
import { renderStudy } from "./study.ts";
import "./style.css";
import { sortLabels, scoreDifference, displayGap } from "./score-guide.ts";
import {
  createIcons,
  ScanSearch,
  Focus,
  ArrowUpRight,
  ScanFace,
  Columns2,
  BookOpen,
  ShieldCheck,
  Scan,
  Video,
  Square,
  ImageUp,
  RotateCcw,
  Download,
  ChevronRight,
  Info,
  X,
} from "lucide";
import { labels, type Analysis, type Face } from "./vision.ts";

createIcons({
  icons: {
    ScanSearch,
    Focus,
    ArrowUpRight,
    ScanFace,
    Columns2,
    BookOpen,
    ShieldCheck,
    Scan,
    Video,
    Square,
    ImageUp,
    RotateCcw,
    Download,
    ChevronRight,
    Info,
    X,
  },
});
const el = <T extends HTMLElement = HTMLElement>(s: string) =>
  document.querySelector<T>(s)!;
const photo = el<HTMLImageElement>("#photo"),
  video = el<HTMLVideoElement>("#video");
const overlay = el<HTMLCanvasElement>("#overlay"),
  picker = el<HTMLInputElement>("#file");
const save = el<HTMLButtonElement>("#export"),
  notes = el<HTMLDialogElement>("#notes");
const demo = photo.src,
  base = new URL("./weights/", document.baseURI).href;
const worker = new Worker(new URL("./inference.worker.ts", import.meta.url), {
  type: "module",
});
let id = 0,
  compare = false,
  marks = true,
  current: Analysis | undefined;
let stream: MediaStream | undefined,
  url: string | undefined,
  timer = 0;
let openExperiment = location.hash === "#experiment";
let alternate = openExperiment;
const recent: Scores[] = [];
const explain = el<HTMLButtonElement>("#explain");

let source: "demo" | "image" | "camera" | "stopped" = "demo";
let epoch = 0;
type Sample = {
  elapsedMs: number;
  inferenceMs: number;
  modern: number[];
  original: number[];
};
const history: Sample[] = [];
const sort = el<HTMLSelectElement>("#sort");
const label = el<HTMLSelectElement>("#label");
const examples = [el("#first-sample"), el("#second-sample")];
labels.forEach((item, i) => {
  label.add(new Option(item, String(i)));
});
let followLargest = true;
const rows = labels.map((label) => {
  const row = document.createElement("div");
  row.className = "score";
  row.innerHTML =
    "<span>" +
    label +
    '</span><div><div class="track"><div></div></div><div class="track old"><div></div></div></div><b></b><b class="old"></b>';
  el("#scores").append(row);
  return row;
});
function notice(message = "") {
  el("#notice").hidden = !message;
  el("#notice").textContent = message;
}
function draw(face?: Face) {
  const ctx = overlay.getContext("2d")!;
  ctx.clearRect(0, 0, overlay.width, overlay.height);
  if (!marks || !face) return;
  const { x, y, w, h, points } = face;
  const scale = overlay.width / 720;
  const d = Math.min(w, h) * 0.14;
  ctx.strokeStyle = "#dcff79";
  ctx.lineWidth = 2.6 * scale;
  ctx.lineCap = "round";
  ctx.shadowColor = "#2225";
  ctx.shadowBlur = 4 * scale;
  for (const a of [0, 1])
    for (const b of [0, 1]) {
      const left = x + w * a,
        top = y + h * b;
      ctx.beginPath();
      ctx.moveTo(left + (a ? -d : d), top);
      ctx.lineTo(left, top);
      ctx.lineTo(left, top + (b ? -d : d));
      ctx.stroke();
    }
  ctx.fillStyle = ctx.strokeStyle;
  for (let i = 0; i < 10; i += 2) {
    ctx.beginPath();
    ctx.arc(points[i], points[i + 1], 2.8 * scale, 0, 2 * Math.PI);
    ctx.fill();
  }
}
function plot() {
  const summary = el("#stability");
  summary.textContent = stability(recent);
  summary.hidden = !summary.textContent;
  el(".timeline").hidden = history.length < 2;
  if (history.length < 2) return;
  el("#history-count").textContent = history.length + " scored frames";
  const chart = el<HTMLCanvasElement>("#chart");
  chart.width = chart.clientWidth * 2;
  chart.height = 180;
  const ctx = chart.getContext("2d")!;
  for (const key of ["original", "modern"] as const) {
    ctx.beginPath();
    ctx.strokeStyle = key === "modern" ? "#087968" : "#c65322";
    ctx.lineWidth = 3;
    history.forEach((sample, i) =>
      ctx.lineTo(
        (i * chart.width) / (history.length - 1),
        176 - Math.max(...sample[key]) * 172,
      ),
    );
    ctx.stroke();
  }
}
const pct = (score: number) =>
  score >= 0.9995
    ? ">99.9%"
    : score > 0 && score < 0.0005
      ? "<0.1%"
      : (score * 100).toFixed(1) + "%";
function updateGuide() {
  // Only the two built-in examples participate in this exercise.
  const reading = source === "demo" ? current?.reading : undefined;
  el("#lesson").hidden = !reading;
  if (!reading) return;
  if (followLargest) label.selectedIndex = sortLabels(reading, "gap")[0];
  const index = label.selectedIndex;
  const { modern, original } = scoreDifference(reading, index);
  el("#new-score").textContent = pct(modern);
  el("#old-score").textContent = pct(original);
  el("#new-bar").style.width = modern * 100 + "%";
  el("#old-bar").style.width = original * 100 + "%";
  const amount = displayGap(modern, original);
  el("#gap").textContent =
    label.selectedOptions[0].text + " · " + amount + " percentage points";
}

function render() {
  const r = current?.reading;
  const status = current
    ? current.count === 0
      ? "No face"
      : current.count > 1
        ? "Multiple faces"
        : ""
    : source === "stopped"
      ? "Stopped"
      : "Waiting…";
  const best = (scores: number[]) => scores.indexOf(Math.max(...scores));
  for (const key of ["modern", "original"] as const) {
    const scores = r?.[key];
    el("#" + key).textContent = scores ? labels[best(scores)] : status;
    el(key === "modern" ? "#percent" : "#old-percent").textContent = scores
      ? pct(Math.max(...scores))
      : "";
  }
  el("#faces").textContent = current
    ? current.count + " face" + (current.count === 1 ? "" : "s")
    : source === "camera"
      ? "Waiting for video…"
      : source === "stopped"
        ? "Stopped"
        : "Loading models…";
  el("#latency").textContent = current ? Math.round(current.ms) + " ms" : "";
  el("#hint").textContent =
    current && !r
      ? "Keep one face in view to see scores."
      : compare
        ? "Both models use the same detection. A higher score does not establish higher accuracy."
        : "Each bar shows one label’s share of the model output. The seven scores total 100% before rounding.";
  const isExample = source === "demo";
  el(".score-order").hidden = !isExample;
  sort.disabled = !r;
  const order = r
    ? sortLabels(r, isExample ? sort.value : "modern")
    : rows.map((_, index) => index);
  updateGuide();
  rows.forEach((row, i) => {
    row.classList.toggle("best", !!r && best(r.modern) === i);
    (["modern", "original"] as const).forEach((key, j) => {
      const score = r?.[key][i];
      row.querySelectorAll("b")[j].textContent =
        score === undefined ? "—" : pct(score);
      row.querySelectorAll<HTMLElement>(".track div")[j].style.width =
        (score ?? 0) * 100 + "%";
    });
  });
  // One DOM order serves both visual and screen-reader navigation. Only move
  // displaced rows so successive frames with stable rankings are inexpensive.
  const scores = el("#scores");
  order.forEach((index, position) => {
    const row = rows.at(index);
    const currentRow = scores.children.item(position);
    if (row && currentRow !== row) scores.insertBefore(row, currentRow);
  });
  draw(r?.face);
  explain.disabled = !r;
  explain.querySelector("span")!.textContent =
    source === "camera" ? "Freeze & explore heatmaps" : "Explore heatmaps";
  save.disabled = !history.length;
  plot();
}
function mode(value: boolean) {
  compare = value;
  document.body.classList.toggle("comparison", compare);
  el("#analysis").setAttribute("aria-pressed", String(!compare));
  el("#compare").setAttribute("aria-pressed", String(compare));
  el(".summary.old").hidden = !compare;
  el("#results-title").textContent = compare
    ? "Model comparison"
    : "Expression scores";
  render();
}
function release() {
  id++;
  clearTimeout(timer);
  stream?.getTracks().forEach((track) => track.stop());
  stream = undefined;
  video.srcObject = null;
  if (url) URL.revokeObjectURL(url);
  url = undefined;
}
function change(next: typeof source) {
  release();
  source = next;
  const live = source === "camera";
  const stopped = source === "stopped";
  el("#source").textContent = {
    demo: "Demo image",
    image: "Local image",
    camera: "Live camera",
    stopped: "Camera off",
  }[source];
  el("#next").hidden = source !== "demo";
  examples.forEach((button, i) => {
    button.setAttribute(
      "aria-pressed",
      String(source === "demo" && Number(alternate) === i),
    );
  });
  if (source === "demo")
    el("#source").textContent = alternate ? "Demo 2 / 2" : "Demo 1 / 2";
  el(".source").classList.toggle("live", live);
  el("#start").hidden = live;
  el("#stop").hidden = !live;
  video.hidden = !live;
  photo.hidden = live || stopped;
  if (photo.hidden) photo.removeAttribute("src");
  if (!stopped) {
    history.length = 0;
    recent.length = 0;
  }
  current = undefined;
  notice();
  render();
  epoch = performance.now();
  return id;
}
function fail(message: string) {
  change("stopped");
  notice(message);
}
async function frame(token: number) {
  if (token !== id) return;
  try {
    const input = source === "camera" ? video : photo;
    const w = input === video ? video.videoWidth : photo.naturalWidth;
    const h = input === video ? video.videoHeight : photo.naturalHeight;
    const scale = Math.min(1, 1280 / Math.max(w, h));
    const bitmap = await createImageBitmap(input, {
      resizeWidth: Math.max(1, Math.round(w * scale)),
      resizeHeight: Math.max(1, Math.round(h * scale)),
    });
    if (token !== id) {
      bitmap.close();
      return;
    }
    if (overlay.width !== bitmap.width || overlay.height !== bitmap.height) {
      overlay.width = bitmap.width;
      overlay.height = bitmap.height;
    }
    worker.postMessage({ id: token, frame: bitmap, base }, [bitmap]);
  } catch {
    if (token === id)
      fail("Cannot read this frame. Reset or try a different source.");
  }
}
worker.onmessage = ({ data }) => {
  if (data.id !== id) return;
  if (data.error) {
    fail("Model loading or inference failed. Check the connection and reset.");
    return;
  }
  current = data as Analysis;
  if (current.reading) {
    const { modern, original } = current.reading;
    history.push({
      elapsedMs: Math.round(performance.now() - epoch),
      inferenceMs: current.ms,
      modern,
      original,
    });
    if (history.length > 300) history.shift();
    if (source === "camera") {
      recent.push({ modern, original });
      if (recent.length > 16) recent.shift();
    }
  } else recent.length = 0;
  render();
  if (openExperiment) {
    openExperiment = false;
    if (source === "demo" && current.reading) explain.click();
  }
  if (source === "camera") {
    const token = id;
    timer = window.setTimeout(() => frame(token), Math.max(0, 80 - current.ms));
  }
};
worker.onerror = () =>
  fail(
    "The analysis worker could not start. Try a current browser and reload.",
  );
async function show(file?: File) {
  const token = change(file ? "image" : "demo");
  photo.alt = file ? "Selected local image" : "Synthetic sample portrait";
  photo.src = file
    ? (url = URL.createObjectURL(file))
    : alternate
      ? new URL("second.webp", demo).href
      : demo;
  try {
    await photo.decode();
    if (token === id) await frame(token);
  } catch {
    if (token === id)
      fail("Cannot decode the image. Choose a JPEG, PNG or WebP file.");
  }
}
explain.onclick = () => {
  if (!current?.reading) return;
  const live = source === "camera";
  const snapshot = createImageBitmap(live ? video : photo, {
    resizeWidth: overlay.width,
    resizeHeight: overlay.height,
  });
  if (live) change("stopped");
  void explore(snapshot, base);
};
el("#start").onclick = async () => {
  const token = change("camera");
  if (!navigator.mediaDevices?.getUserMedia) {
    fail("Camera needs HTTPS or localhost and browser support.");
    return;
  }
  try {
    const incoming = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "user", width: { ideal: 960 } },
      audio: false,
    });
    if (token !== id) {
      incoming.getTracks().forEach((track) => track.stop());
      return;
    }
    stream = incoming;
    for (const track of incoming.getVideoTracks())
      track.onended = () => {
        if (token === id)
          fail("The camera disconnected. Start it again or open an image.");
      };
    video.srcObject = incoming;
    await video.play();
    await frame(token);
  } catch {
    if (token === id)
      fail("Camera unavailable. Check permission or open an image instead.");
  }
};
el("#stop").onclick = () => change("stopped");
el("#demo").onclick = () => {
  sort.value = "modern";
  followLargest = true;
  alternate = false;
  void show();
};
el("#next").onclick = () => {
  alternate = !alternate;
  void show();
};
el("#open").onclick = () => picker.click();
picker.onchange = () => {
  const file = picker.files?.[0];
  picker.value = "";
  if (!file) return;
  if (
    !["image/jpeg", "image/png", "image/webp"].includes(file.type) ||
    file.size > 16 * 1024 * 1024
  ) {
    // A rejected selection replaces the previous source just like a decode
    // failure. A normal camera stop keeps its saved timeline.
    history.length = 0;
    recent.length = 0;
    fail("Choose a JPEG, PNG or WebP image up to 16 MB.");
    return;
  }
  void show(file);
};
el("#marks").onclick = () => {
  marks = !marks;
  el("#marks").setAttribute("aria-pressed", String(marks));
  draw(current?.reading?.face);
};
examples.forEach((button, i) => {
  button.onclick = () => {
    const reload = source !== "demo" || alternate !== Boolean(i);
    alternate = Boolean(i);
    followLargest = true;
    sort.value = "gap";
    if (reload) void show();
    mode(true);
  };
});
sort.onchange = () => {
  if (sort.value === "original" || sort.value === "gap") mode(true);
  else render();
};
label.onchange = () => {
  followLargest = false;
  updateGuide();
};
el("#largest").onclick = () => {
  followLargest = true;
  sort.value = "gap";
  mode(true);
};
el("#analysis").onclick = () => {
  if (sort.value !== "name") sort.value = "modern";
  mode(false);
};
el("#compare").onclick = () => mode(true);
el("#about").onclick = () => notes.showModal();
el("#close").onclick = () => notes.close();
save.onclick = () => {
  const json = JSON.stringify(
    {
      version: 1,
      labels,
      modern: "MobileFaceNet",
      original: "mini-XCEPTION",
      detector: "YuNet",
      samples: history,
    },
    null,
    2,
  );
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([json], { type: "application/json" }));
  a.download = "expression-scores.json";
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
};
const stopHidden = () => {
  if (source === "camera") change("stopped");
};
document.addEventListener("visibilitychange", () => {
  if (document.hidden) stopHidden();
});
window.addEventListener("pagehide", stopHidden);
window.addEventListener("resize", plot);
void show();

renderStudy();
