import browser from "../../docs/study/browser.json";
import cpu from "../../docs/study/evaluation.json";
import historical from "../../docs/study/historical.json";
import cnn from "../../docs/study/cnn.json";
import hog from "../../docs/study/hog.json";
import { labels } from "./vision.ts";

const rows = [
  {
    name: "Browser · shared YuNet",
    a: browser.results.shared_mini,
    b: browser.results.shared_mobile,
    description:
      "Both models see the same detection. The older model takes the box in grayscale. The new one aligns five points before scoring.",
  },
  {
    name: "CPU · separate detectors",
    a: cpu.results.haar_mini,
    b: cpu.results.yunet_mobile,
    description:
      "The 640-pixel desktop lineage is represented here by its Haar rule on a common 320-pixel input. The new pipeline uses YuNet and alignment.",
  },
  {
    name: "CPU · supplied crops",
    a: cpu.results.mini,
    b: cpu.results.mobile,
    description:
      "Each classifier receives the whole FER crop, resized to its input shape. MobileFaceNet loses its five-point alignment in this test.",
  },
  {
    name: "New training runs",
    a: hog.results.hog,
    b: cnn.results.cnn,
    description:
      "Both baselines trained on 26,912 images after exact-pixel filtering. Neither model runs on your live feed.",
  },
];
const pct = (v: number) => (v * 100).toFixed(2) + "%";
export function renderStudy() {
  const select = document.querySelector<HTMLSelectElement>("#protocol")!;
  const body =
    document.querySelector<HTMLTableSectionElement>("#metrics tbody")!;
  const context = document.querySelector<HTMLElement>("#protocol-info")!;
  const labelsRow = document.querySelectorAll("#metrics thead th");
  const draw = () => {
    const index = select.selectedIndex;
    const { a, b, description } = rows[index];
    labelsRow[1].textContent = index === 3 ? "HOG + SVM" : "mini-XCEPTION";
    labelsRow[2].textContent = index === 3 ? "CNN" : "MobileFaceNet";
    context.textContent = description;
    body.replaceChildren();
    function line(name: string, v: number, w: number) {
      const row = body.insertRow();
      const heading = document.createElement("th");
      heading.scope = "row";
      heading.textContent = name;
      row.append(heading);
      for (const score of [v, w]) {
        const cell = row.insertCell();
        cell.textContent = pct(score);
        cell.style.setProperty("--value", pct(score));
      }
    }
    line(
      "Accuracy",
      a.accuracy_including_abstentions,
      b.accuracy_including_abstentions,
    );
    line("Coverage", a.coverage, b.coverage);
    line("Macro F1", a.macro_f1_seven_classes, b.macro_f1_seven_classes);
    labels.forEach((label, i) => line(label, a.recall[i], b.recall[i]));
  };
  rows.forEach(({ name }) => select.add(new Option(name)));
  select.onchange = draw;
  draw();
  document.querySelector("#period")!.textContent = pct(
    historical.results.upstream300.accuracy_including_abstentions,
  );
}
