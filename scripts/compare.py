"""Paired CPU experiment with the original cascade and the new detector.

By default, use only synthetic images shipped with the site. A private JSONL
manifest can supply single-face images with independently assigned labels.
"""

import argparse
import json
import platform
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT / "lab/public"
WEIGHTS = PUBLIC / "weights"
LABELS = ["angry", "disgust", "fear", "happy", "sad", "surprised", "neutral"]
POINTS = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ]
)


def session(name):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    return ort.InferenceSession(str(WEIGHTS / name), options, providers=["CPUExecutionProvider"])


def align(img, xy):
    design = []
    for x, y in xy:
        design.extend([[x, -y, 1, 0], [y, x, 0, 1]])
    a, b, u, v = np.linalg.lstsq(design, POINTS.ravel(), rcond=None)[0]
    return cv.warpAffine(img, np.array([[a, -b, u], [b, a, v]]), (112, 112))


class Experiment:
    def __init__(self):
        self.haar = cv.CascadeClassifier(
            str(ROOT / "haarcascade_files/haarcascade_frontalface_default.xml")
        )
        self.yunet = cv.FaceDetectorYN.create(
            str(WEIGHTS / "yunet.onnx"), "", (320, 320), 0.75, 0.3
        )
        self.mini = session("mini-xception.onnx")
        self.mobile = session("mobilefacenet.onnx")

    def archived(self, image):
        gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
        boxes = self.haar.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
        if len(boxes) == 0:
            return 0, None
        x, y, w, h = max(boxes, key=lambda face: face[2] * face[3])
        crop = cv.resize(gray[y : y + h, x : x + w], (64, 64)).astype(np.float32) / 255
        return len(boxes), self.mini.run(None, {"gray": crop[None, :, :, None]})[0][0]

    def current(self, image):
        h, w = image.shape[:2]
        scale = 320 / max(w, h)
        dx, dy = (320 - w * scale) / 2, (320 - h * scale) / 2
        padded = cv.warpAffine(image, np.array([[scale, 0, dx], [0, scale, dy]]), (320, 320))
        _, faces = self.yunet.detect(padded)
        if faces is None:
            return 0, None
        faces = [face for face in faces if min(face[2:4]) / scale >= 24]
        if len(faces) != 1:
            return len(faces), None
        points = (faces[0][4:14].reshape(5, 2) - [dx, dy]) / scale
        crop = align(image, points)
        rgb = cv.cvtColor(crop, cv.COLOR_BGR2RGB).astype(np.float32) / 127.5 - 1
        logits = self.mobile.run(None, {"data": rgb.transpose(2, 0, 1)[None]})[0][0]
        exp = np.exp(logits - logits.max())
        return 1, (exp / exp.sum())[[0, 1, 2, 3, 5, 6, 4]]


def inputs(manifest):
    if manifest:
        for i, line in enumerate(manifest.read_text().splitlines(), 1):
            entry = json.loads(line)
            label = LABELS.index(entry["label"])
            image = cv.imread(str(manifest.parent / entry["path"]))
            if image is None:
                raise ValueError(f"Cannot read image at line {i}")
            yield str(i), image, label
        return
    for file in ["portrait", "second"]:
        image = cv.imread(str(PUBLIC / (file + ".webp")))
        h, w = image.shape[:2]
        yield file, image, None
        yield file + "-dim", cv.convertScaleAbs(image, alpha=0.3), None
        yield (
            file + "-roll30",
            cv.warpAffine(image, cv.getRotationMatrix2D((w / 2, h / 2), 30, 1), (w, h)),
            None,
        )
        yield (
            file + "-small",
            cv.copyMakeBorder(cv.resize(image, (384, 256)), 384, 384, 576, 576, cv.BORDER_CONSTANT),
            None,
        )
    yield "blank", np.zeros_like(image), None
    yield "pair", np.hstack([image, image]), None


def metrics(truth, predicted):
    matrix = np.zeros((7, 8), dtype=int)
    for t, p in zip(truth, predicted, strict=True):
        matrix[t, 7 if p is None else p] += 1
    tp = matrix.diagonal()
    denom = matrix.sum(axis=1) + matrix[:, :7].sum(axis=0)
    f1 = np.divide(2.0 * tp, denom, out=np.zeros(7), where=denom > 0)
    return {
        "coverage": float(1 - matrix[:, 7].sum() / len(truth)),
        "accuracy_including_abstentions": float(tp.sum() / len(truth)),
        "macro_f1_seven_classes": float(f1.mean()),
        "confusion_last_column_abstain": matrix.tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    cv.setNumThreads(1)
    exp = Experiment()
    paths = {"archived": exp.archived, "current": exp.current}
    rows = []
    truth = []
    predictions = {k: [] for k in paths}
    for key, image, label in inputs(args.manifest):
        h, w = image.shape[:2]
        image = cv.resize(image, (640, int(640 * h / w)), interpolation=cv.INTER_AREA)
        truth.append(label)
        row = {"case": key}
        for name, method in paths.items():
            count, scores = method(image)
            index = int(scores.argmax()) if scores is not None else None
            predictions[name].append(index)
            row[name] = {
                "detections": count,
                "top": LABELS[index] if index is not None else None,
                "score": round(float(scores[index]), 5) if index is not None else None,
            }
        timings = {k: [] for k in paths}
        for iteration in range(args.repeats):
            for name in list(paths)[:: (-1 if iteration % 2 else 1)]:
                start = perf_counter()
                paths[name](image)
                timings[name].append((perf_counter() - start) * 1000)
        for name in paths:
            row[name]["median_ms"] = round(float(np.median(timings[name])), 2)
        rows.append(row)
    if not rows:
        parser.error("empty manifest")
    report = {
        "platform": platform.system() + " " + platform.machine(),
        "opencv": cv.__version__,
        "onnxruntime": ort.__version__,
        "repeats": args.repeats,
        "classes": LABELS,
        "rows": rows,
    }
    if args.manifest:
        report["metrics"] = {k: metrics(truth, p) for k, p in predictions.items()}
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
