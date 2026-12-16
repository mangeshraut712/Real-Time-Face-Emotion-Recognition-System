"""Score the deployed weights on supplied FER crops and separately with their detectors."""

import json
import sys
from pathlib import Path

import cv2 as cv
import numpy as np
from compare import Experiment, metrics
from fer_data import CLASSES, load


def assess(y, predictions):
    scores = {name: metrics(y, seq) for name, seq in predictions.items()}
    for row in scores.values():
        mat = np.array(row["confusion_last_column_abstain"])
        row["recall"] = (mat.diagonal() / mat.sum(1)).tolist()
        row["correct"] = int(mat.diagonal().sum())
    return scores


def evaluate(path):
    splits, counts = load(path)
    print(counts, flush=True)
    x, y = splits["PrivateTest"]
    cv.setNumThreads(1)
    exp = Experiment()
    pred = {k: [] for k in ("mini", "mobile", "haar_mini", "yunet_mobile")}
    for i, img in enumerate(x):
        if i % 500 == 0:
            print(i, flush=True)
        mini = cv.resize(img, (64, 64)).astype(np.float32) / 255
        logits = exp.mini.run(None, {"gray": mini[None, :, :, None]})[0][0]
        pred["mini"].append(int(logits.argmax()))
        rgb = (
            cv.cvtColor(cv.resize(img, (112, 112)), cv.COLOR_GRAY2RGB).astype(np.float32) / 127.5
            - 1
        )
        output = exp.mobile.run(None, {"data": rgb.transpose(2, 0, 1)[None]})[0][0]
        pred["mobile"].append(int(output[[0, 1, 2, 3, 5, 6, 4]].argmax()))
        bgr = cv.cvtColor(cv.resize(img, (320, 320)), cv.COLOR_GRAY2BGR)
        for k, method in (("haar_mini", exp.archived), ("yunet_mobile", exp.current)):
            _, scores = method(bgr)
            pred[k].append(int(scores.argmax()) if scores is not None else None)
    results = assess(y, pred)
    paired = {}
    for a, b in [("mini", "mobile"), ("haar_mini", "yunet_mobile")]:
        correct_a = np.array(pred[a]) == y
        correct_b = np.array(pred[b]) == y
        d = correct_b.astype(float) - correct_a
        rng = np.random.default_rng(38)
        diffs = [rng.choice(d, len(y)).mean() for _ in range(3000)]
        paired[a + " vs " + b] = {
            "first_only": int((correct_a & ~correct_b).sum()),
            "second_only": int((~correct_a & correct_b).sum()),
            "second_minus_first": float(d.mean()),
            "paired_image_bootstrap_95": np.quantile(diffs, [0.025, 0.975]).tolist(),
        }
    return {"classes": CLASSES, "counts": counts, "results": results, "paired": paired}


if __name__ == "__main__":
    Path(sys.argv[2]).write_text(json.dumps(evaluate(sys.argv[1]), indent=2) + "\n")
