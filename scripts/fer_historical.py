"""Reconstruct the October 2019 reference detection rule on pre-cropped FER inputs."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from compare import Experiment
from fer_data import CLASSES, load
from fer_evaluate import assess

data, counts = load(sys.argv[1])
images, labels = data["PrivateTest"]
cv2.setNumThreads(1)
exp = Experiment()
pred = []
for raw in images:
    img = cv2.resize(raw, (300, 300), interpolation=cv2.INTER_AREA)
    boxes = exp.haar.detectMultiScale(img, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
    if not len(boxes):
        pred.append(None)
        continue
    # Deliberately retain the reference program's original box ordering.
    x, y, w, h = max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
    crop = cv2.resize(img[y : y + h, x : x + w], (64, 64)).astype(np.float32) / 255
    pred.append(int(exp.mini.run(None, {"gray": crop[None, :, :, None]})[0].argmax()))
report = {"classes": CLASSES, "counts": counts, "results": assess(labels, {"upstream300": pred})}
Path(sys.argv[2]).write_text(json.dumps(report, indent=2) + "\n")
