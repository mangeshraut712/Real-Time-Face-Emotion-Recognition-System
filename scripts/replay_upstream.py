"""Replay the pinned historical reference launcher without accessing the camera."""

import hashlib
import json
import runpy
import sys
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import cv2

launcher = Path(sys.argv[1])
if (
    hashlib.sha256(launcher.read_bytes()).hexdigest()
    != "a35e6dfe817a2c6998d0fc15887c09d144fda4813f94d0f4cd5f6331739acaf1"
):
    raise ValueError("Unexpected reference launcher")
samples = [cv2.imread("lab/public/" + name + ".webp") for name in ("portrait", "second")]


class Source:
    n = 0
    released = False

    def read(self):
        self.n += 1
        return True, samples[self.n - 1].copy()

    def release(self):
        self.released = True


source = Source()
shown = []
scores = []


def record(name, img):
    shown.append([name, list(img.shape)])


def label(image, text, *args):
    if "%" in text:
        scores.append(text)
    return image


with (
    redirect_stdout(sys.stderr),
    patch.object(cv2, "VideoCapture", return_value=source),
    patch.object(cv2, "namedWindow"),
    patch.object(cv2, "imshow", side_effect=record),
    patch.object(cv2, "putText", side_effect=label),
    patch.object(cv2, "waitKey", side_effect=lambda _: ord("q") if source.n == 2 else -1),
):
    runpy.run_path(str(launcher))
assert source.released
assert len(shown) == 4
assert len(scores) == 14
print(
    json.dumps(
        {
            "reference": "e30a7e802e9ab55e83393e024d9b317d4f465698",
            "windows": shown,
            "scores": [scores[:7], scores[7:]],
            "released": source.released,
        },
        indent=2,
    )
)
