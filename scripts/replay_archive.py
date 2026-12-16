"""Exercise an explicitly provided, trusted local 2020 submission with a synthetic camera."""

import argparse
import json
import os
import sys
import tkinter as tk
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import cv2
import keras
import numpy as np
import tensorflow as tf

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "archive", type=Path, help="Trusted directory containing the archived Python files"
)
args = parser.parse_args()
public = Path(__file__).resolve().parents[1] / "lab/public"
sample = cv2.imread(str(public / "portrait.webp"))
other = cv2.imread(str(public / "second.webp"))
frames = [sample, np.zeros_like(sample), other]
archive = args.archive.resolve()
os.chdir(archive)
sys.path.insert(0, str(archive))
import real_time_emotion_recognition as app  # noqa: E402


class FixtureCamera:
    def __init__(self):
        self.index = 0
        self.released = False

    def read(self):
        frame = frames[self.index]
        self.index += 1
        return True, frame.copy()

    def release(self):
        self.released = True


root = tk.Tk()
root.withdraw()
feed = FixtureCamera()
output = []
with (
    redirect_stdout(sys.stderr),
    patch.object(app.cv2, "VideoCapture", return_value=feed),
    patch.object(root, "after"),
):
    gui = app.EmotionApp(root)
    for i in range(len(frames)):
        if i:
            gui.update_frame()
        bars = [
            gui.prob_canvas.itemcget(j, "text")
            for j in gui.prob_canvas.find_all()
            if gui.prob_canvas.type(j) == "text"
        ]
        output.append({"scores": bars, "image_items": len(gui.canvas.find_all())})
    gui.on_closing()
assert len(output[0]["scores"]) == 7
assert len(output[2]["scores"]) == 7
assert feed.released
print(
    json.dumps(
        {
            "python": sys.version.split()[0],
            "tensorflow": tf.__version__,
            "keras": keras.__version__,
            "numpy": np.__version__,
            "opencv": cv2.__version__,
            "frames": output,
            "stale_after_blank": output[0]["scores"] == output[1]["scores"],
            "released": feed.released,
        },
        indent=2,
    )
)
