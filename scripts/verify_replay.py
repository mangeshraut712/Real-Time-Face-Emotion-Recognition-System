"""Check that the desktop replay and the deployed model agree on the same inputs."""

from pathlib import Path

import cv2
import imutils
import numpy as np
import onnxruntime as ort
from keras.models import load_model
from keras.preprocessing.image import img_to_array

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT / "lab/public"


def verify():
    desktop = load_model(ROOT / "models/_mini_XCEPTION.102-0.66.hdf5", compile=False)
    deployed = ort.InferenceSession(
        str(PUBLIC / "weights/mini-xception.onnx"), providers=["CPUExecutionProvider"]
    )
    cascade = cv2.CascadeClassifier(
        str(ROOT / "haarcascade_files/haarcascade_frontalface_default.xml")
    )
    maximum = 0.0
    for name in ("portrait.webp", "second.webp"):
        image = cv2.imread(str(PUBLIC / name))
        for width in (300, 640):
            gray = cv2.cvtColor(imutils.resize(image, width=width), cv2.COLOR_BGR2GRAY)
            boxes = cascade.detectMultiScale(gray, 1.1, 5, minSize=(30, 30))
            if len(boxes) == 0:
                raise RuntimeError(f"Missing synthetic face in {name} at {width}px")
            x, y, w, h = max(boxes, key=lambda box: box[2] * box[3])
            crop = cv2.resize(gray[y : y + h, x : x + w], (64, 64))
            pixels = img_to_array(crop)[None] / 255.0
            expected = desktop([pixels], training=False).numpy()
            actual = deployed.run(None, {"gray": pixels})[0]
            np.testing.assert_equal(expected.shape, (1, 7))
            np.testing.assert_allclose(expected.sum(), 1.0, atol=1e-5)
            np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-5, equal_nan=False)
            maximum = max(maximum, float(np.max(np.abs(actual - expected))))
    print(f"Four synthetic crops passed. Maximum score difference {maximum:.2g}")


if __name__ == "__main__":
    verify()
