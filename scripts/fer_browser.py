"""Send local FER test pixels through the built browser worker, with no stored images."""

import base64
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from fer_data import CLASSES, load
from fer_evaluate import assess

root = Path(__file__).resolve().parents[1]
splits, counts = load(sys.argv[1])
images, truth = splits["PrivateTest"]
p = subprocess.Popen(
    ["node", "scripts/worker-benchmark.mjs"],
    cwd=root,
    stdin=subprocess.PIPE,
    stdout=subprocess.PIPE,
    text=True,
)
pred = {"shared_mini": [], "shared_mobile": []}
with p:
    for start in range(0, len(images), 32):
        data = []
        for image in images[start : start + 32]:
            # Match the 320-pixel detector experiment before sending bytes to the browser.
            image = cv2.resize(image, (320, 320))
            data.append(base64.b64encode(cv2.imencode(".png", image)[1]).decode())
        p.stdin.write(json.dumps(data) + "\n")
        p.stdin.flush()
        batch = json.loads(p.stdout.readline())
        for a, b in batch:
            pred["shared_mini"].append(a)
            pred["shared_mobile"].append(b)
        if start % 320 == 0:
            print(start, flush=True)
    p.stdin.close()
    if p.wait(timeout=30):
        raise RuntimeError("Browser test failed")
scores = assess(truth, pred)
a = np.array(pred["shared_mini"]) == truth
b = np.array(pred["shared_mobile"]) == truth
diff = b.astype(float) - a
rng = np.random.default_rng(38)
interval = np.quantile([rng.choice(diff, len(diff)).mean() for _ in range(3000)], [0.025, 0.975])
Path(sys.argv[2]).write_text(
    json.dumps(
        {
            "classes": CLASSES,
            "counts": counts,
            "results": scores,
            "first_only": int((a & ~b).sum()),
            "second_only": int((b & ~a).sum()),
            "paired_image_bootstrap_95": interval.tolist(),
        },
        indent=2,
    )
    + "\n"
)
