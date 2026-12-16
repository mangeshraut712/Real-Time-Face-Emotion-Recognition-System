"""Read the FER2013 JPEG release without extracting it or saving individual records."""

import hashlib
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

CLASSES = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]
SPLITS = ("Training", "PublicTest", "PrivateTest")


def load(path):
    records = {k: [] for k in SPLITS}
    with ZipFile(path) as z:
        for key in sorted(z.namelist()):
            if key.endswith("/"):
                continue
            _, label, name = key.split("/")
            split = name.split("_")[0]
            pic = cv2.imdecode(np.frombuffer(z.read(key), np.uint8), cv2.IMREAD_GRAYSCALE)
            if pic is None or pic.shape != (48, 48):
                raise ValueError("Invalid FER crop")
            records[split].append((pic, CLASSES.index(label), hashlib.sha256(pic).digest()))
    if [len(records[k]) for k in SPLITS] != [28709, 3589, 3589]:
        raise ValueError("Expected FER2013 split counts")
    # Preserve the full test set. Exclude all test matches from validation and training.
    # Drop label conflicts and repeats outside the test set.
    result, counts, blocked = {}, {}, set()
    for split in reversed(SPLITS):
        seen, conflicts = {}, set()
        for _, label, digest in records[split]:
            if seen.setdefault(digest, label) != label:
                conflicts.add(digest)
        kept, used = [], set()
        for img, label, digest in records[split]:
            if split != "PrivateTest" and (
                digest in blocked or digest in conflicts or digest in used
            ):
                continue
            kept.append((img, label))
            used.add(digest)
        counts[split] = {
            "raw": len(records[split]),
            "distinct": len(seen),
            "conflicting_hashes": len(conflicts),
            "overlapping_hashes": len(set(seen) & blocked),
            "retained": len(kept),
            "support": np.bincount([y for _, y in kept], minlength=7).tolist(),
        }
        blocked.update(seen)
        result[split] = (np.stack([x for x, _ in kept]), np.array([y for _, y in kept], np.int32))
    counts["zip_sha256"] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    return result, counts
