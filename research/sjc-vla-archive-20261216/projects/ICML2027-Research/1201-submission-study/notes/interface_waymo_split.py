"""Freeze Waymo scene splits and the held-out anchor using geometry only."""

import hashlib
import json
from pathlib import Path

import numpy as np


PACKAGE = Path(__file__).resolve().parents[1]
ADAPTATION = Path("/mnt/workspace/Alpamayo/1127-wod-e2e-adaptation")
VALIDATION = ADAPTATION / "work/dsw-baseline-20261122/validation"
OUT = PACKAGE / "results/interface-waymo"
MANIFEST = OUT / "split.json"


def read(path):
    return json.loads(path.read_text())


def digest(string):
    return hashlib.sha256(string.encode()).hexdigest()


def anchor_hash(reference):
    array = np.ascontiguousarray(reference, dtype="<f8")
    return hashlib.sha256(array.tobytes()).hexdigest()


def make_split():
    geometry = {frame: row["references"] for frame, row in read(VALIDATION / "labels.json").items()}
    frames = {}
    for frame in geometry:
        scene, ordinal = frame.rsplit("-", 1)
        if scene not in frames or int(ordinal) < int(frames[scene].rsplit("-", 1)[1]):
            frames[scene] = frame
    old = {key.rsplit("-", 1)[0] for key in read(ADAPTATION / "validation-smoke-ids.json")}
    scenes = sorted(frames, key=lambda scene: (scene not in old, digest("waymo-group-holdout-v1|" + scene)))
    rows = []
    for rank, scene in enumerate(scenes):
        frame = frames[scene]
        anchors = sorted(anchor_hash(ref) for ref in geometry[frame])
        # Identical-coordinate anchors have no geometric identity. If a frame
        # contains duplicates, the run must not arbitrarily consult source order.
        target = min(anchors, key=lambda key: digest(f"waymo-blind-anchor-v1|{scene}|{key}"))
        rows.append({
            "scene": scene,
            "frame": frame,
            "split": "development" if rank < 270 else "calibration" if rank < 350 else "test",
            "target": target,
            "geometry_hashes": anchors,
        })
    assert len(scenes) == 477 and old.issubset(scenes[:270])
    return rows


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    encoded = json.dumps(make_split(), indent=2) + "\n"
    if MANIFEST.exists() and MANIFEST.read_text() != encoded:
        raise RuntimeError("Existing manifest differs")
    MANIFEST.write_text(encoded)
    print(hashlib.sha256(encoded.encode()).hexdigest())
