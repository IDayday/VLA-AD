"""Capture both frozen branches for paired evaluation on licensed reference crops."""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import torch

BACKEND = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BACKEND))
from framing.composition import CompositionModel
from framing.scene import SceneModel
from training.reframing.dataset import iter_frames


def extract(split, output):
    os.environ["FRAMEMATE_SCENE_CALIBRATION"] = "baseline"
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    composition = CompositionModel(alignment_path="baseline")
    scene = SceneModel()
    output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with NamedTemporaryFile("w", dir=output.parent, delete=False, encoding="utf8") as dest:
        temporary = Path(dest.name)
        try:
            for meta, rgb, jpeg in iter_frames(split):
                # Compute proposals even on abstained frames to distinguish a scene
                # rejection from a missing or unsuitable composition proposal.
                proposals, _ = composition.predict(rgb)
                box = meta["box"]
                row = {
                    **meta,
                    "box": [box[key] for key in ("left", "top", "right", "bottom")],
                    "jpeg_sha256": hashlib.sha256(jpeg).hexdigest(),
                    "proposals": proposals,
                    "scene_result": scene(rgb),
                }
                dest.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
                count += 1
            if not count:
                raise ValueError(f"Empty split: {split}")
            dest.flush()
            temporary.replace(output)
        finally:
            temporary.unlink(missing_ok=True)
    print(f"{split}: {count} frames, {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=["train", "dev", "blind"])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    extract(args.split, args.output)
