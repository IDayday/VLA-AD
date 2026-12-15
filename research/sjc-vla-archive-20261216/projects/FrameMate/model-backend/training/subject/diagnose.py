"""Replay observed B04 images and count the remaining opportunity in its proposals."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from framing.composition import CompositionModel, box_guidance
from training.reframing.dataset import encode_view
from training.subject.world import (
    COMPLETE,
    manifest,
    move,
    pixel_box,
    read_photo,
    visible,
)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("traces", type=Path)
    args = cli.parse_args()
    assets = {r["id"]: r for r in manifest("dev")}
    net = CompositionModel(ranker="baseline", alignment_path="baseline")
    counts = Counter()
    seen = {}
    for line in args.traces.read_text().splitlines():
        traj = json.loads(line)
        if traj["split"] != "dev" or traj["model"] != "B04" or traj["arm"] != "follow":
            raise ValueError("Expected B04 development follow trajectories")
        row = assets[traj["id"]]
        with read_photo(row) as im:
            for e in traj["events"]:
                v = e["view"]
                key = e["jpeg_sha256"]
                if e["response"]["status"] != "ok":
                    counts["scene_or_composition_abstention"] += 1
                    continue
                if key not in seen:
                    data = encode_view(im, v, traj["aspect"])
                    assert hashlib.sha256(data).hexdigest() == key
                    bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                    proposals, _ = net.predict(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                    seen[key] = [box_guidance(b)["direction"] for b, _ in proposals]
                dirs = seen[key]
                assert dirs[0] == e["signal"]
                complete = e["visible"] >= COMPLETE
                label = "complete" if complete else "cut"
                wanted = (
                    {"hold"}
                    if complete
                    else {
                        s
                        for s in ("left", "right", "up", "down")
                        if visible(pixel_box(row), move(im.size, v, s))
                        > e["visible"] + 1e-6
                    }
                )
                counts[label + "_frames"] += 1
                counts[label + "_first_good"] += dirs[0] in wanted
                counts[label + "_any_good"] += bool(wanted.intersection(dirs))
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
