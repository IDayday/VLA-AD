"""Fit the optional landscape rescue head on independent licensed development photos."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
from urllib.request import Request, urlopen

import cv2
import numpy as np
import torch
from torch.nn.functional import softplus

BACKEND = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BACKEND))
from framing.scene import SceneModel, calibrated_scene, quality_reason, scene_from_scores


def read_rgb(row, cache):
    path = cache / f"{row['id']}.jpg"
    if not path.is_file():
        request = Request(row["url"], headers={"User-Agent": "FrameMate/1B (photography research)"})
        with urlopen(request, timeout=30) as response:
            body = response.read(2_000_001)
        if len(body) > 2_000_000 or hashlib.sha256(body).hexdigest() != row["sha256"]:
            raise ValueError(f"Unexpected contents for {row['page']}")
        path.write_bytes(body)
    body = path.read_bytes()
    if hashlib.sha256(body).hexdigest() != row["sha256"]:
        raise ValueError(f"Source checksum mismatch for {path}")
    bgr = cv2.imdecode(np.frombuffer(body, dtype=np.uint8), cv2.IMREAD_COLOR)
    # Match the phone's visible field of view; panoramic thumbnails otherwise
    # occupy only a narrow strip after CLIP's letterboxing.
    h, w = bgr.shape[:2]
    target = min((3 / 4, 1, 4 / 3), key=lambda aspect: abs(np.log(w / h / aspect)))
    cw, ch = min(w, round(h * target)), min(h, round(w / target))
    x, y = (w - cw) // 2, (h - ch) // 2
    return cv2.cvtColor(bgr[y:y + ch, x:x + cw], cv2.COLOR_BGR2RGB)


def fit(features, labels):
    # One sigmoid on frozen image embeddings. Give positives and negatives equal
    # total loss weight; shrink the coefficients to limit sensitivity to single photos.
    x = torch.tensor(np.stack(features), device="cuda")
    y = torch.tensor([1 if label == "landscape" else -1 for label in labels], device="cuda")
    w = torch.zeros(x.shape[1], device="cuda", requires_grad=True)
    b = torch.zeros((), device="cuda", requires_grad=True)
    optimizer = torch.optim.Adam([w, b], lr=0.05)
    for _ in range(250):
        loss = softplus(-y * (x @ w + b))
        loss = (loss[y == 1].mean() + loss[y == -1].mean()) / 2 + 0.0007 * w.square().sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return w.detach().cpu().numpy(), b.detach().cpu().numpy()


def evaluate(rows, weights):
    hits = Counter()
    totals = Counter()
    admitted_negatives = 0
    for row, features, scores, quality in rows:
        label = row["label"]
        if quality:
            decision = {"reason": quality}
        elif weights is None:
            decision = scene_from_scores(scores)
        else:
            weight, bias = weights
            decision = calibrated_scene(scores, features @ weight + bias)
        totals[label] += 1
        if label == "low_confidence":
            admitted_negatives += "scene" in decision
            hits[label] += "reason" in decision
        else:
            hits[label] += decision.get("scene") == label
    return {"correct": dict(hits), "total": dict(totals), "released_negatives": admitted_negatives}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=BACKEND / "artifacts/calibration-development/images")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = json.loads(Path(__file__).with_name("photos.json").read_text())
    rows.extend(json.loads(Path(__file__).with_name("additional-validation.json").read_text()))
    args.cache.mkdir(exist_ok=True, parents=True)
    model = SceneModel()
    sets = {"train": [], "valid": [], "additional": []}
    for row in rows:
        rgb = read_rgb(row, args.cache)
        embedding = model.image_embedding(rgb)
        sets[row["split"]].append((row, embedding[0].cpu().numpy(), model.text_scores(embedding), quality_reason(rgb)))
    train = sets["train"]
    weights = fit([entry[1] for entry in train], [entry[0]["label"] for entry in train])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, weight=weights[0], bias=weights[1])
    for name, entries in sets.items():
        print(name, json.dumps({"baseline": evaluate(entries, None), "candidate": evaluate(entries, weights)}))


if __name__ == "__main__":
    main()
