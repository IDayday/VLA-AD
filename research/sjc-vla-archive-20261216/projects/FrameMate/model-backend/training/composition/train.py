"""Fit and check a constrained hold classifier on independent CC0 photo groups."""

import argparse
import hashlib
import io
import json
import sys
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

BACKEND = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BACKEND))
from framing.alignment import alignment_features
from framing.composition import CompositionModel, box_guidance

MANIFEST = Path(__file__).with_name("photos.json")
LABELS = ("hold", "left", "right", "up", "down")
MAX_SHIFT = .14


def fetch_photo(row, directory):
    path = directory / row["sha256"]
    if not path.exists():
        req = urllib.request.Request(row["url"], headers={
            "User-Agent": "FrameMate/1.0 (CC0 composition research)",
        })
        with urllib.request.urlopen(req, timeout=40) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != row["sha256"]:
            raise ValueError(f"Changed source bytes: {row['source']}")
        path.write_bytes(data)
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != row["sha256"]:
        raise ValueError(f"Hash mismatch: {path}")
    with Image.open(io.BytesIO(data)) as raw:
        return ImageOps.exif_transpose(raw).convert("RGB")


def views(image):
    # Weak supervision: the photographer's reference center is the target.
    # Derivatives all share the source's aspect and identical resampling.
    width, height = image.size
    positions = [
        ("hold", 1., .5, .5), ("hold", .72, .5, .5), ("left", .72, .64, .5),
        ("right", .72, .36, .5), ("up", .72, .5, .64), ("down", .72, .5, .36),
    ]
    for label, extent, cx, cy in positions:
        half = extent / 2
        window = image.crop(((cx-half)*width, (cy-half)*height,
                             (cx+half)*width, (cy+half)*height))
        window.thumbnail((480, 480), Image.Resampling.LANCZOS)
        yield label, np.asarray(window)


def partition(author):
    code = int.from_bytes(hashlib.sha256(author.casefold().strip().encode()).digest()[:4])
    fold = code % 10
    return "train" if fold < 6 else "dev" if fold < 8 else "test"


def collect(directory, manifest=MANIFEST):
    model = CompositionModel(alignment_path="baseline")
    data = []
    for row in json.loads(manifest.read_text()):
        image = fetch_photo(row, directory)
        for target, rgb in views(image):
            proposals, grid = model.predict(rgb, spatial=True)
            direction = box_guidance(proposals[0][0])["direction"] if proposals else "none"
            features = alignment_features(proposals, rgb, grid).tolist() if proposals else []
            data.append(dict(photo=row["id"], split=partition(row["author"]), target=target,
                             base=direction, features=features))
    return data


def eligible(row):
    return row["base"] in LABELS[1:] and row["features"][0] <= MAX_SHIFT


def fit(rows):
    train = [r for r in rows if r["split"] == "train" and eligible(r)
             and (r["target"] == "hold" or r["target"] == r["base"])]
    values = np.array([r["features"] for r in train])
    mean = values.mean(axis=0)
    hand = values[:, :-512] - mean[:-512]
    deep = values[:, -512:] - mean[-512:]
    # Fit eight independent semantic components on training authors only.
    _, _, vectors = np.linalg.svd(deep, full_matrices=False)
    axes = vectors[:8].T
    design = np.column_stack((hand, deep @ axes))
    std = design.std(axis=0).clip(min=1e-5)
    x = torch.tensor(design / std, device="cuda", dtype=torch.float32)
    y = torch.tensor([r["target"] == "hold" for r in train], dtype=x.dtype, device=x.device)
    # Balance aligned and moving examples separately during calibration.
    sw = torch.where(y > 0, .5 / y.mean(), .5 / (1 - y.mean()))
    w = torch.zeros(x.shape[1], device=x.device, requires_grad=True)
    b = torch.zeros((), device=x.device, requires_grad=True)
    optimizer = torch.optim.LBFGS([w, b], max_iter=60, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(x @ w + b, y, weight=sw)
        loss = loss + .1 * w.square().sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    latent = w.detach().cpu().numpy() / std
    coef = np.concatenate((latent[:-8], axes @ latent[-8:]))
    return {"coefficients": coef.tolist(), "bias": float(b.item() - coef @ mean),
            "max_shift": MAX_SHIFT}


def score(rows, weights=None):
    totals, correct = Counter(), Counter()
    for r in rows:
        result = r["base"]
        if weights and eligible(r):
            logit = np.dot(r["features"], weights["coefficients"]) + weights["bias"]
            if logit >= weights["threshold"]:
                result = "hold"
        target = r["target"]
        totals[target] += 1
        correct[target] += result == target
    moving = sum(correct[k] for k in LABELS[1:])
    return {"sources": len({r["photo"] for r in rows}), "total": dict(totals),
            "correct": dict(correct), "moving": moving, "hold": correct["hold"],
            "balanced": sum(correct[k] / totals[k] for k in LABELS) / len(LABELS)}


def choose(rows, weights):
    dev = [r for r in rows if r["split"] == "dev"]
    base = score(dev)
    best = None
    for threshold in np.arange(-.5, 1.51, .1):
        rule = weights | {"threshold": round(float(threshold), 2)}
        report = score(dev, rule)
        # Choose on dev only, preserving at least 95% of the baseline's
        # correct movements. Require a macro-averaged gain on five directions.
        if report["moving"] < base["moving"] * .95 or report["balanced"] <= base["balanced"]:
            continue
        key = (report["balanced"], report["moving"], threshold)
        if best is None or key > best[0]:
            best = key, rule
    return best[1] if best else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=BACKEND/"artifacts/composition-train")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    rows = collect(args.directory)
    fitted = fit(rows)
    selected = choose(rows, fitted)
    # Even odds is the fixed diagnostic threshold if dev selection fails.
    # Evaluate this same frozen rule on all splits without selecting on test.
    weights = selected or (fitted | {"threshold": 0.0})
    serialized = json.dumps(weights, indent=2) + "\n"
    (args.directory / "candidate.json").write_text(serialized)

    groups = {split: [r for r in rows if r["split"] == split]
              for split in ("train", "dev", "test")}
    groups["blind"] = collect(args.directory, MANIFEST.with_name("blind.json"))
    report = {}
    eligible_for_use = selected is not None
    for split, group in groups.items():
        before, after = score(group), score(group, weights)
        report[split] = {"base": before, "candidate": after}
        print(split, json.dumps(report[split]))
        if split in ("test", "blind"):
            eligible_for_use &= (after["balanced"] > before["balanced"]
                                 and after["hold"] > before["hold"]
                                 and after["moving"] >= before["moving"] * .95)
    (args.directory / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    if not eligible_for_use:
        raise SystemExit("Candidate retained for diagnostics; selection criteria failed")
    args.output.write_text(serialized)


if __name__ == "__main__":
    main()
