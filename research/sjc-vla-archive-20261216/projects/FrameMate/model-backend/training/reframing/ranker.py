"""Fit one pairwise logistic ranking head on B06 TRAIN; never read the blind split."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

BACKEND = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BACKEND))
from framing.ranking import box_guidance, proposal_features
from framing.simple_rule import box_iou


TIE_IOU = .04
MARGIN = .25


def ordered_pairs(proposals, target_box, target_direction):
    """A correct direction wins; two correct directions need a clear IoU difference."""
    matches = [box_guidance(box)["direction"] == target_direction for box, _ in proposals]
    ious = [box_iou(box, target_box) for box, _ in proposals]
    pairs = []
    for better, matches_target in enumerate(matches):
        if matches_target:
            for other, also_matches in enumerate(matches):
                if not also_matches or ious[better] - ious[other] > TIE_IOU:
                    pairs.append((better, other))
    return pairs


def fit(rows, device):
    differences, importance, labels = [], [], []
    frames, skipped = Counter(), Counter()
    for row in rows:
        if row["split"] != "train":
            raise ValueError("Fitting requires only TRAIN rows")
        proposals, direction = row["proposals"], row["direction"]
        pairs = ordered_pairs(proposals, row["box"], direction)
        if not pairs:
            if not proposals:
                skipped["no_proposals"] += 1
            elif any(box_guidance(box)["direction"] == direction for box, _ in proposals):
                skipped["tied_or_only_choice"] += 1
            else:
                skipped["direction_unreachable"] += 1
            continue
        x = proposal_features(proposals)
        frames[direction] += 1
        for i, j in pairs:
            differences.append(x[i] - x[j])
            importance.append(1 / len(pairs))
            labels.append(direction)

    if not differences:
        raise ValueError("No informative TRAIN pairs")
    # Normalize by the number of frames in each target direction, then by
    # the number of pairs in each frame. Duplicate proposals cannot add votes.
    weight = np.array([v / frames[d] for v, d in zip(importance, labels, strict=True)])
    weight /= weight.sum()
    values = np.stack(differences)
    scale = np.sqrt(weight @ np.square(values)).clip(min=.01)
    x = torch.tensor(values / scale, device=device, dtype=torch.float32)
    w = torch.tensor(weight, device=device, dtype=x.dtype)
    beta = torch.zeros(x.shape[1], requires_grad=True, device=device)
    optimizer = torch.optim.LBFGS([beta], max_iter=60, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        loss = w @ torch.nn.functional.softplus(-(x @ beta)) + .05 * beta.square().sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    coefficients = beta.detach().cpu().numpy() / scale
    return {"coefficients": coefficients.tolist(), "margin": MARGIN}, {
        "informative_frames": dict(frames), "skipped": dict(skipped), "pairs": len(differences),
    }


def read_rows(path, split):
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not rows or any(r["split"] != split for r in rows):
        raise ValueError(f"Expected non-empty {split} data")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True, type=Path)
    parser.add_argument("--dev", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    train, dev = read_rows(args.train, "train"), read_rows(args.dev, "dev")
    learned, counts = fit(train, "cuda:0")
    args.output.write_text(json.dumps(learned, indent=2) + "\n")
    from training.reframing.compare import evaluate

    print(json.dumps({"fit": counts, "dev": evaluate(dev, weights=learned)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
