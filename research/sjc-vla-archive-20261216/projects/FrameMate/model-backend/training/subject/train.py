"""Train the single-frame cut-edge head using only annotated training photographers."""

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from framing.scene import SceneModel
from framing.subject import EdgeHead, patches
from training.reframing.dataset import encode_view
from training.subject.world import (
    ASPECTS,
    manifest,
    pixel_box,
    move,
    read_photo,
    starts,
)


def views(row, n, finish):
    rng = np.random.default_rng(int(row["id"][:8], 16))
    width, height = row["size"]
    a, b, c, d = pixel_box(row)
    bw, bh = c - a, d - b
    aspect, poses = starts(row)
    for side, v in poses.items():
        yield aspect, v
        if finish and side != "full":
            for _ in range(2):
                v = move(row["size"], v, side)
                yield aspect, v
    for i in range(n):
        ax, ay = ASPECTS[rng.integers(3)]
        unit = min(
            int(max(bw / ax, bh / ay) * rng.uniform(1.06, 2.0)),
            width // ax,
            height // ay,
        )
        w, h = ax * unit, ay * unit
        x = rng.uniform(min(a, c - w), max(a, c - w))
        y = rng.uniform(min(b, d - h), max(b, d - h))
        side = i % 6
        if side < 4:
            part = rng.uniform(0.025, 0.48)
            if finish and i % 12 < 6:
                # Paired near-border views: slight clipping and just-safe margins.
                part = rng.uniform(-0.09, 0.15)
            if side == 0:
                x = a + part * bw
            if side == 1:
                x = c - part * bw - w
            if side == 2:
                y = b + part * bh
            if side == 3:
                y = d - part * bh - h
        x = int(np.clip(round(x), 0, width - w))
        y = int(np.clip(round(y), 0, height - h))
        yield (ax, ay), (x, y, x + w, y + h)


def targets(box, view, threshold):
    a, b, c, d = box
    l, t, r, u = view
    return (
        np.array(
            [(l - a) / (c - a), (c - r) / (c - a), (t - b) / (d - b), (d - u) / (d - b)]
        )
        > threshold
    )


def features(scene, split, n, resolution, finish):
    features = []
    labels = []
    images = []

    def flush():
        if images:
            features.append(patches(scene, images, resolution).half())
            images.clear()

    for row in manifest(split):
        with read_photo(row) as photo:
            for aspect, v in views(row, n, finish):
                data = encode_view(photo, v, aspect)
                rgb = cv2.cvtColor(
                    cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR),
                    cv2.COLOR_BGR2RGB,
                )
                images.append(rgb)
                labels.append(
                    targets(
                        pixel_box(row),
                        v,
                        -0.018 if finish and split == "train" else 0.02,
                    )
                )
                if len(images) >= 16:
                    flush()
    flush()
    return torch.cat(features), torch.tensor(
        np.stack(labels), device=scene.device, dtype=torch.float32
    )


def evaluate(head, features, y):
    with torch.no_grad():
        probs = torch.cat([head(x.float()).sigmoid() for x in features.split(96)])
        high, where = probs.max(1)
        cut = y.any(1)
        ok = y.gather(1, where[:, None]).squeeze(1) > 0
        # Count confident and correct directions on cut crops and correct holds on full crops.
        movement = (ok[cut] & (high[cut] >= 0.50)).float().mean().item()
        hold = (high[~cut] <= 0.35).float().mean().item()
        loss = F.binary_cross_entropy(probs, y).item()
    return movement, hold, loss


def fit(train, dev, epochs, seed):
    torch.manual_seed(seed)
    head = EdgeHead().cuda()
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.0007, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, epochs, eta_min=0.00004
    )
    x, y = train
    pos = ((len(y) - y.sum(0)) / y.sum(0)).sqrt()
    best = None
    for epoch in range(epochs):
        head.train()
        for idx in torch.randperm(len(y), device="cuda").split(96):
            logits = head(x[idx].float())
            loss = F.binary_cross_entropy_with_logits(logits, y[idx], pos_weight=pos)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 3)
            optimizer.step()
        scheduler.step()
        head.eval()
        movement, hold, loss = evaluate(head, *dev)
        score = (movement + hold) / 2
        if best is None or (score, -loss) > best[0]:
            best = (
                (score, -loss),
                epoch + 1,
                {k: v.detach().cpu().clone() for k, v in head.state_dict().items()},
                movement,
                hold,
            )
        if epoch % 5 == 0:
            print(
                f"epoch {epoch + 1} dev cut {movement:.3f}, complete {hold:.3f}, loss {loss:.3f}",
                flush=True,
            )
    return dict(state=best[2], cut=0.5, clear=0.35), dict(
        epoch=best[1], cut_accuracy=best[3], full_accuracy=best[4]
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--epochs", type=int, default=45)
    cli.add_argument("--views", type=int, default=33)
    cli.add_argument("--resolution", type=int, choices=(224, 320), default=224)
    cli.add_argument(
        "--finish",
        action="store_true",
        help="Train on near-complete moves and small safety margins",
    )
    cli.add_argument("--output", type=Path, required=True)
    a = cli.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    scene = SceneModel()
    train = features(scene, "train", a.views, a.resolution, a.finish)
    dev = features(scene, "dev", 20, a.resolution, a.finish)
    print("features", len(train[0]), len(dev[0]), flush=True)
    weights, metrics = fit(train, dev, a.epochs, 910)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    weights["resolution"] = a.resolution
    torch.save(weights, a.output)
    print(json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main()
