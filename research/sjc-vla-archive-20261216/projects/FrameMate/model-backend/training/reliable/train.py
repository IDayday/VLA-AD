"""Fit the B10 boundary, box-interior and subject-class heads on licensed training images."""

import argparse
import json
from pathlib import Path
import sys
import cv2
import numpy as np
import torch
from torch.nn import functional as F

BACKEND = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BACKEND))
from framing.boundary import GRID, BoundaryHead, SpatialEncoder
from training.reframing.dataset import encode_view
from training.subject import world
from training.reliable import data


def samples(row, n, seed):
    rng = np.random.default_rng(seed ^ int(row["id"][:8], 16))
    w, h = row["size"]
    a, b, c, d = world.pixel_box(row)
    bw, bh = c - a, d - b
    # Real training examples of the second and third observations, including
    # the narrow gap where B09 commonly announces hold one step early.
    aspect, poses = world.starts(row)
    for side, view in poses.items():
        yield aspect, view
        if side != "full":
            for _ in range(2):
                view = world.move((w, h), view, side)
                yield aspect, view
    for i in range(n):
        ax, ay = world.ASPECTS[rng.integers(3)]
        unit = min(
            int(max(bw / ax, bh / ay) * rng.uniform(1.14, 1.87)), w // ax, h // ay
        )
        vw, vh = unit * ax, unit * ay
        x = rng.uniform(min(a, c - vw), max(a, c - vw))
        y = rng.uniform(min(b, d - vh), max(b, d - vh))
        side = i % 6
        if side < 4:
            part = rng.choice(
                [
                    rng.uniform(0.10, 0.42),
                    rng.uniform(0.018, 0.125),
                    rng.uniform(-0.10, 0.015),
                ]
            )
            if side == 0:
                x = a + part * bw
            elif side == 1:
                x = c - part * bw - vw
            elif side == 2:
                y = b + part * bh
            else:
                y = d - part * bh - vh
        x = int(np.clip(round(x), 0, w - vw))
        y = int(np.clip(round(y), 0, h - vh))
        yield (ax, ay), (x, y, x + vw, y + vh)


def extract(encoder, rows, n, seed):
    images = []
    margins = []
    labels = []
    patches = []
    clss = []

    def flush():
        if images:
            patch, cls = encoder(images)
            patches.append(patch.half())
            clss.append(cls.half())
            images.clear()

    for row in rows:
        with data.read_photo(row) as photo:
            box = world.pixel_box(row)
            if row["kind"] == "other":
                w, h = photo.size
                views = [((1, 1), (0, 0, w, h)), ((1, 1), tuple(map(int, box)))]
            else:
                views = samples(row, n, seed)
            for aspect, v in views:
                jpeg = encode_view(photo, v, aspect)
                rgb = cv2.cvtColor(
                    cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR),
                    cv2.COLOR_BGR2RGB,
                )
                x, y, X, Y = v
                bw, bh = X - x, Y - y
                a, b, c, d = box
                mm = [(a - x) / bw, (X - c) / bw, (b - y) / bh, (Y - d) / bh]
                if (len(labels) + seed) % 2 and row["split"] == "train":
                    rgb = np.ascontiguousarray(rgb[:, ::-1])
                    mm[0], mm[1] = mm[1], mm[0]
                images.append(rgb)
                margins.append(mm)
                labels.append(
                    0 if row["kind"] == "other" else 1 if row["kind"] == "head" else 2
                )
                if len(images) == 20:
                    flush()
    flush()
    return (
        torch.cat(patches),
        torch.cat(clss),
        torch.tensor(margins, device="cuda"),
        torch.tensor(labels, device="cuda"),
    )


def loss_for(head, x, cls, margins, labels):
    edge, reg, inside, scope = head(x, cls)
    pos = labels != 0
    axis = (torch.arange(GRID, device=x.device) + 0.5) / GRID
    left, right, top, bottom = margins.unbind(1)
    mask_x = (axis >= left[:, None]) & (axis <= 1 - right[:, None])
    mask_y = (axis >= top[:, None]) & (axis <= 1 - bottom[:, None])
    mask = mask_x[:, None, :] & mask_y[:, :, None] & pos[:, None, None]
    mask_loss = F.binary_cross_entropy_with_logits(inside, mask.float())
    # Margin is a fraction of the viewport (not object width). Train a safety
    # band inside the viewport so slight clips do not prematurely trigger hold.
    target = (margins[pos] < 0.048).float()
    cut_loss = F.binary_cross_entropy_with_logits(
        edge[pos], target, pos_weight=x.new_tensor(2.0)
    )
    geom = F.smooth_l1_loss(reg[pos], margins[pos].clamp(-0.6, 1), beta=0.04)
    return (
        cut_loss + 2.0 * geom + 0.65 * mask_loss + 0.6 * F.cross_entropy(scope, labels)
    )


def eval_head(head, dev):
    patch, cls, m, labels = dev
    edges = []
    scopes = []
    with torch.no_grad():
        for x, c in zip(patch.split(96), cls.split(96)):
            edge, _, _, s = head(x.float(), c.float())
            edges.append(edge.sigmoid())
            scopes.append(s.softmax(-1))
    scores = torch.cat(edges)
    scopes = torch.cat(scopes)
    hi, direction = scores.max(1)
    xvis = (
        1
        - (-m[:, 0]).clamp_min(0) / (1 - m[:, 0] - m[:, 1])
        - (-m[:, 1]).clamp_min(0) / (1 - m[:, 0] - m[:, 1])
    )
    yvis = (
        1
        - (-m[:, 2]).clamp_min(0) / (1 - m[:, 2] - m[:, 3])
        - (-m[:, 3]).clamp_min(0) / (1 - m[:, 2] - m[:, 3])
    )
    partial = (xvis * yvis < 0.98) & (labels != 0)
    # Movement must increase visibility and full crops with spare space should hold.
    helpful = m.gather(1, direction[:, None]).squeeze(1) < 0
    safe = (m.min(1).values > 0.065) & (labels != 0)
    a = (helpful[partial] & (hi[partial] > 0.5)).float().mean().item()
    b = (hi[safe] < 0.5).float().mean().item()
    return (a + b) / 2, dict(
        move=a, hold=b, scope=(scopes.argmax(1) == labels).float().mean().item()
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--epochs", type=int, default=28)
    p.add_argument("--views", type=int, default=23)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.manual_seed(1011)
    encoder = SpatialEncoder()
    rows = world.manifest("train") + data.manifest("train")
    train = extract(encoder, rows, args.views, 100)
    dev = extract(encoder, data.manifest("dev"), 16, 101)
    print("feature counts", len(train[0]), len(dev[0]), flush=True)
    model = BoundaryHead().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=0.0006, weight_decay=0.012)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, args.epochs, eta_min=0.00003
    )
    x, cls, margins, labels = train
    negative = (labels == 0).nonzero().flatten()
    positive = (labels != 0).nonzero().flatten()
    best = -1
    for epoch in range(args.epochs):
        model.train()
        for ids in positive[torch.randperm(len(positive), device="cuda")].split(75):
            neg = negative[
                torch.randint(len(negative), (max(1, len(ids) // 4),), device="cuda")
            ]
            idx = torch.cat((ids, neg))
            loss = loss_for(
                model, x[idx].float(), cls[idx].float(), margins[idx], labels[idx]
            )
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 4)
            opt.step()
        schedule.step()
        model.eval()
        score, metrics = eval_head(model, dev)
        print(epoch + 1, metrics, flush=True)
        if score > best:
            best = score
            torch.save(
                dict(
                    state=model.state_dict(),
                    move_threshold=0.5,
                    scope_threshold=0.90,
                    epoch=epoch + 1,
                ),
                args.output,
            )
    print("selected", best, flush=True)


if __name__ == "__main__":
    main()
