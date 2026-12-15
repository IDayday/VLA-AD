"""Train a registered multi-candidate action head and emit its two single-action decisions."""
import argparse
from contextlib import nullcontext
import os
from pathlib import Path
import sys
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from data import METHODS, ROOT, SEEDS, TASK, observation_dir, observations, read, sha, write
from model import ProposalHead, anchors, encode, loss

sys.path.insert(0, str(TASK / "src"))
from edge_student.model import TrajectoryHead
from direct_actor import trajectory_loss

CONTRACT = TASK / "research/edge-proposal-transfer.md"


def source(smoke, bone, device):
    folder = ROOT / ("smoke-labels" if smoke else "fit-labels")
    path = folder / "supervision.npz"
    info = read(folder / "labels.json")
    if info["labels_sha256"] != sha(path):
        raise ValueError("Source proposal supervision changed")
    with np.load(path, allow_pickle=False) as z:
        tokens = z["tokens"].tolist()
        labels = {k: torch.tensor(z[k], device=device) for k in ("proposals", "selected", "teacher_value", "native_value")}
    data = observations(bone, "fit", tokens, device)
    templates = anchors(data["aux"].cpu(), labels["proposals"].cpu()).to(device)
    if templates.shape != (23, 64, 8, 4):
        raise ValueError(f"Unexpected kinematic template dimensions {tuple(templates.shape)}")
    return data, labels, templates, info


def head(method, templates):
    return TrajectoryHead(192) if method == "single-world" else ProposalHead(templates)


def train(args):
    dest = location(args)
    dest.mkdir(parents=True, exist_ok=True)
    receipt = dest / "complete.json"
    if receipt.is_file():
        r = read(receipt)
        if r["weights_sha256"] != sha(dest / "weights.pt") or r["source_sha256"] != sha(Path(__file__)):
            raise ValueError("Existing proposal head differs from the registered training run")
        return
    if args.device == "cuda" and torch.cuda.device_count() != 1:
        raise ValueError("Expected one allocated device per full-grid worker")
    torch.manual_seed(args.seed)
    data, labels, templates, source_info = source(args.smoke, args.bone, args.device)
    net = head(args.method, templates).to(args.device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=.00032, weight_decay=.015)
    n = len(data["aux"])
    batch, epochs = (min(4, n), 2) if args.smoke else (64, 12)
    steps = epochs * (n // batch)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=.000032)
    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    logs = []
    started = monotonic()
    for epoch in range(epochs):
        permutation = torch.randperm(n, generator=generator).to(args.device)
        total = torch.zeros((), device=args.device)
        for i in range(n // batch):
            selected = permutation[i * batch:(i + 1) * batch]
            x = [data[k][selected] for k in ("z", "query", "aux")]
            true = labels["proposals"][selected]
            winner = labels["selected"][selected]
            optimizer.zero_grad(set_to_none=True)
            ctx = torch.autocast("cuda", dtype=torch.bfloat16) if args.device == "cuda" else nullcontext()
            with ctx:
                prediction = net(*x)
                if args.method == "single-world":
                    target = true[torch.arange(len(selected), device=args.device), winner[:, 1]]
                    objective = trajectory_loss(prediction, target)
                else:
                    poses, logits = prediction
                    objective = loss(args.method, poses, logits, true, winner,
                                     labels["teacher_value"][selected], labels["native_value"][selected])
            objective.backward()
            norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 5., error_if_nonfinite=True)
            if not torch.isfinite(objective) or not torch.isfinite(norm):
                raise ArithmeticError("Nonfinite optimization in proposal head")
            optimizer.step()
            scheduler.step()
            total += objective.detach()
        logs.append(float(total.cpu()) / (n // batch))
        print(args.bone, args.method, args.seed, epoch + 1, logs[-1], flush=True)
    weights = dest / "weights.pt"
    temp = dest / ".pending.pt"
    torch.save(net.state_dict(), temp)
    temp.replace(weights)
    write(receipt, {"status": "SOURCE_ONLY_PROPOSAL_HEAD", "bone": args.bone, "method": args.method, "seed": args.seed,
          "smoke": args.smoke, "rows": n, "epochs": epochs, "steps": steps, "batch": batch, "epoch_loss": logs,
          "trainable_parameters": sum(p.numel() for p in net.parameters()), "elapsed_s": monotonic() - started,
          "weights_sha256": sha(weights), "labels_sha256": source_info["labels_sha256"], "contract_sha256": sha(CONTRACT),
          "source_sha256": sha(Path(__file__)), "model_sha256": sha(Path(__file__).with_name("model.py")),
          "device": torch.cuda.get_device_name(0) if args.device == "cuda" else "cpu",
          "max_allocated": torch.cuda.max_memory_allocated() if args.device == "cuda" else None})


def location(args):
    return ROOT / ("smoke-grid" if args.smoke else "pilot-grid") / args.bone / f"{args.method}-{args.seed}"


def load_model(folder):
    receipt = read(folder / "complete.json")
    file = folder / "weights.pt"
    if receipt["weights_sha256"] != sha(file):
        raise ValueError("Frozen strong proposal head changed before evaluation")
    state = torch.load(file, map_location="cpu", weights_only=True)
    net = head(receipt["method"], state.get("motion_templates"))
    net.load_state_dict(state, strict=True)
    net.eval().requires_grad_(False)
    return net, receipt


@torch.inference_mode()
def emit_model(net, method, data, *, keep_menu=False):
    chosen, menus, winners = [], [], []
    for start in range(0, len(data["aux"]), 32):
        x = [data[k][start:start + 32] for k in ("z", "query", "aux")]
        if method == "single-world":
            p = net(*x).cpu().numpy()
            chosen.append(np.stack((p, p), 1))
        else:
            p, logits = net(*x)
            ids = logits.argmax(dim=1)
            a = p[torch.arange(len(p), device=p.device)[:, None], ids]
            chosen.append(a.cpu().numpy())
            winners.append(ids.cpu().numpy())
            if keep_menu:
                menus.append(p.cpu().numpy())
    return np.concatenate(chosen), (np.concatenate(menus) if menus else None), (np.concatenate(winners) if winners else None)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--bone", choices=["release", "sft-g2"], required=True)
    p.add_argument("--method", choices=METHODS, required=True)
    p.add_argument("--seed", type=int, choices=SEEDS, required=True)
    p.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    p.add_argument("--smoke", action="store_true")
    train(p.parse_args())
