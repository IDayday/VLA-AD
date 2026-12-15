"""Prepare, fit, and export FIT-only Edge same-backbone controls."""

import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from time import monotonic

import numpy as np
import torch

from data import (OUT, TASK, batch_rows, load, load_bank, local_output, observation_bundle,
                  prepare, read, sha)
from model import CANDIDATE_METHODS, METHODS, make_head, predict, training_loss


SEEDS = (270991, 270992, 270993)
WIDTH, BATCH, EPOCHS = 192, 32, 12
LR, DECAY = .00032, .015
CONTRACT = TASK / "research/edge-student-controls.md"


def atomic_file(path, writer):
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            writer(handle)
            handle.flush()
            os.fsync(handle.fileno())
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def json_file(path, data):
    content = (json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    atomic_file(path, lambda stream: stream.write(content))


def amp(device):
    if device.type != "cuda":
        return nullcontext()
    return torch.autocast(device_type="cuda", dtype=torch.bfloat16)


def seeded_head(method, seed, device):
    torch.manual_seed(seed)
    return make_head(method, WIDTH).to(device)


def exposure(rows, seed, epoch):
    return np.random.default_rng(np.random.SeedSequence([seed, epoch])).permutation(rows)


def bank_tensor(method, device):
    return torch.from_numpy(load_bank()).to(device) if method in CANDIDATE_METHODS else None


def step(method, model, batch, optimizer, device):
    optimizer.zero_grad(set_to_none=True)
    with amp(device):
        loss = training_loss(method, model, batch)
    loss.backward()
    grad = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1., error_if_nonfinite=True)
    optimizer.step()
    return float(loss.detach()), float(grad.detach())


def fit(args):
    device = torch.device(args.device)
    out = local_output(args.out)
    out.mkdir(parents=True, exist_ok=True)
    proof = read(args.bundle / "complete.json")
    expected_smoke = proof["smoke"] and 1 <= proof["rows"] <= 8
    expected_formal = not proof["smoke"] and proof["rows"] == 5120
    if not ((args.smoke and expected_smoke) or (not args.smoke and expected_formal)):
        raise ValueError("Match the FIT mode to either the registered engineering bundle or all 5,120 FIT scenes")
    batch_size, epochs = (proof["rows"], 2) if args.smoke else (BATCH, EPOCHS)
    identity = {"method": args.method, "seed": args.seed, "width": WIDTH,
                "fit_sha256": sha(args.bundle / "complete.json"), "feature_plan_sha256": proof["feature_plan_sha256"],
                "contract_sha256": sha(CONTRACT), "batch": batch_size, "epochs": epochs, "smoke": args.smoke,
                "sources_sha256": {name: sha(Path(__file__).with_name(name))
                                    for name in ("data.py", "model.py", "train.py")}}
    checkpoint = out / "checkpoint.pt"
    receipt, weights = out / "complete.json", out / "weights.pt"
    if receipt.exists():
        final = read(receipt)
        if final["identity"] != identity or final["weights_sha256"] != sha(weights):
            raise ValueError("Existing final weights differ from this experiment")
        return final
    model = seeded_head(args.method, args.seed, device)
    _, inputs = observation_bundle(args.bundle, train_method=args.method, device=device)
    menu = bank_tensor(args.method, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=DECAY)
    steps_per_epoch = proof["rows"] // batch_size
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps_per_epoch * epochs, eta_min=.1 * LR)
    history = []
    if checkpoint.exists():
        state = torch.load(checkpoint, weights_only=True, map_location=device)
        if state["identity"] != identity:
            raise ValueError("Attempted to resume using different data or settings")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["schedule"])
        history = state["history"]
    started = monotonic()
    for epoch in range(len(history), epochs):
        order = exposure(proof["rows"], args.seed, epoch)
        costs = []
        for rows in order.reshape(-1, batch_size):
            indices = torch.as_tensor(rows, device=device)
            loss, _ = step(args.method, model, batch_rows(inputs, indices, menu), optimizer, device)
            schedule.step()
            costs.append(loss)
        history.append({"epoch": epoch + 1, "mean_loss": float(np.mean(costs))})
        state = {"identity": identity, "history": history, "model": model.state_dict(),
                 "optimizer": optimizer.state_dict(), "schedule": schedule.state_dict()}
        atomic_file(checkpoint, lambda stream: torch.save(state, stream))
        print(json.dumps(history[-1]), flush=True)
    atomic_file(weights, lambda stream: torch.save(model.state_dict(), stream))
    status = "FIT_ENGINEERING_WEIGHTS" if args.smoke else "FIT_ONLY_WEIGHTS_FROZEN"
    result = {"status": status, "identity": identity, "history": history,
              "parameters": sum(parameter.numel() for parameter in model.parameters()),
              "session_wall_s": monotonic() - started, "weights_sha256": sha(weights)}
    json_file(receipt, result)
    return result


def export(args):
    out = local_output(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    receipt = read(args.weights / "complete.json")
    weights = args.weights / "weights.pt"
    identity = receipt["identity"]
    method = identity["method"]
    weights_sha = sha(weights)
    if (receipt["status"] != "FIT_ONLY_WEIGHTS_FROZEN" or receipt["weights_sha256"] != weights_sha
            or identity["contract_sha256"] != sha(CONTRACT)):
        raise ValueError("Expected frozen FIT-only model weights")
    proof = read(args.bundle / "complete.json")
    role = proof["role"]
    if role == "confirm":
        choice = read(args.confirmation) if args.confirmation else {}
        if (choice.get("status") != "DESIGN_FROZEN_FOR_CONFIRMATION"
                or weights_sha not in choice.get("weights_sha256", ())):
            raise ValueError("Weights were not frozen for CONFIRM")
    elif role != "design":
        raise ValueError("Export accepts only DESIGN or frozen CONFIRM")
    if proof["feature_plan_sha256"] != identity["feature_plan_sha256"]:
        raise ValueError("FIT and evaluation features come from different Edge feature plans")
    if (out / "complete.json").exists():
        raise FileExistsError(out / "plans.npz")
    _, inputs = observation_bundle(args.bundle, device=device)
    model = seeded_head(method, identity["seed"], device).eval()
    model.load_state_dict(torch.load(weights, weights_only=True, map_location=device))
    bank = load_bank() if method in CANDIDATE_METHODS else None
    commands, choices = [], []
    for start in range(0, proof["rows"], BATCH):
        part = batch_rows(inputs, slice(start, start + BATCH))
        with amp(device):
            poses, selected = predict(method, model, part["z"], part["query"], part["aux"], bank)
        commands.append(poses.float().cpu().numpy())
        if selected is not None:
            choices.append(selected.cpu().numpy())
    trajectories = np.concatenate(commands)
    if trajectories.shape != (proof["rows"], 8, 3) or not np.isfinite(trajectories).all():
        raise ValueError("Expected exactly one finite eight-pose trajectory per requested token")
    tokens, indices = (load(args.bundle / f"{key}.npy") for key in ("token", "index"))
    arrays = {"tokens": tokens, "indices": indices, "poses": trajectories}
    if choices:
        arrays["static_ids"] = np.concatenate(choices)
    path = out / "plans.npz"
    atomic_file(path, lambda stream: np.savez(stream, **arrays))
    result = {"status": "PLANS_READY_FOR_NATIVE_SCORING", "role": role, "count": proof["rows"],
              "method": method, "seed": identity["seed"], "weights_sha256": weights_sha,
              "bundle_sha256": sha(args.bundle / "complete.json"), "plans_sha256": sha(path)}
    json_file(out / "complete.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    pack = commands.add_parser("prepare")
    pack.add_argument("--role", choices=("fit", "design", "confirm"), required=True)
    pack.add_argument("--features", type=Path, required=True)
    pack.add_argument("--plans", type=Path, required=True)
    pack.add_argument("--out", type=Path, required=True)
    pack.add_argument("--confirmation", type=Path)
    pack.add_argument("--smoke", action="store_true")
    train = commands.add_parser("fit")
    train.add_argument("--method", choices=METHODS, required=True)
    train.add_argument("--seed", type=int, choices=SEEDS, required=True)
    train.add_argument("--bundle", type=Path, required=True)
    train.add_argument("--out", type=Path, required=True)
    train.add_argument("--device", default="cuda:0")
    train.add_argument("--smoke", action="store_true", help="Use the engineering bundle and mark its weights as such")
    infer = commands.add_parser("export")
    infer.add_argument("--weights", type=Path, required=True)
    infer.add_argument("--bundle", type=Path, required=True)
    infer.add_argument("--out", type=Path, required=True)
    infer.add_argument("--confirmation", type=Path)
    infer.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.command == "prepare":
        result = prepare(args.role, args.features, args.plans, args.out,
                         smoke=args.smoke, confirmation=args.confirmation)
    else:
        result = fit(args) if args.command == "fit" else export(args)
    print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
