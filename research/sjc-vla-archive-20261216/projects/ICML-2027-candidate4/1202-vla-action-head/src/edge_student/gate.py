"""Run the normal Edge controls on a tiny, fixed TRAIN-only or synthetic check."""

import argparse
from pathlib import Path

import numpy as np
import torch

from data import batch_rows, load, load_bank, local_output, observation_bundle, sha
from model import CANDIDATE_METHODS, METHODS, predict
from train import DECAY, LR, SEEDS, amp, json_file, seeded_head, step


def synthetic(device):
    g = torch.Generator().manual_seed(SEEDS[0])
    z = torch.randn(3, 132, 2048, generator=g).bfloat16()
    query = torch.randn(3, 2048, generator=g).bfloat16()
    aux = torch.zeros(3, 24)
    aux[:, 12] = 1
    aux[:, 16] = torch.tensor([3., 5., 9.])
    gt = torch.zeros(3, 8, 3)
    time = .5 * torch.arange(1, 9)
    gt[:, :, 0] = aux[:, 16, None] * time
    teacher = gt.clone()
    teacher[:, :, 1] = .1 * time.square()
    poses = torch.stack([gt, teacher, teacher + .05], dim=1)
    components = .2 + .8 * torch.rand(3, 3, 5, generator=g)
    final = components[..., 0] * components[..., 1] * components[..., 2:].mean(-1)
    return {key: value.to(device) for key, value in locals().items() if key in
            ("z", "query", "aux", "gt", "teacher", "poses", "components")} | {"final_scores": final.to(device)}


def gate(args):
    torch.set_num_threads(2)
    out = local_output(args.out)
    out.mkdir(parents=True, exist_ok=False)
    device = torch.device(args.device)
    stats, commands = {}, []
    bank = load_bank()
    bank_on_device = torch.from_numpy(bank).to(device)
    synthetic_batch = None if args.bundle else synthetic(device)
    for method in METHODS:
        model = seeded_head(method, SEEDS[0], device)
        initial = {name: weight.detach().clone() for name, weight in model.named_parameters()}
        optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=DECAY)
        if args.bundle:
            proof, bundle = observation_bundle(args.bundle, train_method=method, device=device)
            if not proof["smoke"] or proof["rows"] > 8:
                raise ValueError("This gate is restricted to the small FIT smoke bundle")
            batch = batch_rows(bundle, slice(None), bank_on_device)
        else:
            batch = synthetic_batch
        model.eval()
        with amp(device):
            before, _ = predict(method, model, batch["z"], batch["query"], batch["aux"], bank)
        model.train()
        pairs = [step(method, model, batch, optimizer, device) for _ in range(2)]
        model.eval()
        with amp(device):
            after, choices = predict(method, model, batch["z"], batch["query"], batch["aux"], bank)
        expected = (len(batch["z"]), 8, 3)
        if before.shape != expected or after.shape != expected or not torch.isfinite(after).all():
            raise ValueError(f"{method} returned invalid single commands")
        change = max(float((weight.detach() - initial[name]).abs().max()) for name, weight in model.named_parameters())
        if not change or any(not np.isfinite(pair).all() or pair[1] <= 0 for pair in pairs):
            raise ValueError(f"{method} did not backpropagate")
        parameter_count = sum(parameter.numel() for parameter in model.parameters())
        stats[method] = {"loss": [p[0] for p in pairs], "gradient_norm": [p[1] for p in pairs],
                         "parameter_count": parameter_count, "max_parameter_update": change,
                         "max_pose_change": float((after - before).abs().max()),
                         "deploy_selected_static_ids": choices.cpu().tolist() if choices is not None else None}
        commands.extend((before.float().cpu().numpy(), after.float().cpu().numpy()))
    result = {"status": "FIT_ENGINEERING_GATE_COMPLETE" if args.bundle else "SYNTHETIC_GATE_COMPLETE",
              "device": str(device), "torch": str(torch.__version__), "cuda_abi": torch.version.cuda,
              "precision": "BF16 AMP" if device.type == "cuda" else "FP32",
              "rows": len(commands[0]), "methods": stats,
              "bundle_sha256": sha(args.bundle / "complete.json") if args.bundle else None}
    if device.type == "cuda":
        result["device_name"] = torch.cuda.get_device_name(device)
        result["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
    if args.bundle:
        tokens = load(args.bundle / "token.npy")
        names = [f"{method}-{stage}" for method in METHODS for stage in ("before", "after")]
        path = out / "candidates.npz"
        np.savez(path, tokens=tokens, candidate_ids=np.tile(names, (len(tokens), 1)),
                 poses=np.stack(commands, axis=1))
        result["candidates_sha256"] = sha(path)
    json_file(out / "complete.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    print(gate(parser.parse_args()), flush=True)
