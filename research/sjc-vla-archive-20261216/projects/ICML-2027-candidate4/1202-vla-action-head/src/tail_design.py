"""Calibrate and lock static-identity objectives on the original 256 TRAIN observations."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

from calibrate_levels import model_outputs
from matched_data import eligible_actions
from score_pack import PackedDriveSuprim, digest, label_proxy
from tail_orbit import audit_duplicates, tail_objective
from train_data import embedding
from train_direct import dump


def read(path):
    return json.loads(Path(path).read_text())


def training_panel():
    root = Path("runtime/corpus-raw")
    source = Path("runs/raw-mechanism-v1/reversal-s1/weights.pt")
    load = lambda name: np.load(root / "TRAIN" / f"{name}.npy", mmap_mode="r", allow_pickle=False)
    tokens = load("token")
    rng = np.random.default_rng(270483)
    ix = np.sort(rng.choice(len(tokens), 256, replace=False))
    state, gt = load("aux")[ix], load("gt")[ix]
    anchor = model_outputs(root, source, ix)
    bank = PackedDriveSuprim(Path("results/drivesuprim-pack"))
    v1 = np.load("results/dawam-v1-pack/TRAIN.npy", mmap_mode="r")
    poses = np.ascontiguousarray(bank.poses_2hz)
    local = eligible_actions(state, poses, 192)
    near = cKDTree(embedding(poses)).query(embedding(gt), k=32)[1]
    ids = np.stack([np.r_[rng.choice(a, 64, replace=False), rng.choice(len(poses), 40, replace=False),
                           rng.choice(d, 8, replace=False)] for a, d in zip(local, near, strict=True)])
    labels = np.stack([.5*label_proxy(bank.targets_at("TRAIN", int(row), ids_at)) + .5*v1[row, ids_at, 5].astype(np.float32)
                       for row, ids_at in zip(load("label_row")[ix], ids, strict=True)])
    binding = {"observations": len(ix), "checkpoint_sha256": digest(source),
               "tokens_sha256": hashlib.sha256(tokens[ix].tobytes()).hexdigest(),
               "ids_sha256": hashlib.sha256(ids.tobytes()).hexdigest()}
    old = read("records/level-gradient-calibration-final.json")
    if binding["checkpoint_sha256"] != old["source_checkpoint_sha256"] or binding["tokens_sha256"] != old["tokens_sha256"]:
        raise ValueError("Calibration must use the same original training panel and warm head")
    return anchor, torch.from_numpy(poses[ids]), torch.from_numpy(labels), torch.from_numpy(ids), binding


def main():
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    plans, actions, scores, ids, binding = training_panel()
    duplicates = audit_duplicates(actions, scores, ids)
    gradient = {}
    for mode in ("rank_true", "rank_orbit", "rank_mean", "minimax"):
        slopes = []
        for start in range(0, len(plans), 16):
            batch = slice(start, start+16)
            p = plans[batch].detach().clone().requires_grad_()
            loss, _ = tail_objective(p, actions[batch], scores[batch], ids[batch], mode)
            grad, = torch.autograd.grad(loss, p)
            slopes.extend((grad.flatten(1).norm(dim=1)*len(p)).tolist())
        gradient[mode] = float(np.mean(slopes))
        if not np.isfinite(slopes).all() or gradient[mode] <= 0:
            raise ValueError(f"Invalid TRAIN gradient for {mode}")
    reference = 0.111915
    raw = {name: reference*gradient["rank_true"]/v for name, v in gradient.items()}
    calibrated = {name: round(float(np.clip(v, .01, 1.)), 7) for name, v in raw.items()}
    source_sha = digest(Path("src/tail_orbit.py"))
    lock = {**binding, "duplicates": duplicates, "mean_plan_gradient": gradient, "unclipped": raw,
            "applied": calibrated, "contract_sha256": digest(Path("research/tail-orbit-contract.md")),
            "loss_source_sha256": source_sha, "method_source_sha256": digest(Path(__file__))}
    dump(Path("records/tail-gradient-calibration.json"), lock)
    modes = [(m,m,reference) for m in ("rank_true","rank_orbit","rank_sample","rank_censor","rank_mean")]
    modes += [("single","single",.078379),("minimax","minimax",calibrated["minimax"]),("distill","distill",0.),
              ("orbit_scale","rank_orbit",calibrated["rank_orbit"]),("mean_scale","rank_mean",calibrated["rank_mean"])]
    for formal, base, target in ((True, "config/level-confirm.json", "config/tail-confirm.json"),
                                 (False, "config/level-smoke.json", "config/tail-smoke.json")):
        common = dict(read(base)["common"], tail_source_sha256=source_sha)
        trials = []
        for seed_ix in range(1,4):
            for name, mode, coefficient in modes:
                t = {"name": f"{name}-s{seed_ix}", "mode": mode, "pref_weight": coefficient,
                     "seed": 270690+seed_ix if formal else 270530+seed_ix}
                if formal:
                    t["init"] = f"runs/raw-mechanism-v1/reversal-s{seed_ix}/weights.pt"
                trials.append(t)
        dump(Path(target), {"common": common, "trials": trials if formal else trials[:16], "calibration": lock})
    print(json.dumps({"calibrated": calibrated,"registered_arms": len(modes),"seeds": 3}), flush=True)


if __name__ == "__main__":
    main()
