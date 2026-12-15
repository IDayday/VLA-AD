"""Learn a source-only switch between two already-frozen causal commands."""

import argparse
from datetime import datetime, timezone
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

from local_controls import blend
from transfer_new import T, digest, read, unchanged


TASK = T
ROOT = TASK / "runtime/edge-recovery-gate"
SOURCE = TASK / "runtime/edge-source-recovery"
BASE = TASK / "runtime/edge-local-consensus"
PACKAGE = TASK / "delivery/edge-g2-94-92"
REGISTER = TASK / "research/edge-recovery-gate.md"
RECOVERY = "recorded-recovery-mean"
NOMINEE = "behavior-pull-e80-r400"
ROLES = {"fit": 2048, "design": 512, "confirm": 512}
BUDGETS = (0.02, 0.05)
RULES = ("ade-switch", "shift-same-budget", "shift-matched-coverage", "unswitched", "recorded-always", "unconditional-third")
SEED = 271232


def files():
    root = SOURCE / "rosters"
    meta = {}
    recording_sets = {}
    for role, n in ROLES.items():
        roster = root / f"{role}.json"
        accepted = read(root / f"{role}-accepted.json")
        rows = read(roster)
        group = {row["recording"] for row in rows}
        if len(rows) != n or len({r["parent"] for r in rows}) != n or digest(roster) != accepted["roster"]:
            raise ValueError("Incomplete original paired source roster")
        recording_sets[role] = group
        meta[role] = {"roster": digest(roster), "rows": n, "recordings": len(group)}
    for a, b in (("fit", "design"), ("fit", "confirm"), ("design", "confirm")):
        if recording_sets[a] & recording_sets[b]:
            raise ValueError("Source recordings overlap between fitted and held-out roles")
    weights = SOURCE / "policies" / RECOVERY / "policy.json"
    lock = SOURCE / "frozen-policy.json"
    recorded = read(weights)
    if recorded["name"] != RECOVERY or recorded["frozen"] != digest(lock) or len(recorded["weights"]) != 4:
        raise ValueError("The previously frozen recovery direct head changed")
    for p, h in recorded["weights"].items():
        if not Path(p).resolve().is_relative_to(SOURCE) or digest(Path(p)) != h:
            raise ValueError("The previously frozen recovery model changed")
    before = read(BASE / "frozen-policy.json")
    delivery = read(PACKAGE / "policy.json")
    if before["single_nomination"] != NOMINEE or delivery["policy"] != NOMINEE:
        raise ValueError("The formal 94/92 nomination changed")
    return {"rosters": meta, "recorded_policy": digest(weights), "recorded_freeze": digest(lock),
            "base_freeze": digest(BASE / "frozen-policy.json"), "base_policy": digest(PACKAGE / "policy.json"),
            "delivery": digest(PACKAGE / "verification.json"), "fit_capture": digest(SOURCE / "captures/fit/complete.json"),
            "registration": digest(REGISTER), "training_seed": SEED, "budget": list(BUDGETS)}


def bind():
    lock = ROOT / "preregistered.json"
    if lock.is_file():
        verify()
    else:
        unchanged(lock, {"accepted": datetime.now(timezone.utc).isoformat(), **files()})


def verify():
    lock = read(ROOT / "preregistered.json")
    if {key: val for key, val in lock.items() if key != "accepted"} != files():
        raise ValueError("Changed prerun source or immutable deployment assets")
    return lock


def registered_heads():
    entry = spec_from_file_location("frozen_g2_package", PACKAGE / "predict.py")
    package = module_from_spec(entry)
    entry.loader.exec_module(package)
    sys.path.insert(0, str(TASK / "src/edge_recovery"))
    from source_program import load_policy
    return package.load_policy(), load_policy(SOURCE / "policies" / RECOVERY / "policy.json", "cpu")


def features(aux, paths):
    # Plans are already available when the switch must act. The future is read separately.
    yaw = paths[..., 2]
    encoded = np.concatenate((paths[..., :2], np.sin(yaw)[..., None], np.cos(yaw)[..., None]), axis=-1)
    out = np.concatenate((aux, encoded.reshape(*aux.shape[:-1], 64)), axis=-1).astype(np.float32)
    if out.shape[-1] != 88 or not np.isfinite(out).all():
        raise ValueError("Invalid causal predictor input")
    return out


def errors(paths, truth):
    offset = paths - truth
    meters = np.linalg.norm(offset[..., :2], axis=-1).mean(-1)
    wrapped = np.arctan2(np.sin(offset[..., 2]), np.cos(offset[..., 2]))
    return meters, np.abs(wrapped).mean(-1)


def capture(role, smoke=False):
    lock = verify()
    destination = ROOT / ("engineering" if smoke else "source") / role
    if (destination / "complete.json").is_file():
        source(role, smoke)
        return
    home = SOURCE / "captures" / role
    accepted = read(home / "complete.json")
    n = ROLES[role]
    if (accepted["rows"], len(set(accepted["devices"])), accepted["roster"]) != (n, 16, lock["rosters"][role]["roster"]):
        raise ValueError("Need the original 16-card paired source features")
    if accepted["registered"] != digest(TASK / "research/edge-source-recovery.md"):
        raise ValueError("Changed original time-matching capture protocol")
    data = {}
    shapes = {"z": (n, 2, 132, 2048), "q": (n, 2, 2048), "aux": (n, 2, 24), "gt": (n, 2, 8, 3)}
    for name, shape in shapes.items():
        p = home / (name + ".npy")
        if digest(p) != accepted["files"][name]:
            raise ValueError(f"Changed paired source array {p}")
        v = np.load(p, mmap_mode="r", allow_pickle=False)
        if v.shape != shape or v.dtype != (np.uint16 if name in {"z", "q"} else np.float32):
            raise ValueError(f"Unexpected causal observation or target tensor {name}, {v.shape}, {v.dtype}")
        data[name] = v
    n = 4 if smoke else n
    torch.set_num_threads(6)
    heads = registered_heads()
    all_paths = []
    with torch.inference_mode():
        for i in range(0, n, 24):
            args = []
            for name in ("z", "q", "aux"):
                x = torch.from_numpy(np.array(data[name][i:min(i+24, n)], copy=True)).flatten(0, 1)
                args.append(x.view(torch.bfloat16) if name in {"z", "q"} else x)
            plans = [head(*args).numpy().reshape(-1, 2, 8, 3) for head in heads]
            all_paths.append(np.stack(plans, axis=2))
    paths = np.concatenate(all_paths)
    target = data["gt"][:n]
    ade, yaw = errors(paths, target[:, :, None])
    x = features(data["aux"][:n], paths)
    from capture import arrays
    rows = read(SOURCE / "rosters" / (role + ".json"))[:n]
    p = destination / "data.npz"
    arrays(p, x=x, plans=paths, target=target, ade=ade, yaw=yaw,
           parent=np.array([r["parent"] for r in rows]), recordings=np.array([r["recording"] for r in rows]))
    unchanged(destination / "complete.json", {"rows": n, "shape": list(x.shape), "paired_capture": digest(home / "complete.json"),
                                               "payload": digest(p), "registered": digest(ROOT / "preregistered.json")})


def source(role, smoke=False):
    home = ROOT / ("engineering" if smoke else "source") / role
    receipt = read(home / "complete.json")
    p = home / "data.npz"
    if (receipt["payload"] != digest(p) or receipt["registered"] != digest(ROOT / "preregistered.json")
            or receipt["rows"] != (4 if smoke else ROLES[role])):
        raise ValueError("Changed source response inputs")
    with np.load(p, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def model():
    return nn.Sequential(nn.Linear(88, 32), nn.SiLU(), nn.Linear(32, 1))


def fit(smoke=False):
    torch.set_num_threads(2)
    data = source("fit", smoke)
    home = ROOT / ("engineering" if smoke else "trained")
    w = home / "weights.pt"
    if w.with_name("trained.json").is_file():
        receipt = read(w.with_name("trained.json"))
        if receipt["weights"] != digest(w) or receipt["source"] != digest(ROOT / ("engineering" if smoke else "source") / "fit/complete.json"):
            raise ValueError("Changed training output or its true input")
        return
    x = data["x"].reshape(-1, 88)
    center, scale = x.mean(0), np.maximum(x.std(0), 0.001)
    values = torch.from_numpy((x - center) / scale)
    realized = (data["ade"][..., 0] - data["ade"][..., 1]).ravel()
    target_mean, target_scale = float(realized.mean()), float(max(realized.std(), 0.001))
    targets = (torch.from_numpy((realized - target_mean) / target_scale), torch.tensor([0., 1.]).repeat(len(data["x"])))
    states, losses = {}, {}
    for kind, y in zip(("ade", "shift"), targets, strict=True):
        torch.manual_seed(SEED)
        net = model()
        opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.01)
        objective = nn.SmoothL1Loss() if kind == "ade" else nn.BCEWithLogitsLoss()
        curve = []
        for e in range(2 if smoke else 48):
            ix = np.random.default_rng(np.random.SeedSequence([SEED, e])).permutation(len(x))
            losses_e = []
            for i in range(0, len(x), 64):
                chosen = ix[i:i+64]
                loss = objective(net(values[chosen]).flatten(), y[chosen])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                losses_e.append(float(loss.detach()))
            curve.append(float(np.mean(losses_e)))
        states[kind], losses[kind] = net.state_dict(), curve
    from train import atomic_file
    home.mkdir(parents=True, exist_ok=True)
    atomic_file(w, lambda f: torch.save({"models": states, "center": torch.from_numpy(center), "scale": torch.from_numpy(scale)}, f))
    unchanged(home / "trained.json", {"rows": len(x), "parameters": sum(p.numel() for p in net.parameters()), "target_scale_m": target_scale,
                                       "target_mean_m": target_mean, "weights": digest(w), "losses": losses,
                                       "source": digest(ROOT / ("engineering" if smoke else "source") / "fit/complete.json")})


def logits(x):
    w = ROOT / "trained/weights.pt"
    if digest(w) != read(w.with_name("trained.json"))["weights"]:
        raise ValueError("Changed source-fitted weights")
    pack = torch.load(w, map_location="cpu", weights_only=True)
    values = (torch.from_numpy(np.ascontiguousarray(x)) - pack["center"]) / pack["scale"]
    scores = {}
    with torch.inference_mode():
        for key, state in pack["models"].items():
            net = model()
            net.load_state_dict(state, strict=True)
            scores[key] = net(values).squeeze(-1).numpy()
    return scores


def threshold(scores, count):
    scores = scores.ravel()
    if count >= len(scores):
        return float(-np.finfo(np.float32).max)
    return float(np.sort(scores)[len(scores) - count - 1])


def policy(plans, scores, choice):
    original, recovery = plans[..., 0, :, :], plans[..., 1, :, :]
    candidates = {"ade-switch": ("ade", "ade"), "shift-same-budget": ("shift", "detector_budget"),
                  "shift-matched-coverage": ("shift", "detector_coverage")}
    result = {}
    for rule, (score_key, threshold_key) in candidates.items():
        active = scores[score_key] > choice[threshold_key]
        result[rule] = (np.where(active[..., None, None], recovery, original), active)
    shape = original.shape[:-2]
    always, never = np.ones(shape, dtype=bool), np.zeros(shape, dtype=bool)
    mixed = blend(original.reshape(-1, 8, 3), recovery.reshape(-1, 8, 3), always.ravel()).reshape(original.shape)
    return {**result, "unswitched": (original, never), "recorded-always": (recovery, always), "unconditional-third": (mixed, always)}


def summary(data, outputs):
    groups, ix, sizes = np.unique(data["recordings"], return_inverse=True, return_counts=True)
    draws = np.random.default_rng(SEED).multinomial(len(groups), np.full(len(groups), 1/len(groups)), size=10000)
    denom = draws @ sizes
    all_rules = {}
    for name, (forecast, active) in outputs.items():
        e, h = errors(forecast, data["target"])
        a, yaw = data["ade"][..., 0] - e, data["yaw"][..., 0] - h
        values = {"clean": a[:, 0], "moved": a[:, 1], "balanced": a.mean(1)}
        stats = {}
        for label, gain in values.items():
            stat = np.bincount(ix, weights=gain)
            stats[label] = {"gain_m": float(gain.mean()), "ci95": np.quantile(draws @ stat / denom, [0.025, 0.975]).tolist()}
        all_rules[name] = {"gain": stats, "yaw_gain_rad": yaw.mean(0).tolist(), "changed": active.sum(0).tolist(),
                           "base_ADE_m": data["ade"][..., 0].mean(0).tolist(), "output_ADE_m": e.mean(0).tolist()}
    return {"recordings": len(groups), "pairs": len(data["recordings"]), "rules": all_rules}


def calibrate():
    data = source("design")
    scores = logits(data["x"])
    candidates = []
    for p in BUDGETS:
        k = int(np.floor(p * len(data["x"])))
        ade = threshold(scores["ade"][:, 0], k)
        active = scores["ade"] > ade
        detector_budget = threshold(scores["shift"][:, 0], k)
        detector_coverage = threshold(scores["shift"], int(active.sum()))
        choice = {"budget": p, "ade": ade, "detector_budget": detector_budget, "detector_coverage": detector_coverage}
        candidates.append((choice, summary(data, policy(data["plans"], scores, choice))))
    choice, results = max(candidates, key=lambda pair: pair[1]["rules"]["ade-switch"]["gain"]["balanced"]["gain_m"])
    unchanged(ROOT / "frozen-policy.json", {"status": "SOURCE_B_MULTICRITERION_FROZEN", "choice": choice,
                                            "design": results, "alternatives": [{"choice": a, "results": b} for a, b in candidates],
                                            "trained": digest(ROOT / "trained/trained.json"), "bound": digest(ROOT / "preregistered.json")})


def confirm():
    lock = ROOT / "frozen-policy.json"
    met = read(lock)
    if met["trained"] != digest(ROOT / "trained/trained.json") or met["bound"] != digest(ROOT / "preregistered.json"):
        raise ValueError("Changed B calibration or A source gate")
    data = source("confirm")
    scores = logits(data["x"])
    confirmed = summary(data, policy(data["plans"], scores, met["choice"]))
    c = confirmed["rules"]["ade-switch"]["gain"]
    b = met["design"]["rules"]["ade-switch"]["gain"]
    pass_gate = b["balanced"]["gain_m"] > 0 and c["balanced"]["ci95"][0] > 0 and c["moved"]["gain_m"] > 0
    out = ROOT / "source-paired.json"
    unchanged(out, {"status": "SOURCE_GATE_PASSED" if pass_gate else "SOURCE_GATE_STOPPED", "design": met["design"], "confirm": confirmed,
                    "choice": met["choice"], "causal_weights": digest(ROOT / "trained/weights.pt"), "freeze": digest(lock)})
    if pass_gate:
        unchanged(ROOT / "promoted.json", {"source_a_b_c": digest(out), "frozen": digest(lock)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("bind", "capture", "fit", "calibrate", "confirm"))
    parser.add_argument("--role", choices=tuple(ROLES))
    parser.add_argument("--smoke", action="store_true")
    a = parser.parse_args()
    if a.action == "capture":
        capture(a.role, a.smoke)
    elif a.action == "fit":
        fit(a.smoke)
    else:
        {"bind": bind, "calibrate": calibrate, "confirm": confirm}[a.action]()
