"""Evaluate the same local readout with the frozen scores of other G2 generators."""

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from local_controls import NOMINEE, commands, differences
from transfer_local import SOURCE, TASK
from transfer_new import digest, read, unchanged


ROOT = SOURCE / "seed-robustness"
LOCK = ROOT / "frozen-policy.json"
REGISTER = TASK / "research/edge-local-seed-robustness.md"
COHORTS = {"confirm": (6895, 23), "TEST": (12146, 44)}
SEEDS = (271012, 271071, 271072, 271073, 271074)
ANCHOR_SEEDS = (270991, 270992, 270993)
READOUTS = {"hard": "same-epsilon-hard", "gated": NOMINEE, "ungated": "same-epsilon-ungated"}
PARAMETERS = {"epsilon": 0.008, "fraction": 1 / 3, "xy_m": 4, "yaw_rad": 0.35}
INTERVALS = (("gated", "hard"), ("ungated", "hard"), ("ungated", "gated"))


def frozen(path, status, fields):
    proof = path.with_name("complete.json")
    receipt = read(proof)
    if (receipt["status"] != status or receipt["weights_sha256"] != digest(path)
            or any(receipt["identity"].get(k) != v for k, v in fields.items())):
        raise ValueError(f"Frozen generator, scorer, or anchor is unresolved at {path}")
    return {"path": str(path.relative_to(TASK)), "weights": receipt["weights_sha256"], "receipt": digest(proof)}


def assets():
    generators, anchors = {}, {}
    for seed in SEEDS:
        p = TASK / f"runtime/edge-proposal-transfer/full/trained/sft-g2/winner-{seed}/weights.pt"
        g = frozen(p, "FULL_A_WORLD_STUDENT_FROZEN", {"seed": seed, "rows": 72075, "backbone": "sft-g2", "method": "winner"})
        scorer = g
        if seed == 271012:
            p = TASK / f"runtime/edge-full-support/trained/native-soft-mix-{seed}/weights.pt"
            scorer = frozen(p, "FROZEN_FULL_GENERATOR_VALUE_CALIBRATION", {"seed": seed, "base_sha256": g["weights"],
                            "rows": 5120, "method": "native-soft-mix", "smoke": False})
        generators[str(seed)] = {"generator": g, "scorer": scorer, "score_source": "own native/soft mix" if seed == 271012 else "own soft distillation"}
    for seed in ANCHOR_SEEDS:
        p = TASK / f"runtime/edge-full-controls/trained-v1/sft-g2/drivor-v1-{seed}/weights.pt"
        anchors[str(seed)] = frozen(p, "FULL_A_WEIGHTS_FROZEN", {"seed": seed, "bone": "sft-g2", "method": "drivor-v1", "rows": 72075})
    return generators, anchors


def bind():
    generators, anchors = assets()
    if LOCK.is_file():
        verify_lock()
        return
    unchanged(LOCK, {"status": "FIXED_READOUTS_FROZEN_BEFORE_ALTERNATE_SEED_PREDICTIONS",
                      "registration_utc": datetime.now(timezone.utc).isoformat(), "registration": digest(REGISTER),
                      "source_nomination": digest(SOURCE / "frozen-policy.json"), "controls": digest(Path(commands.__code__.co_filename)),
                      "parameters": PARAMETERS, "readouts": READOUTS, "generators": generators, "anchors": anchors,
                      "cohorts": {k: list(v) for k, v in COHORTS.items()}})


def verify_lock():
    lock = read(LOCK)
    if (lock["registration"] != digest(REGISTER) or lock["source_nomination"] != digest(SOURCE / "frozen-policy.json")
            or lock["controls"] != digest(Path(commands.__code__.co_filename)) or lock["parameters"] != PARAMETERS
            or lock["readouts"] != READOUTS or (lock["generators"], lock["anchors"]) != assets()):
        raise ValueError("The alternate-seed readout contract or weights changed")
    return lock


def input_cohort(split):
    from capture import external_observation, bound_train, past_state, TRAIN

    if split == "TEST":
        mapped, aux, proof = external_observation("sft-g2", split)
        blocks = np.load(TASK / "runtime/corpus-raw/TEST/session.npy", allow_pickle=False).astype(str)
    else:
        mapped, index, _, proof = bound_train("sft-g2", split, SOURCE / "frozen-policy.json")
        aux = past_state(index)
        blocks = np.load(TRAIN / "session.npy", mmap_mode="r", allow_pickle=False)[index].astype(str)
    n, recordings = COHORTS[split]
    tokens = mapped.tokens.astype(str)
    if len(set(tokens)) != n or len(set(blocks)) != recordings or aux.shape != (n, 24):
        raise ValueError("An alternate generator did not receive the complete common input cohort")
    reference = SOURCE / ("evaluations" if split == "confirm" else "official") / split
    signature = read(reference / "exports.json")
    if split == "confirm":
        p = reference / "tokens.npz"
        with np.load(p, allow_pickle=False) as data:
            same = set(data["tokens"].astype(str)) == set(tokens)
        if signature["panel"] != digest(p) or not same or signature["source_binding"] != proof:
            raise ValueError("Source C does not match the original local readout")
    else:
        name = signature["aliases"][NOMINEE]
        p = reference / (name + ".json")
        if signature["files"][name] != digest(p) or set(read(p)) != set(tokens):
            raise ValueError("NAVTEST does not match the official local readout roster")
    return mapped, aux, proof, tokens, blocks


def loaded_heads(lock):
    import torch
    from menu import ProposalHead, TrajectoryHead

    def state(record):
        return torch.load(TASK / record["path"], map_location="cpu", weights_only=True)

    models, anchors = {}, []
    for seed in SEEDS:
        pair = lock["generators"][str(seed)]
        g = state(pair["generator"])
        s = g if pair["scorer"] == pair["generator"] else state(pair["scorer"])
        if set(g) != set(s) or any(not torch.equal(v, s[k]) for k, v in g.items() if not k.startswith("value.")):
            raise ValueError(f"Scorer for {seed} does not belong to that immutable generator")
        model = ProposalHead(s["motion_templates"])
        model.load_state_dict(s, strict=True)
        models[seed] = model.eval().requires_grad_(False)
    for seed in ANCHOR_SEEDS:
        model = TrajectoryHead(192)
        model.load_state_dict(state(lock["anchors"][str(seed)]), strict=True)
        anchors.append(model.eval().requires_grad_(False))
    return models, anchors


def name(seed, rule):
    return f"s{seed}-{rule}"


def home(split):
    return ROOT / split


def export(split, engineering):
    import torch
    from capture import arrays
    from menu import mean_pose

    lock = verify_lock()
    torch.set_num_threads(6)
    mapped, state, binding, tokens, blocks = input_cohort(split)
    if engineering:
        tokens, blocks = tokens[:4], blocks[:4]
    models, anchors = loaded_heads(lock)
    values = {seed: {rule: [] for rule in READOUTS} for seed in SEEDS}
    gating = {seed: [] for seed in SEEDS}
    changes = dict.fromkeys(SEEDS, 0)
    with torch.inference_mode():
        for offset in range(0, len(tokens), 48):
            take = np.arange(offset, min(offset + 48, len(tokens)))
            obs = mapped.gather(take)
            args = (obs["z"], obs["query"], torch.from_numpy(state[take]))
            direct = mean_pose(torch.stack([h(*args) for h in anchors], 1), 1)
            for seed, model in models.items():
                poses, score = model(*args)
                paths, gate, _, near, winner = commands(torch.cat((poses, direct[:, None]), 1).numpy(), score.sigmoid().numpy())
                if any(v.shape != (len(take), 8, 3) or not np.isfinite(v).all() for v in paths.values()):
                    raise ValueError(f"An invalid actual forecast was emitted by {seed}")
                for rule, arm in READOUTS.items():
                    values[seed][rule].append(paths[arm])
                gating[seed].append(gate)
                changes[seed] += int((near != winner).sum())
    folder = ROOT / "engineering" / split if engineering else home(split)
    files, geometry = {}, {}
    for seed in SEEDS:
        tracks = {rule: np.concatenate(v) for rule, v in values[seed].items()}
        for rule, track in tracks.items():
            arm = name(seed, rule)
            p = folder / (arm + ".json")
            unchanged(p, dict(zip(tokens.tolist(), track.tolist(), strict=True)))
            files[arm] = digest(p)
        geometry[str(seed)] = {"gate_active": int(np.concatenate(gating[seed]).sum()), "near_differs_from_winner": changes[seed],
                               "changes": {a + " minus " + b: differences(tracks[a], tracks[b]) for a, b in INTERVALS}}
    panel = folder / "tokens.npz"
    if not panel.is_file():
        arrays(panel, tokens=tokens, recordings=blocks)
    with np.load(panel, allow_pickle=False) as ids:
        if not np.array_equal(ids["tokens"], tokens) or not np.array_equal(ids["recordings"], blocks):
            raise ValueError("Output roster changed during retry")
    unchanged(folder / "exports.json", {"files": files, "rows": len(tokens), "recordings": len(set(blocks)), "geometry": geometry,
                                        "panel": digest(panel), "features": binding, "bound": digest(LOCK)})
    print(split, len(tokens), "verified forecasts from all", len(models), "frozen generators", flush=True)


def score(split, protocol):
    base = home(split)
    ex = read(base / "exports.json")
    panel = base / "tokens.npz"
    if (ex["bound"] != digest(LOCK) or digest(panel) != ex["panel"]
            or any(digest(base / (k + ".json")) != v for k, v in ex["files"].items())):
        raise ValueError("Changed native inputs or alternate generator registration")
    n, recordings = COHORTS[split]
    with np.load(panel, allow_pickle=False) as ids:
        tokens, blocks = ids["tokens"], ids["recordings"]
    raw = TASK / "runtime/corpus-raw"
    if split == "confirm":
        fixed = TASK / "runtime/edge-full-controls/source-v1"
        expected = np.load(fixed / "token.npy", allow_pickle=False)[np.load(fixed / "confirm-rows.npy", allow_pickle=False)]
    else:
        expected = np.load(raw / "TEST/token.npy", allow_pickle=False)
    if len(set(tokens)) != n or len(set(blocks)) != recordings or set(tokens) != set(expected.astype(str)):
        raise ValueError("The alternate generator states are not the official source C or NAVTEST cohort")
    native = base / f"native-{protocol}"
    if not (native / "complete.json").is_file():
        with TemporaryDirectory(dir=base) as temp:
            stage = Path(temp) / "native"
            argv = [sys.executable, "-Bu", str(TASK / "src/score_policies.py"), "--split", "TRAIN" if split == "confirm" else split,
                    "--protocol", protocol, "--workers", "24", "--verify-scenes", "16", "--output", str(stage)]
            if split == "confirm":
                argv += ["--panel", str(panel)]
            for arm in ex["files"]:
                argv += ["--predictions", arm + "=" + str(base / (arm + ".json"))]
            subprocess.run(argv, cwd=TASK, env=dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"), check=True)
            stage.rename(native)
    proof = read(native / "complete.json")
    if (proof["scenes"] != n or proof["protocol"] != protocol or proof["status"] != ("complete" if split == "TEST" else "panel")
            or {k: v["sha256"] for k, v in proof["predictions"].items()} != ex["files"]):
        raise ValueError("Unaccepted native replay for the alternate generators")
    unchanged(base / f"{protocol}-verified.json", {"rows": n, "forecasts": digest(base / "exports.json"),
                                                  "native": digest(native / "complete.json")})


def pair(split):
    import pandas as pd

    base = home(split)
    ex = read(base / "exports.json")
    with np.load(base / "tokens.npz", allow_pickle=False) as f:
        order = np.argsort(f["tokens"])
        tokens = f["tokens"][order]
        groups, index, count = np.unique(f["recordings"][order], return_inverse=True, return_counts=True)
    if (len(tokens), len(groups)) != COHORTS[split] or ex["panel"] != digest(base / "tokens.npz") or ex["bound"] != digest(LOCK):
        raise ValueError("Changed common recording identity")
    drawn = np.random.default_rng(271106).multinomial(len(groups), np.full(len(groups), 1 / len(groups)), size=10000)
    denom = drawn @ count
    results = {}
    for protocol in ("v1", "v2"):
        native = base / f"native-{protocol}"
        verified, proof = read(base / f"{protocol}-verified.json"), read(native / "complete.json")
        if (verified["forecasts"] != digest(base / "exports.json") or verified["native"] != digest(native / "complete.json")
                or set(proof["models"]) != set(ex["files"])):
            raise ValueError("Replay receipt does not bind the common predictions")
        values, comfort, paired = {}, {}, {}
        for arm, receipt in proof["models"].items():
            p = native / arm / "per-scene.csv.gz"
            if digest(p) != receipt["files_sha256"][p.name]:
                raise ValueError(f"Changed native rows for {arm}")
            rows = pd.read_csv(p, dtype={"token": str}).sort_values("token")
            score = rows["score"].to_numpy() * 100
            if not np.array_equal(rows["token"], tokens) or not np.isclose(score.mean(), receipt["value"], atol=1e-8, rtol=0):
                raise ValueError(f"Changed full native cohort or native score for {arm}")
            values[arm] = score
            if protocol == "v2":
                comfort[arm] = int(rows["two_frame_extended_comfort"].notna().sum())
                if comfort[arm] != receipt["metric_counts"]["two_frame_extended_comfort"]:
                    raise ValueError(f"Changed native comfort population for {arm}")
        for seed in SEEDS:
            paired[str(seed)] = {}
            for a, b in INTERVALS:
                delta = values[name(seed, a)] - values[name(seed, b)]
                draws = drawn @ np.bincount(index, weights=delta) / denom
                paired[str(seed)][a + " minus " + b] = {"difference": float(delta.mean()), "ci95": np.quantile(draws, [0.025, 0.975]).tolist()}
        results[protocol] = {"scores": {k: float(v.mean()) for k, v in values.items()}, "ec_valid": comfort,
                             "paired": paired, "native": verified["native"]}
    unchanged(base / "paired.json", {"status": "ALTERNATE_GENERATOR_READOUTS_ACCEPTED", "split": split, "rows": len(tokens),
                                      "recordings": len(groups), "freeze": digest(LOCK), "forecasts": digest(base / "exports.json"),
                                      "results": results})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("bind", "export", "score", "pair"))
    parser.add_argument("--split", choices=tuple(COHORTS))
    parser.add_argument("--protocol", choices=("v1", "v2"))
    parser.add_argument("--engineering", action="store_true")
    a = parser.parse_args()
    if a.action == "bind":
        bind()
    elif a.action == "export":
        export(a.split, a.engineering)
    elif a.action == "score":
        score(a.split, a.protocol)
    else:
        pair(a.split)


if __name__ == "__main__":
    main()
