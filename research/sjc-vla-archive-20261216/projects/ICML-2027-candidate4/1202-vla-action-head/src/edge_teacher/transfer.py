"""Fit continuous VLA heads under label substitutions and freeze choices on design recordings."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from features import decode_action, design, encode_action, fit_basis, read_metadata, visual_features
from roster import OUT as ROSTER, TASK

ROOT = TASK / "runtime/edge-transfer"
SOURCE = TASK / "runtime/edge-teacher-source"
CONTRACT = TASK / "research/edge-teacher-transfer.md"


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, value):
    text = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if path.exists() and path.read_text() != text:
        raise ValueError(f"Incompatible existing receipt {path}")
    if not path.exists():
        pending = path.with_name(path.name + ".pending")
        pending.write_text(text)
        pending.replace(path)


def factor(x):
    gram = x.T @ x
    diag = np.arange(1, len(gram))
    gram[diag, diag] += .20 * len(x)
    return cho_factor(gram, check_finite=True)


def fit(args, path):
    sample = "smoke" if args.smoke else args.cohort
    source = SOURCE / sample
    scoring = source / ("sc-v1" if args.smoke else "native-v1")
    record = read(scoring / "complete.json")
    if (record["protocol"], record["split"], record["input_sha256"]) != ("v1", "TRAIN", sha(source / "trajectories.npz")):
        raise ValueError("The teacher/source scene scoring contract changed")
    with np.load(source / "trajectories.npz", allow_pickle=False) as z:
        tokens, poses = z["tokens"], z["poses"]
    metrics = np.load(scoring / "metrics.npy", allow_pickle=False)
    ids = np.load(scoring / "candidate_ids.npy", allow_pickle=False)
    if (not np.array_equal(tokens, np.load(scoring / "tokens.npy")) or len(tokens) != record["scenes"] or
            not np.array_equal(ids, np.tile(["demo", "drivor-v1"], (len(tokens), 1))) or
            sha(scoring / "metrics.npy") != record["files_sha256"]["metrics.npy"]):
        raise ValueError("Source rows and scored actions differ")
    native = metrics[..., record["metric_names"].index("score")]
    aux_meta = read_metadata("TRAIN", tokens, ["aux", "session"])
    aux, sessions = aux_meta["aux"], aux_meta["session"]
    visual = visual_features(args.branch, args.features, "TRAIN", tokens)
    basis = fit_basis(visual, aux)
    phi = design(visual, aux, basis)
    demo, teacher = (encode_action(poses[:, i], aux) for i in (0, 1))
    ydiff = teacher - demo
    distance = np.linalg.norm(poses[:, 1, :, :2] - poses[:, 0, :, :2], axis=-1).mean(1)
    margin = native[:, 1] - native[:, 0]
    bins = ((distance >= np.median(distance)).astype(int) + 2 * (margin >= .02).astype(int))
    shuffled = bins.copy()
    rng = np.random.default_rng(270996)
    for session in np.unique(sessions):
        rows = np.flatnonzero(sessions == session)
        shuffled[rows] = rng.permutation(bins[rows])
    system = factor(phi)
    solve = lambda target: cho_solve(system, phi.T @ target)
    original = solve(demo)
    delta = solve(ydiff)
    coefficients = {}
    group_factors = {}
    for family, assignments in (("structured", bins), ("shuffled", shuffled)):
        diff = np.stack([solve(ydiff * (assignments == k)[:, None]) for k in range(4)])
        group_factors[family] = diff
        for mask in range(16):
            selected = np.array([(mask >> k) & 1 for k in range(4)])
            coefficients[f"{family}-{mask:02}"] = original + np.einsum("g,gij->ij", selected, diff)
    for j in range(16):
        coefficients[f"global-{j:02}"] = original + (j / 15) * delta
    coefficients["source-best-action"] = original + solve(ydiff * (margin > 0)[:, None])
    coefficients["source-advantage-groups"] = coefficients["structured-12"]
    # Equal mixing lets both candidate labels participate in the learnability control.
    # Estimate imitation error across recordings including no labels from the held fold.
    sessions_sorted = sorted(np.unique(sessions), key=lambda t: hashlib.sha256(("difficulty/" + t).encode()).hexdigest())
    folds = {s: i % min(5, len(sessions_sorted)) for i, s in enumerate(sessions_sorted)}
    row_folds = np.array([folds[s] for s in sessions])
    nearer = np.zeros(len(phi), bool)
    for fold in sorted(set(row_folds)):
        test = row_folds == fold
        if test.all():
            continue
        train = ~test
        coef = cho_solve(factor(phi[train]), phi[train].T @ ((teacher[train] + demo[train]) / 2))
        pred = decode_action(phi[test] @ coef, aux[test])
        errors = np.linalg.norm(poses[test, :, :, :2] - pred[:, None, :, :2], axis=-1).mean(-1)
        nearer[test] = errors[:, 1] < errors[:, 0]
    coefficients["student-observable-proximity"] = original + solve(ydiff * nearer[:, None])
    # Grouping and target mixing change only the supervised right-hand side.
    refits = {}
    for family, assignment, mask in (("structured", bins, 6), ("shuffled", shuffled, 9)):
        replacement = (((1 << assignment) & mask) != 0)
        direct = solve(demo + ydiff * replacement[:, None])
        residual = float(np.max(np.abs(direct - coefficients[f"{family}-{mask:02}"])))
        if residual > 1e-8:
            raise ArithmeticError(f"Closed-form and independent refit diverged by {residual}")
        refits[family] = residual
    names = list(coefficients)
    np.savez(path / "head.npz", **basis, names=np.asarray(names), coefficients=np.stack(list(coefficients.values())),
             step_groups=group_factors["structured"], training_tokens=tokens)
    summary = []
    for group in range(4):
        use = bins == group
        summary.append({"group": group, "rows": int(use.sum()), "source_gain_pp": float(margin[use].mean() * 100) if use.any() else None,
                        "mean_xy_disagreement_m": float(distance[use].mean()) if use.any() else None})
    write(path / "fit.json", {"status": "TRAIN_CONTROL_HEADS_FITTED", "branch": args.branch, "cohort": sample,
          "feature_root": str(args.features) if args.features else None, "controls": names, "rows": len(tokens),
          "recordings": len(sessions_sorted), "visual_dim": visual.shape[1], "basis_dim": phi.shape[1],
          "ridge_per_observation": .20, "lambda_intercept": 0, "cells": summary,
          "source_advantage_pp": float(margin.mean() * 100), "crossfit_teacher_nearer": int(nearer.sum()),
          "threshold_distance_m": float(np.median(distance)), "refit_max_error": refits, "head_sha256": sha(path / "head.npz"),
          "source_score_sha256": sha(scoring / "complete.json"), "contract_sha256": sha(CONTRACT),
          "code": {p: sha(Path(__file__).parent / p) for p in ("features.py", "transfer.py", "roster.py")}})


def emit(args, path):
    fit_receipt = read(path / "fit.json")
    if fit_receipt["head_sha256"] != sha(path / "head.npz"):
        raise ValueError("Changed head after source fit")
    if args.stage == "confirm":
        frozen = read(path / "selected.json")
        names = list(dict.fromkeys(frozen["arms"].values()))
    else:
        names = fit_receipt["controls"]
    tokens = read(ROSTER / (args.stage + ".json"))
    if args.smoke:
        tokens = tokens[:4]
    visual = visual_features(args.branch, args.features, "TRAIN", tokens)
    aux = read_metadata("TRAIN", tokens, ["aux"])["aux"]
    with np.load(path / "head.npz", allow_pickle=False) as model:
        if set(tokens) & set(model["training_tokens"]):
            raise ValueError("Held-out evaluation overlaps the fitted teacher scenes")
        phi = design(visual, aux, model)
        offsets = {name: idx for idx, name in enumerate(model["names"].tolist())}
        coefficients = model["coefficients"][[offsets[n] for n in names]]
    poses = np.stack([decode_action(phi @ w, aux) for w in coefficients], axis=1)
    destination = path / args.stage
    destination.mkdir(exist_ok=True)
    np.savez(destination / "commands.npz", tokens=np.asarray(tokens), candidate_ids=np.tile(names, (len(tokens), 1)), poses=poses)
    write(destination / "commands.json", {"status": "PREDICTIONS_BEFORE_SIMULATION", "stage": args.stage, "rows": len(tokens),
          "models": names, "head_sha256": fit_receipt["head_sha256"], "sha256": sha(destination / "commands.npz")})


def native(path, version="v1"):
    root = path / ("native-" + version)
    receipt = read(root / "complete.json")
    commands = read(path / "commands.json")
    if (receipt["input_sha256"] != commands["sha256"] or receipt["split"] != "TRAIN" or receipt["scenes"] != commands["rows"]
            or sha(root / "metrics.npy") != receipt["files_sha256"]["metrics.npy"]):
        raise ValueError("Student scoring does not match its frozen predictions")
    ids = np.load(root / "candidate_ids.npy", allow_pickle=False)
    if not np.array_equal(ids, np.tile(commands["models"], (commands["rows"], 1))):
        raise ValueError("Per-scene action labels changed")
    col = receipt["metric_names"].index("score" if version == "v1" else "score_no_ec")
    values = np.load(root / "metrics.npy")[..., col] * 100
    return np.load(root / "tokens.npy").astype(str), {name: values[:, i] for i, name in enumerate(commands["models"])}


def select(args, path):
    tokens, columns = native(path / "design")
    means = {k: float(v.mean()) for k, v in columns.items()}
    def choose(family, scores):
        def tie(name):
            mask = int(name.rsplit("-", 1)[1])
            return (round(float(scores[name]), 10), -(mask.bit_count() if family != "global" else mask), -mask)
        return max((n for n in scores if n.startswith(family + "-")), key=tie)
    with np.load(path / "design/commands.npz") as z:
        if not np.array_equal(z["tokens"], tokens):
            raise ValueError("Design tokens were reordered")
        gt = read_metadata("TRAIN", tokens, ["gt"])["gt"]
        error = np.linalg.norm(z["poses"][..., :2] - gt[:, None, :, :2], axis=-1).mean((0, 2))
        imitation = {n: -float(v) for n, v in zip(z["candidate_ids"][0], error, strict=True)}
    source = read(path / "fit.json")["cells"]
    greedy = sum((1 << r["group"]) for r in source if r["source_gain_pp"] is not None and r["source_gain_pp"] > 0)
    arms = {n: choose(n, means) for n in ("structured", "global", "shuffled")}
    arms.update({"design-imitation": choose("structured", imitation), "highest-source-return": f"structured-{greedy:02}",
                 "fixed-80-percent": "global-12", "all-demo": "global-00", "all-teacher": "global-15",
                 "source-oracle": "source-best-action", "student-fit": "student-observable-proximity"})
    write(path / "selected.json", {"status": "CHOSEN_ON_DESIGN_BEFORE_CONFIRM", "arms": arms, "design_means_pp": means,
          "design_ade_m": {n: -s for n, s in imitation.items()}, "head_sha256": sha(path / "head.npz"),
          "score_sha256": sha(path / "design/native-v1/complete.json"), "groups_on_local_gains": greedy})


def summarize(args, path):
    from scipy.stats import rankdata
    tokens, columns = native(path / "confirm")
    arms = read(path / "selected.json")["arms"]
    sessions = read_metadata("TRAIN", tokens, ["session"])["session"]
    records, ix, n = np.unique(sessions, return_inverse=True, return_counts=True)
    rng = np.random.default_rng(270997)
    resamples = rng.integers(0, len(n), size=(10000, len(n)))
    table = {}
    for label, name in arms.items():
        diff = columns[arms["structured"]] - columns[name]
        sums = np.bincount(ix, weights=diff, minlength=len(n))
        ci = np.quantile(sums[resamples].sum(1) / n[resamples].sum(1), [.025, .975])
        table[label] = {"name": name, "score_pp": float(columns[name].mean()), "structured_minus_pp": float(diff.mean()),
                        "paired_recording_ci95": ci.tolist()}
    design_arms = read(path / "selected.json")["design_means_pp"]
    local = np.array([r["source_gain_pp"] or 0 for r in read(path / "fit.json")["cells"]])
    source_count = np.array([r["rows"] for r in read(path / "fit.json")["cells"]])
    mean_effects = []
    for k in range(4):
        deltas = [design_arms[f"structured-{m | (1 << k):02}"] - design_arms[f"structured-{m:02}"]
                  for m in range(16) if not (m & (1 << k))]
        mean_effects.append(deltas)
    corr = np.corrcoef(rankdata(local * source_count), rankdata(np.mean(mean_effects, axis=1)))[0, 1]
    passed = table["global"]["structured_minus_pp"] >= .30 and table["global"]["paired_recording_ci95"][0] > 0 and table["shuffled"]["structured_minus_pp"] >= 0
    write(path / "confirm/summary.json", {"status": "CONFIRMED_INDEPENDENT_RECORDINGS", "branch": args.branch,
          "native": "single-action NAVSIM v1 PDMS", "rows": len(tokens), "recordings": len(records), "comparisons": table,
          "gate": bool(passed), "design_group_effect_pp_across_other_masks": mean_effects,
          "descriptive_group_rank_correlation": float(corr) if np.isfinite(corr) else None,
          "selection_sha256": sha(path / "selected.json"), "score_sha256": sha(path / "confirm/native-v1/complete.json")})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["fit", "emit", "select", "summarize"])
    p.add_argument("--branch", choices=["recog", "release", "sft-g2"], required=True)
    p.add_argument("--features", type=Path)
    p.add_argument("--cohort", choices=["fit", "full-fit"], default="fit")
    p.add_argument("--stage", choices=["design", "confirm"], default="design")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.branch != "recog" and not args.features:
        p.error("Edge heads require an explicit feature root")
    if args.features:
        args.features = args.features.resolve()
    path = ROOT / f"{args.branch}-{args.cohort}{'-smoke' if args.smoke else ''}"
    path.mkdir(parents=True, exist_ok=True)
    {"fit": fit, "emit": emit, "select": select, "summarize": summarize}[args.action](args, path)


if __name__ == "__main__":
    main()
