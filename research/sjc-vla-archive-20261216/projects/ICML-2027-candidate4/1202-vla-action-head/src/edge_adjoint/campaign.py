"""Learn one portable teacher allocation from paired native finite-policy returns."""
import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys
from uuid import uuid4

import numpy as np
from scipy.stats import spearmanr
import torch

from study import (CONTRACT, ROOT, ROSTER, SOURCE, SOURCE_STUDENT, SRC, TARGETS, TASK, activation, balanced,
                   basis, candidate_sets, design, embed, emit, jacobian, matrices, next_cma, ordered_tokens, read,
                   read_metadata, roll, settings, sha, subset, two_sided, write)
from transfer import native


def score(folder, workers):
    destination = folder / "native-v1"
    if not (destination / "complete.json").is_file():
        staging = folder / ("staging-" + uuid4().hex)
        env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        subprocess.run([sys.executable, "-B", str(SRC / "score_candidates.py"), "--protocol", "v1", "--split", "TRAIN",
                        "--input", str(folder / "commands.npz"), "--output", str(staging), "--workers", str(workers),
                        "--batch-size", "64", "--verify-per-scene", "1"], env=env, check=True)
        staging.rename(destination)
    return native(folder)


def performance_ps(folder):
    tokens, vals = native(folder)
    with np.load(folder / "commands.npz") as z:
        if not np.array_equal(z["tokens"], tokens):
            raise ValueError("Calibration policy/action mismatch")
        gt = read_metadata("TRAIN", tokens, ["gt"])["gt"]
        ade = -np.linalg.norm(z["poses"][..., :2] - gt[:, None, :, :2], axis=-1).mean((0, 2))
        sup = dict(zip(z["candidate_ids"][0], ade, strict=True))
    return {k: float(x.mean()) for k, x in vals.items()}, sup


def imitation_grads(x, system, demo):
    p = basis(x["hidden"], system)
    raw = p @ system["middle"].reshape(p.shape[-1], 2)
    cmd, applied = roll(x["controls"], x["aux"], p, system["middle"])
    derivative = jacobian(x["controls"] + applied, x["aux"]) * (1 - np.tanh(raw / .35)**2)[:, None]
    M = design(derivative, p)
    error = embed(torch.tensor(cmd, dtype=torch.float64)).numpy() - embed(torch.tensor(demo, dtype=torch.float64)).numpy()
    return np.einsum("nkp,nk->np", M, error, optimize=True)


def gradient_feedback(rows, active, comparison):
    val = np.array([(comparison[f"principal-{k}-plus"] - comparison[f"principal-{k}-minus"]) / 2 for k in range(8)])
    gram = rows @ rows.T
    strength = .02 * np.trace(gram) / len(gram)
    grad = rows.T @ np.linalg.solve(gram + strength * np.eye(len(gram)), val)
    return grad, val


def source_phase(workers):
    ROOT.mkdir(exist_ok=True, parents=True)
    system, sessions, h, pca_scores, rotations, eigs = settings()
    variants, cma1 = candidate_sets(system, sessions, pca_scores, rotations)
    design_obs = activation(*SOURCE_STUDENT, "design")
    first = subset(design_obs, slice(0, 384))
    probe = ROOT / "source-probes"
    if not (probe / "commands.json").is_file():
        emit(probe, first, system, variants)
    _, native_points = score(probe, workers)
    means, imit = performance_ps(probe)
    more = next_cma(cma1, [means[f"cma-one-{k}"] for k in range(8)])
    cma2 = {f"cma-two-{k}": .5 + balanced(pca_scores @ v, sessions, system["tokens"]) for k, v in enumerate(more)}
    probe2 = ROOT / "cma-final-generation"
    if not (probe2 / "commands.json").is_file():
        emit(probe2, first, system, cma2)
    _, cma_return = score(probe2, workers)
    means.update({k: float(v.mean()) for k, v in cma_return.items()})
    variants.update(cma2)
    # The bounded per-recording allocation can rotate nominal principal axes.
    actual_dir = np.stack([(variants[f"principal-{k}-plus"] - .5) @ h for k in range(8)])
    g, b = gradient_feedback(actual_dir, h, means)
    g_ade, _ = gradient_feedback(actual_dir, h, imit)
    new = .5 + balanced(h @ g, sessions, system["tokens"])
    rotate = np.random.default_rng(271107)
    permuted = new.copy()
    for record in np.unique(sessions):
        indices = np.flatnonzero(sessions == record)
        permuted[indices] = rotate.permutation(new[indices])
    svals = np.linalg.svd(actual_dir, compute_uv=False)
    rho = np.linalg.norm((new - .5) @ h)
    whitened_step = rho * g / max(np.linalg.norm(g), 1e-12)
    delta = np.linalg.solve(system["chol"].T, whitened_step)
    best = lambda label: max((k for k in variants if k.startswith(label)), key=lambda k: (means[k], k))
    original_metric = read(SOURCE / "native-v1/complete.json")
    native_source = np.load(SOURCE / "native-v1/metrics.npy")[..., original_metric["metric_names"].index("score")]
    native_margin = native_source[:,1] - native_source[:,0]
    gt, fit_gt = (read_metadata("TRAIN", tt, ["gt"])["gt"] for tt in (first["tokens"], system["tokens"]))
    grad_cal = imitation_grads(first, system, gt)
    q = native_points["center"]
    calibration = np.mean(grad_cal * ((q - q.mean()) / max(q.std(), 1e-8))[:,None], axis=0)
    fit_grad = imitation_grads(activation(*SOURCE_STUDENT, "fit"), system, fit_gt)
    second = fit_grad.T @ fit_grad / len(fit_grad)
    second += np.eye(second.shape[0]) * max(.20 * np.trace(second) / len(second), 1e-8)
    gram = system["chol"] @ system["chol"].T
    pad_exact = -(system["D"] @ calibration)
    pad_projected = -(system["D"] @ gram) @ np.linalg.solve(second, calibration)
    names = {"native-reweighted": new, "permuted": permuted, "ade-reweighted": .5 + balanced(h @ g_ade, sessions, system["tokens"]),
             "best-principal": variants[best("principal")], "best-rotated": variants[best("random")],
             "best-cma": variants[best("cma-")], "best-global": variants[best("global")],
             "center": variants["center"], "source-native": .5 + balanced(native_margin, sessions, system["tokens"]),
             "pad-exact": .5 + balanced(pad_exact, sessions, system["tokens"]),
             "pad-empirical": .5 + balanced(pad_projected, sessions, system["tokens"])}
    for key, weights in names.items():
        if weights.min() < 0 or weights.max() > 1:
            raise ArithmeticError("Infeasible supervision weights")
        if key != "best-global" and max(abs(weights[sessions == s].mean() - .5) for s in np.unique(sessions)) > 1e-9:
            raise ArithmeticError("Recording-specific teacher budgets differ")
    path = ROOT / "portable-weights.npz"
    np.savez(path, allocation_names=np.asarray(list(names)), allocations=np.stack(list(names.values())), tokens=system["tokens"],
             gradient=g, direct_step=delta, realized_rows=actual_dir, observed_half_differences=b)
    write(ROOT / "frozen.json", {"status": "PORTABLE_WEIGHTS_FROZEN_WITHOUT_TARGET_FEEDBACK", "source": list(SOURCE_STUDENT),
          "fit_scenes": len(sessions), "calibration_scenes": len(first["tokens"]), "allocations_sha256": sha(path),
          "contract_sha256": sha(CONTRACT), "source_checkpoint": str(system["checkpoint"]),
          "rank": int(np.linalg.matrix_rank(actual_dir)), "singular_values": svals.tolist(),
          "condition": float(svals[0] / svals[-1]), "top8_centered_effect_variance_fraction": float(eigs[:8].sum()/eigs.sum()),
          "fitted_half_differences": (actual_dir @ g).tolist(), "observed_half_differences": b.tolist(),
          "best_probed": {k: best(k) for k in ("principal", "random", "cma-", "global")}, "direct_whitened_radius": float(rho),
          "source_center_error": float(system["center_refit_error"]), "source_replay": sha(probe / "native-v1/complete.json"),
          "second_generation": sha(probe2 / "native-v1/complete.json"), "new_confirm": sha(ROOT / "extra-confirm.json")})


def frozen():
    r = read(ROOT / "frozen.json")
    p = ROOT / "portable-weights.npz"
    if sha(p) != r["allocations_sha256"]:
        raise ValueError("Transfer weights were not frozen")
    with np.load(p) as z:
        return {k: z[k] for k in z.files}


def fidelity(workers):
    result = frozen()
    s, recordings, h, axes, modes, _ = settings()
    trials = two_sided("held", modes[1], axes, recordings, s["tokens"])
    folder = ROOT / "unseen-secants"
    if not (folder / "commands.json").is_file():
        emit(folder, subset(activation(*SOURCE_STUDENT, "design"), slice(384, None)), s, trials)
    _, y = score(folder, workers)
    observed = np.array([(y[f"held-{k}-plus"] - y[f"held-{k}-minus"]).mean()/2 for k in range(8)])
    predicted = np.array([((trials[f"held-{k}-plus"] - .5) @ h) @ result["gradient"] for k in range(8)])
    corr = spearmanr(predicted, observed).statistic
    write(folder / "fidelity.json", {"rows": len(next(iter(y.values()))), "predicted_pp": predicted.tolist(),
          "observed_pp": observed.tolist(), "correct_sign": int(np.sum(np.sign(predicted) == np.sign(observed))),
          "rank_correlation": float(corr) if np.isfinite(corr) else None, "selection": sha(ROOT / "frozen.json")})


def evaluate(role, workers):
    weights = frozen()
    source = matrices(*SOURCE_STUDENT)
    train_source = activation(*SOURCE_STUDENT, "fit")
    src_x = basis(train_source["hidden"], source)
    src_field = src_x @ weights["direct_step"].reshape(src_x.shape[-1], 2)
    allocations = dict(zip(weights["allocation_names"].tolist(), weights["allocations"], strict=True))
    folder = ROOT / ("eval-" + role)
    folder.mkdir(parents=True, exist_ok=True)
    if not (folder / "commands.json").is_file():
        combined, labels = [], []
        for bone, seed in [SOURCE_STUDENT, *TARGETS]:
            system = matrices(bone, seed)
            if not np.array_equal(system["tokens"], weights["tokens"]):
                raise ValueError("Zero-search transfer requires identical labelled FIT records")
            x = activation(bone, seed, role)
            dx = basis(x["hidden"], system)
            params = {k: system["base_params"] + v @ system["D"] for k, v in allocations.items()}
            if (bone, seed) == SOURCE_STUDENT:
                direct = weights["direct_step"]
            else:
                source2 = activation(bone, seed, "fit")
                hx = basis(source2["hidden"], system).reshape(-1, dx.shape[-1])
                gr = hx.T @ hx
                gr += np.diag(.2 * np.maximum(np.diag(gr), 1e-6))
                direct = np.linalg.solve(gr, hx.T @ src_field.reshape(-1, 2)).reshape(-1)
            params["aligned-parameter"] = system["middle"] + direct
            params["original"] = np.zeros_like(system["middle"])
            for key, vector in params.items():
                combined.append(roll(x["controls"], x["aux"], dx, vector)[0])
                labels.append(f"{bone}/{seed}/{key}")
        tokens = np.asarray(ordered_tokens(role))
        output = folder / "commands.npz"
        np.savez(output, tokens=tokens, poses=np.stack(combined, 1), candidate_ids=np.tile(labels, (len(tokens), 1)))
        write(folder / "commands.json", {"models": labels, "rows": len(tokens), "sha256": sha(output), "weights": sha(ROOT / "frozen.json")})
    tokens, y = score(folder, workers)
    groups, ix, counts = np.unique(read_metadata("TRAIN", tokens, ["session"])["session"], return_inverse=True, return_counts=True)
    draws = np.random.default_rng(271108).integers(0, len(groups), (10000, len(groups)))
    tables = {}
    for label, students in (("source", [SOURCE_STUDENT]), ("zero-search-same-backbone", TARGETS[:2]), ("zero-search-cross-backbone", TARGETS[2:])):
        def avg(method):
            return np.mean([y[f"{bone}/{seed}/{method}"] for bone, seed in students], axis=0)
        selected = avg("native-reweighted")
        tbl = {}
        for m in [*allocations, "aligned-parameter", "original"]:
            a = avg(m)
            diff = selected - a
            sums = np.bincount(ix, weights=diff, minlength=len(counts))
            ci = np.quantile(sums[draws].sum(1) / counts[draws].sum(1), [.025, .975])
            tbl[m] = {"mean_pdms": float(a.mean()), "proposed_minus_pp": float(diff.mean()), "recording_ci95": ci.tolist(),
                      "fixed_seed_pdms": [float(y[f"{b}/{s}/{m}"].mean()) for b,s in students]}
        tables[label] = tbl
    main = tables["zero-search-same-backbone"]
    go = (main["best-principal"]["proposed_minus_pp"] >= .30 and main["best-principal"]["recording_ci95"][0] > 0
          and all(main[k]["proposed_minus_pp"] >= 0 for k in ["best-global", "best-rotated", "best-cma", "aligned-parameter", "pad-exact"]))
    write(folder / "summary.json", {"status": "COMPLETE_NATIVE_PORTABILITY", "cohort": role, "rows": len(tokens),
          "recordings": len(groups), "gate": bool(go), "policies": len(y), "tables": tables,
          "source_allocation_sha": sha(ROOT / "portable-weights.npz"), "native_sha": sha(folder / "native-v1/complete.json")})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["source", "fidelity", "confirm", "fresh"])
    p.add_argument("--workers", type=int, default=38)
    a = p.parse_args()
    torch.set_num_threads(min(8, len(os.sched_getaffinity(0))))
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / ("." + a.stage + ".lock")).open("a") as fd:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if a.stage == "source":
            source_phase(a.workers)
        elif a.stage == "fidelity":
            fidelity(a.workers)
        else:
            evaluate(a.stage, a.workers)


if __name__ == "__main__":
    main()
