"""Registered strong-head teacher interventions and independent native evaluation."""
import argparse
import fcntl
import hashlib
import os
from pathlib import Path
import subprocess
import sys
from uuid import uuid4

import numpy as np
from scipy.linalg import cho_solve
import torch

from head import SRC, basis, design, embed, jacobian, latent_states, pca, roll, systems

sys.path.insert(0, str(SRC / "edge_teacher"))
import features as cold
from roster import OUT as ROSTER, TASK
from transfer import factor, native, read, sha, write

STUDENT = TASK / "runtime/edge_student"
STUDY = TASK / "runtime/edge-tangent"
PROTOCOL = TASK / "research/edge-tangent-transfer.md"


def load_latents(bone, method, role, root):
    checkpoint = STUDENT / "grid-v1" / bone / (method + "-270991")
    package = STUDENT / ("confirm-v1" if role == "confirm" else "priority-pack-v1") / bone / role
    weight, proof = checkpoint / "weights.pt", read(checkpoint / "complete.json")
    if (proof["weights_sha256"] != sha(weight) or proof["identity"]["method"] != method
            or proof["identity"]["seed"] != 270991 or proof["identity"]["width"] != 192):
        raise ValueError("The source-trained neural head does not match its identity")
    if role == "confirm":
        lock = read(root / "selected.json")
        if lock["head_weights_sha256"] != sha(weight):
            raise ValueError("Confirmation started with a different source head")
    receipt = read(package / "complete.json")
    tokens = np.load(package / "token.npy", allow_pickle=False).astype(str)
    if not np.array_equal(tokens, read(ROSTER / f"{role}.json")) or receipt["role"] != role:
        raise ValueError("Packed strong-head observation identities differ from registration")
    if role == "fit" and proof["identity"]["fit_sha256"] != sha(package / "complete.json"):
        raise ValueError("The backbone readout was fitted on a different bundle")
    states, controls, anchor = latent_states(package, weight, method)
    aux = np.load(package / "aux.npy", allow_pickle=False)
    return tokens, aux, states, controls, anchor, sha(weight), receipt


def learnable_mask(bone, tokens, demo, teacher, aux, sessions):
    # The selection control uses a frozen VLM and genuinely out-of-recording-group
    # action-label fits. No neural representation trained on the held fold is used.
    path = STUDY / ("learnability-" + bone + ".npz")
    if path.exists():
        with np.load(path) as z:
            if not np.array_equal(z["tokens"], tokens):
                raise ValueError("Existing learnability mask has different identities")
            return z["mask"]
    inputs = cold.visual_features(bone, TASK / f"runtime/edge_backbone/{bone}-formal", "TRAIN", tokens)
    y = (cold.encode_action(demo, aux) + cold.encode_action(teacher, aux)) / 2
    ordered = sorted(np.unique(sessions), key=lambda s: hashlib.sha256(("tangent-difficulty/" + s).encode()).digest())
    ids = {s: i % 5 for i, s in enumerate(ordered)}
    folds = np.array([ids[x] for x in sessions])
    near = np.zeros(len(tokens), bool)
    for k in range(5):
        test = folds == k
        train = ~test
        transform = cold.fit_basis(inputs[train], aux[train])
        phi = cold.design(inputs[train], aux[train], transform)
        coef = cho_solve(factor(phi), phi.T @ y[train])
        predicted = cold.decode_action(cold.design(inputs[test], aux[test], transform) @ coef, aux[test])
        distances = [np.linalg.norm(p[..., :2] - predicted[..., :2], axis=-1).mean(1) for p in (demo[test], teacher[test])]
        near[test] = distances[1] < distances[0]
    temporary = path.with_name(path.stem + "-" + uuid4().hex + ".npz")
    np.savez(temporary, tokens=tokens, mask=near)
    temporary.replace(path)
    return near


def fit(bone, method, root):
    tokens, aux, hidden, controls, base, weight, _ = load_latents(bone, method, "fit", root)
    sr = TASK / "runtime/edge-teacher-source/fit"
    official = read(sr / "native-v1/complete.json")
    if sha(sr / "native-v1/metrics.npy") != official["files_sha256"]["metrics.npy"]:
        raise ValueError("Source native scoring changed")
    with np.load(sr / "trajectories.npz") as z:
        if not np.array_equal(z["tokens"], tokens) or not np.array_equal(np.load(sr / "native-v1/tokens.npy"), tokens):
            raise ValueError("Native source and student observations differ")
        demo, teacher = z["poses"].transpose(1, 0, 2, 3)
    scores = np.load(sr / "native-v1/metrics.npy")[..., official["metric_names"].index("score")]
    margin = scores[:, 1] - scores[:, 0]
    distance = np.linalg.norm(teacher[..., :2] - demo[..., :2], axis=-1).mean(1)
    groups = (distance >= np.median(distance)).astype(int) + 2 * (margin >= .02).astype(int)
    sessions = cold.read_metadata("TRAIN", tokens, ["session"])["session"]
    shuffled = groups.copy()
    rng = np.random.default_rng(270996)
    for session in np.unique(sessions):
        ii = np.flatnonzero(sessions == session)
        shuffled[ii] = rng.permutation(groups[ii])
    transform = pca(hidden)
    tangent = design(jacobian(controls, aux), basis(hidden, transform))
    encoded = [embed(torch.tensor(a, dtype=torch.float64)).numpy() for a in (base, demo, teacher)]
    diffs = encoded[2] - encoded[1]
    learnable = learnable_mask(bone, tokens, demo, teacher, aux, sessions)
    models, solve, error = systems(tangent, encoded[1] - encoded[0], diffs, groups, shuffled, learnable)
    models["source-best-action"] = solve(encoded[1] - encoded[0] + (margin > 0)[:, None] * diffs)
    local_mask = sum(1 << i for i in range(4) if np.any(groups == i) and margin[groups == i].mean() > 0)
    path = root / "readout.npz"
    np.savez(path, **transform, names=np.asarray(list(models)), coefficients=np.stack(list(models.values())))
    write(root / "fit.json", {"status": "FROZEN_STRONG_DYNAMICS_TRANSFER", "head_weights_sha256": weight,
          "bone": bone, "prior": method, "fit_rows": len(tokens), "source_score_sha256": sha(sr / "native-v1/complete.json"),
          "readout_sha256": sha(path), "contract_sha256": sha(PROTOCOL), "local_mask": local_mask,
          "refit_max_parameter_error": error, "parameter_count": tangent.shape[-1],
          "source_code": {f: sha(Path(__file__).parent / f) for f in ("head.py", "campaign.py")}})


def emit(bone, method, role, root):
    tokens, aux, hidden, controls, reference, _, _ = load_latents(bone, method, role, root)
    receipt = read(root / "fit.json")
    p = root / "readout.npz"
    if receipt["readout_sha256"] != sha(p):
        raise ValueError("Residual head changed after source fit")
    with np.load(p) as z:
        directions = basis(hidden, z)
        all_names = z["names"].tolist()
        names = all_names if role == "design" else list(dict.fromkeys(read(root / "selected.json")["arms"].values()))
        coeffs = z["coefficients"][[all_names.index(n) for n in names]]
    commands, errors = [], {}
    sample = np.arange(min(128, len(aux)))
    J = jacobian(controls[sample], aux[sample])
    B = embed(torch.from_numpy(reference[sample]).double()).numpy()
    for name, coeff in zip(names, coeffs, strict=True):
        poses, applied = roll(controls, aux, directions, coeff)
        if name == "original" and not np.allclose(poses, reference, rtol=0, atol=2e-5):
            raise ValueError("Zero residual differs from the original physical trajectory")
        commands.append(poses)
        linear = np.einsum("nktc,ntc->nk", J, applied[sample], optimize=True)
        actual = embed(torch.from_numpy(poses[sample]).double()).numpy() - B
        residual = np.linalg.norm(actual - linear, axis=1)
        errors[name] = {"taylor_error_median": float(np.median(residual)), "taylor_error_p95": float(np.quantile(residual, .95)),
                        "actual_displacement_mean": float(np.linalg.norm(actual, axis=1).mean())}
    folder = root / role
    folder.mkdir(exist_ok=True)
    np.savez(folder / "commands.npz", tokens=tokens, candidate_ids=np.tile(names, (len(aux), 1)), poses=np.stack(commands, 1))
    write(folder / "commands.json", {"status": "NONLINEAR_PHYSICAL_TRAJECTORIES", "rows": len(tokens), "models": names,
          "sha256": sha(folder / "commands.npz"), "local_at_actual_control_increment": errors, "jacobian_check_rows": len(sample)})


def score(root, role, workers):
    folder = root / role
    target = folder / "native-v1"
    if (target / "complete.json").exists():
        return
    temporary = folder / ("staging-" + uuid4().hex)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    subprocess.run([sys.executable, "-B", str(SRC / "score_candidates.py"), "--protocol", "v1", "--split", "TRAIN",
                    "--input", str(folder / "commands.npz"), "--output", str(temporary), "--batch-size", "64",
                    "--verify-per-scene", "1", "--workers", str(workers)], check=True, env=env)
    temporary.rename(target)


def select(root):
    tokens, values = native(root / "design")
    means = {k: float(v.mean()) for k, v in values.items()}
    def best(family, scores):
        names = [n for n in scores if n.startswith(family + "-")] + ["original"]
        def rank(name):
            x = 0 if name == "original" else int(name.rsplit("-", 1)[1])
            return round(scores[name], 10), int(name == "original"), -(x if family == "global" else x.bit_count()), -x
        return max(names, key=rank)
    with np.load(root / "design/commands.npz") as z:
        gt = cold.read_metadata("TRAIN", tokens, ["gt"])["gt"]
        ade = np.linalg.norm(z["poses"][..., :2] - gt[:, None, :, :2], axis=-1).mean((0, 2))
        imitation = dict(zip(z["candidate_ids"][0], -ade, strict=True))
    fit_r = read(root / "fit.json")
    arms = {a: best(a, means) for a in ("structured", "global", "shuffled")}
    arms.update({"original": "original", "highest-local": f"structured-{fit_r['local_mask']:02}", "all-demo": "global-00",
                 "all-teacher": "global-15", "fixed-80": "global-12", "source-oracle": "source-best-action",
                 "student-fit": "student-fit", "design-imitation": best("structured", imitation)})
    write(root / "selected.json", {"status": "FROZEN_BEFORE_STRONG_CONFIRM", "arms": arms,
          "head_weights_sha256": fit_r["head_weights_sha256"], "design_pdms": means,
          "score_sha256": sha(root / "design/native-v1/complete.json")})


def summarize(root):
    tokens, values = native(root / "confirm")
    arms = read(root / "selected.json")["arms"]
    sessions = cold.read_metadata("TRAIN", tokens, ["session"])["session"]
    _, labels, counts = np.unique(sessions, return_inverse=True, return_counts=True)
    draws = np.random.default_rng(270997).integers(0, len(counts), (10000, len(counts)))
    table = {}
    for k, model in arms.items():
        diff = values[arms["structured"]] - values[model]
        totals = np.bincount(labels, weights=diff, minlength=len(counts))
        ci = np.quantile(totals[draws].sum(1) / counts[draws].sum(1), [.025, .975])
        table[k] = {"selected": model, "pdms": float(values[model].mean()),
                    "structured_minus_pp": float(diff.mean()), "recording_ci95": ci.tolist()}
    gate = all(table[k]["structured_minus_pp"] >= .30 and table[k]["recording_ci95"][0] > 0 for k in ("global", "original"))
    write(root / "confirm/summary.json", {"status": "COMPLETE_STRONG_TEACHER_TRANSFER", "rows": len(tokens),
          "recordings": len(counts), "gate": gate and table["shuffled"]["structured_minus_pp"] >= 0, "comparisons": table,
          "score_sha256": sha(root / "confirm/native-v1/complete.json"), "selection_sha256": sha(root / "selected.json")})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bone", choices=["release", "sft-g2"], required=True)
    parser.add_argument("--method", choices=["bc", "drivor-v1"], required=True)
    parser.add_argument("--stage", choices=["design", "confirm"], required=True)
    parser.add_argument("--workers", type=int, default=34)
    args = parser.parse_args()
    torch.set_num_threads(min(10, len(os.sched_getaffinity(0))))
    root = STUDY / (args.bone + "-" + args.method)
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_NB | fcntl.LOCK_EX)
        if args.stage == "design" and not (root / "fit.json").is_file():
            fit(args.bone, args.method, root)
        if not (root / args.stage / "commands.json").is_file():
            emit(args.bone, args.method, args.stage, root)
        score(root, args.stage, args.workers)
        if args.stage == "design":
            select(root)
        else:
            summarize(root)


if __name__ == "__main__":
    main()
