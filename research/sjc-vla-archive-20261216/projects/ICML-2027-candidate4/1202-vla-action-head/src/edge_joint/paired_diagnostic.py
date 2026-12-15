"""Measure actual scoring regret from composing marginal metrics in matched TRAIN worlds."""
import hashlib
import json
from pathlib import Path

import numpy as np

TASK = Path(__file__).resolve().parents[2]
MENU = TASK / "manifests/score-clean-4096-512/TRAIN.npz"
LABELS = TASK / "results/clean-labels"
REGISTRATION = TASK / "research/edge-score-expectation.md"
OUT = TASK / "results/edge-score-expectation"
TOL = 1e-12


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def choose(value, truth, ids):
    tied = value >= value.max(axis=-1, keepdims=True) - TOL
    official = (truth * tied).sum(-1) / tied.sum(-1)
    chosen = np.where(tied, ids, np.iinfo(ids.dtype).max).argmin(-1)
    stable = np.take_along_axis(truth, chosen[..., None], axis=-1)[..., 0]
    return official, stable, tied


def evaluate(metrics, ids, gates, weights, target, p):
    prob = np.asarray([p, 1 - p])[None, :, None]
    mean = lambda value: (prob * value).sum(axis=1)
    gate = metrics[..., :gates].prod(-1)
    soft = metrics[..., gates:gates + len(weights)] @ weights
    actual = mean(metrics[..., target])
    joint_gate, soft_mean = mean(gate), mean(soft)
    marginal = np.prod((prob[..., None] * metrics[..., :gates]).sum(axis=1), axis=-1)
    outcomes = {}
    for name, value in (("component_product", marginal * soft_mean),
                        ("joint_gate_product", joint_gate * soft_mean),
                        ("joint_value", actual)):
        mean_tie, stable, tied = choose(value, actual, ids)
        oracle = actual.max(-1)
        outcomes[name] = np.stack([100 * (oracle - mean_tie), 100 * (oracle - stable),
                                   tied.sum(-1), (tied & (actual >= oracle[:, None] - TOL)).any(-1)], axis=1)
    covariance = actual - joint_gate * soft_mean
    gate_term = (joint_gate - marginal) * soft_mean
    error = actual - marginal * soft_mean
    if not np.allclose(error, covariance + gate_term, atol=1e-13, rtol=0):
        raise ArithmeticError("The conditional-moment decomposition failed")
    control = np.max(np.abs(gate * soft - metrics[..., target]))
    if control > 1e-12:
        raise ArithmeticError(f"Unexpected native recomposition error {control}")
    return outcomes, [float(np.mean(np.abs(x)) * 100) for x in (error, covariance, gate_term)]


def main():
    receipt = json.loads((LABELS / "complete.json").read_text())
    with np.load(MENU, allow_pickle=False) as panel:
        ids = panel["candidate_ids"].reshape(-1, 2, 64)
        sessions = panel["sessions"].reshape(-1, 2)
        if ids.shape != (2048, 2, 64) or not np.array_equal(ids[:, 0], ids[:, 1]) or (sessions[:, 0] == sessions[:, 1]).any():
            raise ValueError("Expected original independent recording pairs with identical commands")
        if not np.array_equal(panel["pair_side"], np.tile([0, 1], 2048)):
            raise ValueError("Original pairing was reordered")
    matrix, sources, details = {}, {}, {}
    for v, gates, weights, target in (("v1", 2, [5, 5, 2, 0], 6), ("v2", 4, [5, 5, 2, 2], 8)):
        file = LABELS / f"{v}-TRAIN.npy"
        sources[v] = sha(file)
        if sources[v] != receipt["files_sha256"][file.name]:
            raise ValueError("Native score file differs from its receipt")
        x = np.load(file, mmap_mode="r", allow_pickle=False).reshape(2048, 2, 64, -1)
        w = np.array(weights, dtype=np.float64) / sum(weights)
        for menu in (64, 48):
            for p in (.5, .75, .9, 1.):
                distributions = [p] if p == .5 else [p, 1 - p]
                arms, errors = [], []
                for q in distributions:
                    outcomes, abserr = evaluate(x[:, :, :menu], ids[:, 0, :menu], gates, w, target, q)
                    arms.append(outcomes)
                    errors.append(abserr)
                key = f"{v}_menu{menu}_certainty{p}"
                details[key] = {"mean_abs_gap_covariance_gate_pp": np.mean(errors, axis=0).tolist()}
                for arm in arms[0]:
                    raw = np.stack([a[arm] for a in arms], axis=1)
                    matrix[key + "_" + arm] = raw
                    loss = raw[..., 0]
                    details[key][arm] = {
                        "mean_regret_pp": float(loss.mean()), "mean_stable_id_regret_pp": float(raw[..., 1].mean()),
                        "fraction_regret_above_2pp": float((loss > 2 + TOL).mean()),
                        "fraction_all_maximizers_suboptimal": float((raw[..., 3] == 0).mean()),
                        "max_regret_pp": float(loss.max()), "mean_tie_count": float(raw[..., 2].mean()),
                    }
    gov = {v: details[f"{v}_menu64_certainty0.5"]["component_product"] for v in ("v1", "v2")}
    path = OUT / "paired-coarsening"
    path.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path / "paired.npz", sessions=sessions, **matrix)
    result = {"status": "COMPLETE_NATIVE_TRAIN_PAIRED_COARSENING", "pairs": 2048, "recordings": len(np.unique(sessions)),
              "source_sha256": sha(Path(__file__)), "protocol_sha256": sha(REGISTRATION), "menu_sha256": sha(MENU),
              "labels_sha256": sources, "results_sha256": sha(path / "paired.npz"), "results": details,
              "primary": gov, "continue": any(r["mean_regret_pp"] > .20 or r["fraction_regret_above_2pp"] > .03 for r in gov.values())}
    (path / "complete.json").write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
    print(json.dumps({"continue": result["continue"], "primary": gov}))


if __name__ == "__main__":
    main()
