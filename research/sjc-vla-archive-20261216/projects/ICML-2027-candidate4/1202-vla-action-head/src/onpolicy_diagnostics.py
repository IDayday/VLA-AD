"""Export identical-information baseline material and cross-radius diagnostics without training."""

import argparse
from pathlib import Path

import numpy as np

from onpolicy_panel import AXIS_NAMES, RADII, digest, finish, local, read_json, save


PROTOCOLS = ("mean", "v1", "v2")
TIE = 1e-8
WEIGHT_BETA = 4.


def statistic(values):
    if not values.size:
        return None
    return {"count": int(values.size), "mean": float(values.mean()), "quantiles_p10_p50_p90": np.quantile(values, [.1,.5,.9]).tolist()}


def signs(values):
    return np.where(values > TIE, 1, np.where(values < -TIE, -1, 0))


def radius_diagnostics(slope, valid, splits):
    result = {}
    for split in np.unique(splits):
        flag = splits == split
        axes = {}
        for i, name in enumerate(AXIS_NAMES):
            q, good = slope[flag, i], valid[flag, i]
            pairs = {}
            for a, b in ((0,1),(0,2),(1,2)):
                both = good[:, a] & good[:, b]
                spin_a, spin_b = signs(q[both, a]), signs(q[both, b])
                strict = (spin_a != 0) & (spin_b != 0)
                pairs[f"{RADII[a]}_vs_{RADII[b]}"] = {"scene_denominator": int(flag.sum()), "valid_both": int(both.sum()),
                    "strict_non_tied": int(strict.sum()), "sign_disagreements": int(np.sum(spin_a[strict] != spin_b[strict])),
                    "one_tied": int(np.sum((spin_a == 0) ^ (spin_b == 0))), "both_tied": int(np.sum((spin_a == 0) & (spin_b == 0))),
                    "abs_slope_change": statistic(np.abs(q[both, b] - q[both, a]))}
            axes[name] = {"abs_slope_by_radius": [statistic(np.abs(q[good[:, j], j])) for j in range(len(RADII))],
                          "cross_radius": pairs}
        result[str(split)] = axes
    return result


def export(args):
    root, dest = local(args.input).resolve(strict=True), local(args.output)
    if dest.exists():
        raise FileExistsError(dest)
    proof = read_json(root / "complete.json")
    path = root / "panel.npz"
    if proof["status"] != "complete_train_feedback" or proof["panel_sha256"] != digest(path):
        raise ValueError("Expected complete original on-policy labels")
    with np.load(path, allow_pickle=False) as data:
        tokens, splits, raw, basis = (data[k] for k in ("tokens", "split", "returns_by_protocol", "axis_basis"))
        valid, radii, feed = (data[k] for k in ("symmetric_effective", "realized_radius", "same_information_train_mask"))
    n, k = feed.shape
    fitted = splits == "TRAIN_FIT"
    if np.any(feed[~fitted]) or (proof["purpose"] == "transfer_only" and fitted.any()):
        raise ValueError("Non-fit or alternate-head rows cannot produce baseline targets")
    feedback = np.concatenate((raw.mean(axis=-1, keepdims=True), raw), axis=-1)
    base = dict(tokens=tokens, split=splits, same_information_train_mask=feed)
    report = {}
    for j, protocol in enumerate(PROTOCOLS):
        q = feedback[..., j]
        probe_pairs = q[:, 1:-1].reshape(n, len(AXIS_NAMES), len(RADII), 2)
        distance = radii[:, 1:-1].reshape(probe_pairs.shape).sum(axis=-1)
        delta = probe_pairs[..., 1]-probe_pairs[..., 0]
        slope = np.divide(delta, distance, out=np.full_like(delta, np.nan), where=(distance > 1e-8) & valid)
        q_ref = np.max(np.where(feed, q, -np.inf), axis=1)
        masked = np.zeros_like(q)
        masked[fitted] = np.where(feed[fitted], np.exp(WEIGHT_BETA*(q[fitted]-q_ref[fitted, None])), 0)
        weighted = np.divide(masked, masked.sum(axis=1, keepdims=True), out=np.zeros_like(masked), where=masked.sum(axis=1, keepdims=True) > 0)
        best = np.full(n, -1, dtype=int)
        best[fitted] = (feed[fitted] & (q[fitted] >= q_ref[fitted, None]-TIE)).argmax(axis=1)
        allowed = np.isfinite(slope[:, :-1]) & fitted[:, None, None]
        # Antithetic ES-style directional estimate on the same effective paired menu.
        summed = np.einsum("nbr,btk->ntk", np.where(allowed, slope[:, :-1], 0), basis[:-1])
        count = allowed.sum(axis=(1,2))
        es = np.divide(summed, count[:,None,None], out=np.zeros_like(summed), where=count[:,None,None] > 0)
        base.update({f"{protocol}_symmetric_deltas": delta, f"{protocol}_symmetric_slopes": slope,
                     f"{protocol}_reward_distill_weights": weighted, f"{protocol}_best_action_slot": best,
                     f"{protocol}_antithetic_es_direction_scaled": es, f"{protocol}_es_pairs": count})
        report[protocol] = {"axis_radius_diagnostics": radius_diagnostics(slope, np.isfinite(slope), splits),
                            "fit_scenes": int(fitted.sum()), "nontrivial_es_fit_scenes": int((count > 0).sum()),
                            "fit_noncenter_best_scenes": int((best > 0).sum()),
                            "best_labeled_gain_when_fit": statistic(q[np.flatnonzero(fitted), best[fitted]] - q[fitted,0]),
                            "es_norm_on_fit": statistic(np.linalg.norm(es[fitted].reshape(int(fitted.sum()),16), axis=1))}
    dest.mkdir(parents=True)
    save(dest / "baseline_material.npz", **base)
    finish(dest, {"status": "exported_no_training", "population": "TRAIN", "generator": proof["generator"],
                  "purpose": proof["purpose"], "source_panel_sha256": proof["panel_sha256"], "rows": n, "candidates_per_row": k,
                  "tolerance": TIE, "weight_beta": WEIGHT_BETA, "reports": report,
                  "baseline_material_sha256": digest(dest / "baseline_material.npz")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    export(parser.parse_args())
