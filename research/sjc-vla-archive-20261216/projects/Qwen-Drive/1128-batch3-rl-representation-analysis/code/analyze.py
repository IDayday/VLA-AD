"""Compute paired representation geometry, whole-group fits and log diagnostics."""
from collections import defaultdict
import csv
from pathlib import Path

import numpy as np
from scipy.linalg import eigh, subspace_angles

from prepare import WORK, POSITIONS, read, write

STATS = WORK / "analysis"
SEED = 20261128


def basis_from_gram(x, gram, k):
    values, vectors = eigh(gram, subset_by_index=(len(x) - k, len(x) - 1))
    assert values[0] > 0
    return (vectors[:, ::-1].T @ x) / np.sqrt(values[::-1, None])


def spectrum(gram):
    power = np.maximum(eigh(gram, eigvals_only=True)[::-1], 0)
    return power / power.sum()


def projection(x, direction):
    norm = np.linalg.norm(x, axis=1)
    length = np.linalg.norm(direction)
    dot = x @ direction
    return dot, np.divide(dot, norm * length, where=norm * length > 0,
                          out=np.full(len(x), np.nan))


def summarize_sign(dot, cosine):
    valid = np.isfinite(cosine)
    return {"n": len(dot), "positive": int((dot > 0).sum()), "negative": int((dot < 0).sum()),
            "zero": int((dot == 0).sum()), "same_way": float((dot > 0).mean()),
            "mean_cosine": float(cosine[valid].mean()) if valid.any() else None}


def load(path, items, sides):
    result = {}
    assert {p.stem for p in path.glob("*.npz")} == set(items)
    for token, item in items.items():
        with np.load(path / f"{token}.npz") as f:
            assert list(f["positions"]) == list(POSITIONS)
            actual_sides = list(f["sides"])
            assert set(actual_sides) == set(sides)
            array = f["vectors"][[actual_sides.index(s) for s in sides]]
        assert array.shape == (len(sides), 4, 2560) and np.isfinite(array).all()
        receipt = read(path / f"{token}.json")
        assert receipt["token"] == token and receipt["input_hash"] == item["input_hash"]
        for side in sides:
            observed = receipt["sides"][side]
            expected = item["turns"][side]
            assert observed["anchor"] == expected["mrope_anchor"]
            assert observed["ending"] == expected["turn_ending_token_ids"]
            assert observed["body_tokens"] == len(expected["closed_assistant_token_ids"]) - 6
            if "positions" in item:
                assert observed["positions"] == list(item["positions"][side].values())
        result[token] = array
    return result


def run_group(n, tokens, x, rows, controls, control_rows, details):
    log = [rows[t]["driving_log"] for t in tokens]
    names, logs = np.unique(log, return_inverse=True)
    membership = np.equal.outer(logs, np.arange(len(names))).astype(float)
    per_log_n = membership.sum(axis=0)
    labels = np.array([rows[t]["failure_class"] for t in tokens])
    length_delta = np.array([rows[t]["assistant_token_delta"] for t in tokens])
    rng = np.random.default_rng([SEED, n])
    draws = rng.multinomial(len(names), np.full(len(names), 1 / len(names)), size=2000)
    flips = rng.choice([-1, 1], size=(len(names), 1000))[logs]
    subsamples = []
    if n > 65:
        first = int(round(65 * (labels == "A1").mean()))
        a, b = (np.flatnonzero(labels == name) for name in ("A1", "A2"))
        subsamples = [np.r_[rng.choice(a, first, replace=False), rng.choice(b, 65-first, replace=False)]
                      for _ in range(200)]
    stats, capture = {}, {"tokens": tokens, "position_names": POSITIONS}
    grams = [d @ d.T for d in x]
    vectors = [basis_from_gram(d, gram, 10) for d, gram in zip(x, grams)]
    all_norm = (x ** 2).sum(axis=-1)
    totals = all_norm.sum(axis=1)
    transfer = np.empty((4, 4))
    transfer_cv = np.zeros((4, 4))
    loo_dot = np.empty((4, n))
    loo_cos = np.empty((4, n))
    loo_self = np.empty((4, n))
    for fold in range(len(names)):
        held = np.flatnonzero(logs == fold)
        fit = np.flatnonzero(logs != fold)
        for p, (d, gram) in enumerate(zip(x, grams)):
            loo_dot[p, held], loo_cos[p, held] = projection(d[held], d[fit].mean(axis=0))
            axes = basis_from_gram(d[fit], gram[np.ix_(fit, fit)], 5)
            energy = ((x[:, held, :] @ axes.T)**2).sum(axis=-1)
            transfer_cv[p] += energy.sum(axis=1)
            loo_self[p, held] = energy[p]
    for p, (d, gram, axes) in enumerate(zip(x, grams, vectors)):
        label = POSITIONS[p]
        dist = spectrum(gram)
        cumulative = np.cumsum(dist)
        full_dot, full_cos = projection(d, d.mean(axis=0))
        base = summarize_sign(full_dot, full_cos)
        assert np.allclose(axes @ axes.T, np.eye(len(axes)), atol=1e-7)
        assert np.allclose(np.sum((d @ axes[:5].T)**2) / totals[p], cumulative[4], atol=1e-8)
        transfer[p] = ((x @ axes[:5].T)**2).sum(axis=(1, 2)) / totals
        conditional = summarize_sign(loo_dot[p], loo_cos[p])
        conditional["energy5"] = float(loo_self[p].sum() / totals[p])
        positive_per_log = (loo_dot[p] > 0) @ membership
        energy_per_log = loo_self[p] @ membership
        norms_per_log = all_norm[p] @ membership
        cosine_per_log = np.nan_to_num(loo_cos[p]) @ membership
        valid_per_log = np.isfinite(loo_cos[p]) @ membership
        conditional["ci95"] = {
            "same_way": np.quantile((draws @ positive_per_log) / (draws @ per_log_n), [.025,.975]).tolist(),
            "energy5": np.quantile((draws @ energy_per_log) / (draws @ norms_per_log), [.025,.975]).tolist(),
            "mean_cosine": np.quantile((draws @ cosine_per_log) / (draws @ valid_per_log), [.025,.975]).tolist(),
        }
        between = gram * (logs[:, None] != logs[None, :])
        chance = (flips * (between @ flips) > 0).mean(axis=0)
        conditional["permutation"] = {"median": float(np.median(chance)),
                                      "ci95": np.quantile(chance,[.025,.975]).tolist(),
                                      "p_one_sided": float(((chance >= conditional["same_way"]).sum()+1)/(len(chance)+1))}
        sampled = [np.cumsum(spectrum(gram[np.ix_(take, take)])) for take in subsamples]
        comparison = {}
        for token, variants in controls.items():
            fit = np.array(log) != control_rows[token]["driving_log"]
            direction = d[fit].mean(axis=0)
            difference = variants[1:, p].astype(float) - variants[0, p]
            dot, cos = projection(difference, direction)
            comparison[token] = {"dot": dot.tolist(), "cosine": cos.tolist(),
                                 "norm": np.linalg.norm(difference, axis=1).tolist()}
        stats[label] = {
            "full": base | {"energy": dist.tolist(), "cumulative": cumulative.tolist(),
                            "length_cosine_spearman": float(rank_correlation(length_delta, full_cos)),
                            "by_failure": {name: summarize_sign(full_dot[labels == name], full_cos[labels == name])
                                           for name in ("A1", "A2")}},
            "log_reference": conditional, "control": comparison,
            "size65_cumulative_quantiles": np.quantile(sampled, [.025,.5,.975], axis=0).tolist() if sampled else None,
        }
        for i, token in enumerate(tokens):
            details.append((n, label, token, log[i], labels[i], length_delta[i], all_norm[p,i]**.5,
                            full_dot[i], full_cos[i], loo_dot[p,i], loo_cos[p,i], loo_self[p,i], all_norm[p,i]))
        capture[label + "_axes"] = axes
        capture[label + "_mean"] = d.mean(axis=0)
        capture[label + "_spectrum"] = np.sqrt(dist * totals[p])
    angles = [[np.degrees(subspace_angles(a[:5].T, b[:5].T)).tolist() for b in vectors] for a in vectors]
    np.savez_compressed(STATS / f"group-{n}.npz", **capture)
    write(STATS / f"sampling-{n}.json",
          {"tokens": tokens, "logs": names.tolist(), "equal_size_indices": [i.tolist() for i in subsamples],
           "bootstrap_log_counts": draws.tolist(), "permutation_log_signs":
               np.stack([flips[np.flatnonzero(logs == j)[0]] for j in range(len(names))]).tolist()})
    return {"pairs": n, "logs": len(names), "sites": stats, "transfer": transfer.tolist(),
            "transfer_log_reference": (transfer_cv / totals).tolist(), "angles_deg": angles}


def rank_correlation(x, y):
    from scipy.stats import spearmanr
    return spearmanr(x, y, nan_policy="omit").statistic


def main():
    manifest = read(WORK / "manifest.json")
    formal = WORK / "formal"
    receipt = read(formal / "acceptance.json")
    assert (receipt["status"], receipt["pairs"], receipt["controls"], receipt["cards"]) == ("accepted", 156, 16, 16)
    rows = manifest["rows"]
    controls = load(formal / "controls", manifest["controls"], ("original", "paraphrase", "target"))
    samples = load(formal / "main", rows, ("original", "corrected"))
    STATS.mkdir(parents=True, exist_ok=True)
    tokens = sorted(samples)
    np.savez_compressed(STATS / "representations.npz", tokens=tokens, positions=POSITIONS,
                        sides=["original","corrected"], vectors=np.stack([samples[t] for t in tokens]))
    details, results = [], {}
    for name, group in manifest["groups"].items():
        paired = np.stack([samples[t] for t in group]).astype(float)
        x = (paired[:,1] - paired[:,0]).transpose(1,0,2).copy()
        results[name] = run_group(int(name), group, x, rows, controls, manifest["controls"], details)
        print("Analyzed", name, flush=True)
    with (STATS / "scene-projections.tsv").open("w", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow(["pairs","position","scene_token","driving_log","failure_class","token_delta",
                         "delta_norm","full_dot","full_cosine","leave_log_out_dot","leave_log_out_cosine",
                         "leave_log_out_energy5","squared_norm"])
        writer.writerows(details)
    write(STATS / "geometry.json", results)


if __name__ == "__main__":
    main()
