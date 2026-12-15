"""Fit B23 TRAIN partitions and the paired fixed-translation controls."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import pickle
import sys
import time

import numpy as np
from scipy.cluster.hierarchy import cut_tree, linkage
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from sklearn.cluster import DBSCAN
from sklearn.mixture import GaussianMixture

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT.parent
sys.path.insert(0, str(WORK / "1102-repair_framework_consolidation_batch13/code"))
from b13_expert_fit import modules
from b13_common import read, ref

BASELINE = WORK / "1106-il_v2_core_ablations_batch16/resources/NEW_BASELINE.json"
QUANTILES = [.02, .05, .10, .20, .30, .40, .50, .60, .70, .80, .90, .95, .99]


def write(path, payload):
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


class Sources:
    def __init__(self):
        self.baseline = read(BASELINE)
        pair_path = self.baseline["pairs"]["path"]
        assert ref(pair_path) == self.baseline["pairs"]
        pair = read(pair_path)
        assert ref(pair["artifact"]["path"]) == pair["artifact"]
        with np.load(pair["artifact"]["path"], allow_pickle=False) as data:
            self.base = data["base"].astype(np.float64)
            self.target = data["teacher"].astype(np.float64)
        self.delta = self.target - self.base
        self.rms = np.linalg.norm(self.delta, axis=1) / np.sqrt(384)
        self.active = self.rms > np.maximum(1e-8, 1e-5 * self.rms)
        self.direction = np.divide(
            self.delta, np.linalg.norm(self.delta, axis=1, keepdims=True),
            out=np.zeros_like(self.delta), where=self.active[:, None],
        )
        self.rows = pair["rows"]
        self.tokens = np.array([r["token"] for r in self.rows])
        self.sessions = np.array([r["session"] for r in self.rows])
        receipt = read(self.baseline["fit"]["path"])
        assert ref(receipt["artifact"]["path"]) == receipt["artifact"]
        self.original = pickle.loads(Path(receipt["artifact"]["path"]).read_bytes())
        self.original_order = read(self.baseline["selection"]["path"])["permutations"]["-1"]
        self.folds = np.array([self.original["folds"][s] for s in self.sessions])
        assert self.delta.shape == (2386, 384)
        assert np.array_equal(self.original["fit_indices"], np.arange(len(self.delta)))
        assert np.isclose(np.median(self.rms), self.baseline["D0"], atol=1e-12)
        self.source_ref = pair["artifact"]
        self.geo, _ = modules()

    def space(self, rows):
        if np.all(rows):
            return self.original["basis"], float(self.baseline["D0"])
        basis = self.geo.fit_space(self.base[rows], self.target[rows], self.rms[rows],
                                   "D", "valid_shared384", 48)
        assert basis["status"] == "VALID_SPACE"
        return basis["basis"], float(np.median(self.rms[rows]))

    def canonical(self, labels):
        k = len(set(labels) - {-1})
        centers = np.stack([self.direction[labels == j].mean(0) for j in range(k)])
        centers /= np.maximum(np.linalg.norm(centers, axis=1, keepdims=True), 1e-12)
        anchors = np.random.default_rng(2026111326 + k).normal(size=(k, 384))
        anchors /= np.linalg.norm(anchors, axis=1, keepdims=True)
        slots, members = linear_sum_assignment(-(anchors @ centers.T))
        assert np.array_equal(slots, np.arange(k))
        return members.tolist()

    def publish(self, name, indexed_labels, detail, fit_rows=None, canonical=None, **extras):
        fit_rows = np.ones(len(self.rows), bool) if fit_rows is None else fit_rows
        active = fit_rows & self.active
        labels = np.full(len(self.rows), -1, dtype=np.int64)
        labels[active] = indexed_labels
        k = len(set(indexed_labels) - {-1})
        usable = np.flatnonzero(fit_rows & (~self.active | (labels >= 0)))
        labels[usable] = self.geo.assign_zero_rows(
            labels[usable], ~self.active[usable], self.tokens[usable].tolist(), k,
        )
        basis, d0 = self.space(fit_rows)
        if canonical is None:
            canonical = self.canonical(labels)
        result = [np.zeros(384)]
        groups = []
        for slot, group in enumerate(canonical, start=1):
            indices = np.flatnonzero(labels == group)
            assert indices.size
            delta = self.target[indices] @ basis - self.base[indices] @ basis
            unit = delta / np.maximum(np.linalg.norm(delta, axis=1, keepdims=True), 1e-12)
            center = unit.mean(0)
            length = float(np.linalg.norm(center))
            q = center / max(length, 1e-12) * d0 * np.sqrt(384.0)
            physical = (2.0 * q) @ basis.T
            physical *= min(1.0, 2 * d0 / max(float(np.linalg.norm(physical)) / np.sqrt(384), 1e-20))
            result.append(physical)
            groups.append(dict(slot=slot, original_cluster=int(group), pairs=int(indices.size),
                               sessions=int(np.unique(self.sessions[indices]).size),
                               mean_direction_length=length))
        delta = np.asarray(result, dtype=np.float32)
        if name == "spherical_k32":
            frozen = read(self.baseline["main_native_unit_deltas"]["path"])
            expected = np.load(frozen["arrays"]["delta"], mmap_mode="r")[0]
            error = float(np.max(np.abs(delta - expected)))
            assert error < 2e-5, error
            detail["official_delta_max_abs_error"] = error
            delta = expected.copy()
        out = ROOT / "libraries" / name
        out.mkdir(exist_ok=False)
        path = out / "LIBRARY.npz"
        np.savez(path, delta=delta, basis=basis, labels=labels, slots=np.array(canonical),
                 fit_rows=fit_rows, **extras)
        write(out / "COMPLETE.json",
              dict(status="FROZEN_B23_TRANSLATION_BANK", name=name, K=k, dose=1, D0=d0,
                   alpha=2, cap_D0=2, groups=groups, fit_pairs=int(fit_rows.sum()),
                   density_noise=int((active & (labels < 0)).sum()),
                   sources=self.source_ref, library=ref(path), detail=detail))
        print(name, k, "groups", flush=True)


def hierarchical(src, method):
    active = src.active
    tree = linkage(src.direction[active], method=method, metric="euclidean")
    src.publish(f"{method}_k32", cut_tree(tree, n_clusters=[32])[:, 0], {"method": method}, tree=tree)
    rows = src.folds != 0
    panel_tree = linkage(src.direction[active & rows], method=method, metric="euclidean")
    standard = [4, 8, 16, 24, 32, 48]
    n = int((active & rows).sum())
    gaps = {k: float(panel_tree[n-k, 2] - panel_tree[n-k-1, 2])
            for k in range(4, 49) if k not in standard}
    ks = sorted(standard + sorted(gaps, key=lambda k: (-gaps[k], k))[:2])
    for k, lab in zip(ks, cut_tree(panel_tree, n_clusters=ks).T):
        src.publish(f"panel_{method}_k{k}", lab, {"method": method, "held_fold": 0}, rows, tree=panel_tree)


def mixture(src):
    x = src.direction[src.active]
    tries = []
    for covariance, reg, steps in [("diag", 1e-5, 300), ("diag", 1e-4, 600),
                                   ("spherical", 1e-4, 600)]:
        valid = []
        for seed in range(2026111901, 2026111921):
            g = GaussianMixture(n_components=32, covariance_type=covariance, reg_covar=reg,
                                tol=1e-3, max_iter=steps, random_state=seed, n_init=1)
            try:
                labels = g.fit_predict(x)
                p = g.predict_proba(x)
                entropy = float((-p * np.log(p.clip(1e-300))).sum(1).mean())
                loglike = float(g.score(x))
                row = dict(covariance=covariance, reg=reg, seed=seed, converged=bool(g.converged_),
                           log_likelihood=loglike if np.isfinite(loglike) else None,
                           counts=np.bincount(labels, minlength=32).tolist(),
                           min_weight=float(g.weights_.min()), mean_entropy=entropy)
                if g.converged_ and len(set(labels)) == 32 and np.isfinite(loglike):
                    valid.append((loglike, -seed, labels, g, row))
            except (ValueError, np.linalg.LinAlgError) as e:
                row = dict(seed=seed, covariance=covariance, reg=reg, error=str(e))
            tries.append(row)
        if valid:
            _, _, labels, g, selection = max(valid, key=lambda row: row[:2])
            src.publish("gmm_k32", labels, dict(selection=selection, trials=tries),
                        means=g.means_, covariances=g.covariances_, weights=g.weights_)
            return
    write(ROOT / "libraries/GMM_DEGENERATE.json", {"status": "NO_VALID_32_COMPONENT_GMM", "trials": tries})


def fit_density(distances, ordered, m, quantile):
    eps = max(np.nextafter(0., 1.), float(np.quantile(ordered[:, m - 1], quantile)))
    return DBSCAN(metric="precomputed", eps=eps, min_samples=m).fit_predict(distances), eps


def summarize(labels):
    counts = np.bincount(labels[labels >= 0])
    k = len(counts)
    coverage = float((labels >= 0).mean())
    largest = float(counts.max() / counts.sum()) if k else 0.
    return dict(k=k, coverage=coverage, largest=largest,
                passes=bool(2 <= k <= 32 and coverage >= .5 and largest <= .9))


def cocluster_jaccard(a, b):
    def pairs(x):
        _, n = np.unique(x, axis=0, return_counts=True)
        return int(np.sum(n * (n - 1) // 2))
    keep = (a >= 0) & (b >= 0)
    inter = pairs(np.column_stack([a[keep], b[keep]]))
    union = pairs(a[a >= 0, None]) + pairs(b[b >= 0, None]) - inter
    return inter / union if union else 0.


def spherical(src, k, keep):
    src.geo.K_MENU = tuple(range(1, 49))
    basis = src.original["basis"]
    ids = np.flatnonzero(keep)
    g = src.geo.geometry(basis, dict(view="valid_shared384"), np.full(len(ids), .5),
                         src.delta[ids], src.rms[ids])
    identity = hashlib.sha256((src.source_ref["sha256"] + "|" + str(ids.tolist())).encode()).hexdigest()
    cluster = src.geo.cluster(g, "C_to_P", k, src.tokens[ids].tolist(),
                              src.sessions[ids].tolist(), identity)
    return cluster["labels"][src.active[ids]]


def density(src):
    full = cdist(src.direction[src.active], src.direction[src.active])
    np.fill_diagonal(full, 0.)
    active_folds = src.folds[src.active]
    selectors = [np.ones(len(full), dtype=bool)] + [active_folds != i for i in range(5)]
    distances = [full[np.ix_(s, s)] for s in selectors]
    sorted_dist = [np.partition(d, kth=[3, 7, 15], axis=1) for d in distances]
    trials = []
    for m in [4, 8, 16]:
        for q in QUANTILES:
            fit = [fit_density(d, near, m, q) for d, near in zip(distances, sorted_dist)]
            labels = fit[0][0]
            stats = [summarize(y) for y, _ in fit]
            stability = float(np.mean([cocluster_jaccard(labels[s], y)
                                       for s, (y, _) in zip(selectors[1:], fit[1:])]))
            trials.append((labels, dict(m=m, q=q, eps=[e for _, e in fit], **stats[0],
                                        folds=stats[1:], passes_folds=sum(s["passes"] for s in stats[1:]),
                                        stability=stability)))
    def order(trial):
        row = trial[1]
        return row["stability"], row["coverage"], -abs(row["k"] - 32), row["m"], -row["q"]
    preferred = [item for item in trials if item[1]["passes"] and item[1]["passes_folds"] >= 4]
    multi = [item for item in trials if 2 <= item[1]["k"] <= 32]
    singles = [item for item in trials if item[1]["k"] == 1]
    if preferred:
        labels, win = max(preferred, key=order)
    elif multi:
        labels, win = max(multi, key=lambda a: (a[1]["passes_folds"], *order(a)))
    elif singles:
        labels, win = max(singles, key=lambda a: (a[1]["coverage"], *order(a)))
    else:
        eps = float(np.nextafter(full.max(), np.inf))
        labels = DBSCAN(metric="precomputed", eps=eps, min_samples=4).fit_predict(full)
        win = dict(m=4, eps=[eps], q=None, degenerate_connection_probe=True, **summarize(labels))
    k = win["k"]
    existing = ROOT / "libraries" / f"dbscan_k{k}" / "COMPLETE.json"
    if existing.is_file():
        old = read(existing)
        assert old["sources"] == src.source_ref and old["detail"]["selected"]["k"] == k
        with np.load(old["library"]["path"]) as data:
            assert np.array_equal(data["labels"][src.active], labels)
    else:
        src.publish(f"dbscan_k{k}", labels, {"selected": win, "trials": [r for _, r in trials]})
    if k != 32:
        all_rows = np.ones(len(src.rows), dtype=bool)
        src.publish(f"dbscan_match_all_k{k}", spherical(src, k, all_rows),
                    {"comparison": "DBSCAN same K all pairs"})
    if 1.0 - win["coverage"] >= .10:
        keep = ~src.active
        keep[src.active] = labels >= 0
        fitted_labels = spherical(src, k, keep)
        included = np.full(src.active.sum(), -1, dtype=np.int64)
        included[labels >= 0] = fitted_labels
        src.publish(f"dbscan_match_retained_k{k}", included, {"comparison": "DBSCAN same K retained pairs"})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("method", choices=["average", "ward", "gmm", "dbscan", "baseline"])
    method = p.parse_args().method
    start = time.monotonic()
    src = Sources()
    if method in ("average", "ward"):
        hierarchical(src, method)
    elif method == "gmm":
        mixture(src)
    elif method == "dbscan":
        density(src)
    else:
        labels = src.original["cluster"]["labels"][src.active]
        src.publish("spherical_k32", labels, {"official_membership": True}, canonical=src.original_order)
    print(method, "seconds", round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    main()
