"""Fit and freeze repair operators using held TRAIN sessions and actual S0 behavior."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import multiprocessing as mp
from pathlib import Path
import os
import pickle
import sys
import time

import numpy as np
from scipy.cluster.hierarchy import cut_tree, linkage
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from sklearn.cluster import DBSCAN
from sklearn.mixture import GaussianMixture

from build_banks import ROOT, Sources, ref, read, spherical, write
from hierarchy_panel import PHYSICAL, session_fold, token_order

METHODS = ("translation", "covariance_alignment", "gaussian_ot", "mlp")
SEED = 2026111925
REG = 0.20
FLOOR = 1e-8
SQRT_D = np.sqrt(384.0)
OP = ROOT.parent / "1024-representation_distillation_diagnosis_batch5/stage2/offline_library/code"
B13 = ROOT.parent / "1102-repair_framework_consolidation_batch13"


def spectral(a, power):
    value, basis = np.linalg.eigh((a + a.T) * .5)
    return (basis * np.maximum(value, FLOOR) ** power) @ basis.T


def covariance(x):
    a = np.cov(x, rowvar=False, ddof=1)
    a = (1 - REG) * a + REG * np.trace(a) / len(a) * np.eye(len(a))
    return spectral(a, 1.)


def fit_operators(spec):
    idx, base, target, tokens, d0, use_methods = spec
    began = time.monotonic()
    cpu_start = time.process_time()
    sys.path.insert(0, str(OP))
    import torch
    from ol_l1_operators_v1 import MLPTrainingSession, paired_rows

    torch.set_num_threads(1)
    ops = {}
    errors = {}
    delta = target - base
    directions = delta / np.maximum(np.linalg.norm(delta, axis=1, keepdims=True), 1e-12)
    center = directions.mean(0)
    if "translation" in use_methods:
        ops["translation"] = dict(vector=center / max(np.linalg.norm(center), 1e-12) * d0 * SQRT_D)
    for method in ("covariance_alignment", "gaussian_ot"):
        if method not in use_methods:
            continue
        try:
            cf, cs = covariance(base), covariance(target)
            white = spectral(cf, -.5)
            if method == "covariance_alignment":
                m = spectral(cs, .5) @ white
            else:
                half = spectral(cf, .5)
                m = white @ spectral(half @ cs @ half, .5) @ white
            relative = float(np.linalg.norm(m @ cf @ m.T-cs) / max(np.linalg.norm(cs), FLOOR))
            assert np.isfinite(relative) and relative < 1e-5, relative
            mu, nu = base.mean(0), target.mean(0)
            assert np.isfinite(m).all() and np.isfinite(mu).all() and np.isfinite(nu).all()
            ops[method] = dict(M=m, failed_mean=mu, success_mean=nu, covariance_error=relative)
        except (AssertionError, ValueError, np.linalg.LinAlgError) as error:
            errors[method] = str(error)
    if "mlp" in use_methods:
        try:
            seed = int(sha256((str(SEED) + "|" + "|".join(sorted(tokens))).encode()).hexdigest()[:8], 16)
            session = MLPTrainingSession(paired_rows(base, target), d0, seed)
            for _ in range(2000):
                session.step()
            saved = session.snapshot()
            assert saved["step"] == 2000 and all(torch.isfinite(v).all() for v in saved["model"].values())
            ops["mlp"] = {k: saved[k] for k in ("mean", "scale", "D0", "model", "seed", "step", "recipe")}
        except (AssertionError, RuntimeError, ValueError) as error:
            errors["mlp"] = str(error)
    return idx, ops, errors, dict(wall_seconds=time.monotonic()-began, CPU_seconds=time.process_time()-cpu_start)


def dense_fit(src, rows, density):
    q = density["q"]
    m = density["m"]
    x = src.direction[rows & src.active]
    distances = cdist(x, x)
    np.fill_diagonal(distances, 0.)
    eps = float(np.quantile(np.partition(distances, kth=m-1, axis=1)[:,m-1], q)) if q is not None else float(np.nextafter(distances.max(), np.inf))
    eps = max(eps, np.nextafter(0., 1.))
    db = DBSCAN(eps=eps, min_samples=m, metric="precomputed").fit(distances)
    held = src.direction[~rows & src.active]
    core = db.core_sample_indices_
    predicted = np.full(len(held), -1, dtype=np.int64)
    if len(core):
        gap = cdist(held, x[core])
        nearest = gap.argmin(1)
        trusted = gap[np.arange(len(held)), nearest] <= eps
        predicted[trusted] = db.labels_[core[nearest[trusted]]]
    return db.labels_, predicted, eps


def held_labels(src, full, rows):
    k = full["K"]
    x = src.direction[rows & src.active]
    held = src.direction[~rows & src.active]
    method = full["name"]
    fitting_rows = rows.copy()
    extra = {}
    if method.startswith("dbscan_k"):
        labels, prediction, eps = dense_fit(src, rows, full["detail"]["selected"])
        extra["fold_radius"] = eps
    elif method.startswith("gmm"):
        attempts = []
        choice = full["detail"]["selection"]
        candidates = []
        for seed in range(2026111901, 2026111921):
            model = GaussianMixture(n_components=k, covariance_type=choice["covariance"], reg_covar=choice["reg"],
                                    tol=1e-3, max_iter=choice.get("max_iter", 300 if choice["reg"] == 1e-5 else 600),
                                    random_state=seed)
            assigned = model.fit_predict(x)
            score = float(model.score(x))
            valid = bool(model.converged_ and len(set(assigned)) == k and np.isfinite(score))
            attempts.append(dict(seed=seed, valid=valid, log_likelihood=score if np.isfinite(score) else None))
            if valid:
                candidates.append((score, -seed, model, assigned))
        if not candidates:
            labels = np.full(len(x), -1, np.int64)
            prediction = np.full(len(held), -1, np.int64)
            extra["all_models_invalid"] = True
        else:
            _, negative_seed, model, labels = max(candidates, key=lambda r:r[:2])
            prediction = model.predict(held)
            extra["seed"] = -negative_seed
        extra["fold_gmm_attempts"] = attempts
    elif method.startswith(("average", "ward")):
        linkage_name = method.split("_", 1)[0]
        tree = linkage(x, method=linkage_name, metric="euclidean")
        labels = cut_tree(tree, n_clusters=[k])[:, 0]
        if linkage_name == "average":
            d = cdist(held, x)
            prediction = np.stack([d[:,labels == i].mean(1) for i in range(k)], axis=1).argmin(1)
        else:
            centers = np.stack([x[labels == i].mean(0) for i in range(k)])
            n = np.bincount(labels, minlength=k)
            prediction = (cdist(held, centers, "sqeuclidean") * n/(n+1)).argmin(1)
    else:
        if method.startswith("dbscan_match_retained"):
            bank = read(ROOT / "libraries" / f"dbscan_k{k}" / "COMPLETE.json")
            density, _, radius = dense_fit(src, rows, bank["detail"]["selected"])
            keep = rows & ~src.active
            pos = np.flatnonzero(rows & src.active)
            keep[pos[density >= 0]] = True
            fitting_rows = keep
            extra["fold_radius"] = radius
        fit = spherical(src, k, fitting_rows)
        labels = np.full(len(x), -1, np.int64)
        labels[fitting_rows[rows & src.active]] = fit
        centers = np.stack([src.direction[fitting_rows & src.active][fit == i].mean(0) for i in range(k)])
        centers /= np.maximum(np.linalg.norm(centers, axis=1, keepdims=True), 1e-12)
        prediction = (held @ centers.T).argmax(1)
    fit_label = np.full(len(src.rows), -1, np.int64)
    fit_label[rows & src.active] = labels
    groups = len(set(fit_label) - {-1})
    use = np.flatnonzero(fitting_rows & (~src.active | (fit_label >= 0)))
    if groups:
        fit_label[use] = src.geo.assign_zero_rows(fit_label[use], ~src.active[use], src.tokens[use].tolist(), groups)
    hold_label = np.full(len(src.rows), -1, np.int64)
    hold_label[~rows & src.active] = prediction
    return fit_label, hold_label, fitting_rows, groups, extra


def rot_sample(rows, cases, key, limit=64):
    by_session = defaultdict(list)
    for i in rows:
        by_session[cases[i]["session"]].append(i)
    sessions = sorted(by_session, key=lambda s: token_order(key, s))
    for s in sessions:
        by_session[s].sort(key=lambda i: token_order(key, cases[i]["token"]))
    out = []
    for offset in range(max((len(v) for v in by_session.values()), default=0)):
        for s in sessions:
            if len(by_session[s]) > offset:
                out.append(by_session[s][offset])
                if len(out) == limit:
                    return out
    return out


def fit(bank_path, out, workers):
    start = time.monotonic()
    src = Sources()
    bank = read(bank_path)
    fit_rows = src.folds <= 2
    labels, held, keep, k, extra = held_labels(src, bank, fit_rows)
    basis, d0 = src.space(fit_rows)
    # Even the retained-pair match estimates D48 and D0 on all fitting sessions.
    base, target = src.base @ basis, src.target @ basis
    cases = read(read(PHYSICAL)["cases"]["path"])["cases"]
    lookup = {c["token"]: c["global_index"] for c in cases}
    qualified = np.array([lookup[t] for t in src.tokens])
    natural = [c["global_index"] for c in cases if c["population"] == "TRAIN"
               and c["base_own"][0] > 90 and session_fold(src, c["session"]) in (3,4)]
    clusters, work = [], []
    for group in range(k):
        selected = np.flatnonzero(labels == group)
        inside = qualified[held == group].tolist()
        outside = qualified[(~fit_rows) & src.active & (held != group)].tolist()
        key = f"{SEED}|{bank['name']}|{group}"
        others = rot_sample(outside, cases, key+"|other")
        high = rot_sample([i for i in natural if i not in set(inside+others)], cases, key+"|high")
        session_counts = [len(set(cases[i]["session"] for i in rows)) for rows in (inside, others, high)]
        fits = len(np.unique(src.sessions[selected]))
        weak = (len(selected) < 8 or fits < 2 or len(inside) < 6 or session_counts[0] < 3 or session_counts[2] < 3)
        clusters.append(dict(group=group, fit_pairs=len(selected), fit_sessions=fits,
                             pools=dict(inside=inside, other=others, high=high),
                             pool_sessions=session_counts, weak_support=weak))
        work.append((group, base[selected], target[selected], src.tokens[selected].tolist(),
                     d0, ["translation"] if weak else METHODS))
    out.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
        fitted = dict((row[0], row[1:]) for row in pool.map(fit_operators, work))
    payload = dict(basis=basis, D0=d0, fit_labels=labels, held_labels=held, fitting_rows=keep, fitted=fitted)
    path = out / "OPERATORS.pkl"
    path.write_bytes(pickle.dumps(payload, protocol=4))
    write(out / "COMPLETE.json", dict(status="PASS_B23_FOLD_OPS_FITTED", name=bank["name"], bank=ref(bank_path),
         retained_groups=k, fit_folds=[0,1,2], screen_folds=[3,4], extra=extra, clusters=clusters,
         fit_data=ref(path), errors={str(key): value[1] for key,value in fitted.items()},
         cost={str(key): value[2] for key,value in fitted.items()}, wall_seconds=time.monotonic()-start))
    print(bank["name"], "fold operator candidates ready", flush=True)


def apply_operator(name, data, mean, basis, d0):
    if name == "translation":
        q = data["vector"]
    else:
        x = np.asarray(mean, np.float64) @ basis
        if name == "mlp":
            import torch
            p = torch.from_numpy(((x-data["mean"])/data["scale"]).astype(np.float32))[None]
            layers = list(data["model"].values())
            with torch.no_grad():
                hidden = torch.tanh(torch.nn.functional.linear(p, layers[0], layers[1]))
                q = torch.nn.functional.linear(hidden, layers[2], layers[3])[0].numpy().astype(np.float64) * data["D0"]
        else:
            q = data["success_mean"] + data["M"] @ (x-data["failed_mean"]) - x
    delta = (2. * q) @ basis.T
    rms = np.linalg.norm(delta) / SQRT_D
    return (delta * min(1., 2*d0/max(float(rms), 1e-20))).astype(np.float32), bool(rms > 2*d0)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("bank", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    fit(a.bank, a.out, a.workers)
