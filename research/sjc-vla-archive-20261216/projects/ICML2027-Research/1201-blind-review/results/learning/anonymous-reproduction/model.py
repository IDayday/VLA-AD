"""Portable fixed-capacity feature, querying and student routines."""
from collections import defaultdict
from itertools import zip_longest

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from acquisition_api import QuerySession, build_model
from hug_geometry import geometry_states

SEEDS = tuple(range(20261201, 20261217))
BUDGETS = (384, 768, 1536)
METHODS = ("exhaustive", "local_optimal", "joint_gbs", "spread_paid", "joint_paid_only")
FREE = -1
PAID = 1
INFERRED = 2
INITIAL = 3


def public_features(p):
    """One feature row per world and original slot. Metadata identifiers stay out."""
    path, disp = (np.asarray(p[k], dtype=float) for k in ("local_paths", "displacement"))
    aliases = np.asarray(p["aliases"], dtype=int)
    canon = p["canonical_slots"]
    alias_col = np.searchsorted(canon, aliases)
    eligible = np.asarray(p["eligible"], dtype=bool)
    states = geometry_states(path[canon], disp)
    m = build_model(states, eligible=eligible[canon], p_background=.5)
    s = m.start()
    prior = (s.marginal @ m.bits).T[:, alias_col]
    initial = np.where(s.unknown.T, -1, s.can1.T.astype(np.int8))[:, alias_col].astype(np.int8)
    pieces = []

    def repeat_candidate(x):
        pieces.append(np.broadcast_to(np.asarray(x)[None, :, :], (6, 10, x.shape[-1])))

    def repeat_world(x):
        pieces.append(np.broadcast_to(np.asarray(x)[:, None, :], (6, 10, x.shape[-1])))

    milestones = [4, 8, 12, 16]
    repeat_candidate(path[:, milestones].reshape(10, -1))
    segments = np.diff(path[:, :, :2], axis=1)
    speed = np.linalg.norm(segments, axis=-1) / .25
    repeat_candidate(np.column_stack((speed[:, [0, 3, 7, 11, 15]], speed.mean(axis=1),
                                      speed.min(axis=1), speed.max(axis=1), np.abs(path[:, :, 1]).max(axis=1),
                                      np.abs(path[:, :, 2]).max(axis=1), eligible)))
    repeat_candidate(np.broadcast_to(np.median(speed[:, :2], axis=0), (10, 2)))
    repeat_candidate(np.eye(10)[aliases])
    repeat_candidate(np.eye(3)[np.array([0, 0, 0, 0, 1, 1, 1, 1, 2, 2])[aliases]])
    repeat_world(disp[:, milestones])
    repeat_world((np.diff(disp, axis=1) / .25)[:, [0, 3, 7, 11, 15]])
    relative = path[None, :, :, 0] - disp[:, None, :]
    pieces.append(np.concatenate((relative[:, :, milestones], relative.max(axis=-1, keepdims=True), prior[:, :, None]), axis=-1))
    feat = np.concatenate(pieces, axis=-1)
    canon_mask = np.isin(np.arange(10), canon)
    return feat, initial, path[:, -1, 0], canon_mask, m


def run_queries(m, truth, policy):
    """Replay training responses. Every prefix exposes only its closure and purchases."""
    s = QuerySession(model=m, policy=policy)
    first = s.labels()
    snapshots, queries = [first], []
    while (xy := s.next_query()) is not None:
        s.observe(*xy, int(truth[xy]))
        snapshots.append(s.labels())
        queries.append(xy)
    if np.any(snapshots[-1] < 0):
        raise ValueError("Supported query session did not finish its table")
    return np.asarray(snapshots, dtype=np.int8), queries


def prepared_train(job):
    p, truth = job
    feat, initial, progress, mask, m = public_features(p)
    c = p["canonical_slots"]
    y = truth[:, c]
    traces = {name: run_queries(m, y, policy) for name, policy in [("local_optimal", "local_optimal"), ("joint_gbs", "gbs")]}
    z = initial[:, c]
    empty = (z < 0).T
    order = [(int(w), int(a)) for a, w in np.argwhere(empty)]
    consistent = bool((m.local[:, np.arange(len(c)), y.T @ (1 << np.arange(6))] > 0).all(axis=1).any())
    return {"feat": feat, "initial": initial, "progress": progress, "mask": mask,
            "traces": traces, "exhaustive": order, "consistent": consistent, "geometry_classes": len(m.weights)}


def prepared_test(p):
    return public_features(p)[:4]


def scene_order(recordings, seed):
    per = defaultdict(list)
    for i, label in enumerate(recordings):
        per[label].append(i)
    rng = np.random.default_rng(seed)
    # Order of first occurrence is preserved by anonymous recording codes.
    keys = list(per)
    rows = [rng.permutation(per[keys[i]]) for i in rng.permutation(len(keys))]
    return np.array([i for step in zip_longest(*rows) for i in step if i is not None])


def randomized_orders(prepared, seed):
    result = []
    rng = np.random.default_rng(seed + 1_000_000)
    for p in prepared:
        valid = np.asarray(p["exhaustive"], int).reshape(-1, 2)
        priority = rng.permutation(len(valid))
        avail = np.ones(len(valid), bool)
        worlds = np.zeros(6, int)
        acts = np.zeros(p["mask"].sum(), int)
        order = []
        for _ in range(len(valid)):
            loss = worlds[valid[:, 0]] + acts[valid[:, 1]]
            i = np.lexsort((priority, loss, ~avail))[0]
            w, a = valid[i]
            avail[i] = False
            worlds[w] += 1
            acts[a] += 1
            order.append((w, a))
        result.append(order)
    return result


def labels_at(prepared, truth, order, method, budget, alternatives=None):
    n = len(prepared)
    labels = np.stack([np.where(p["mask"][None, :], p["initial"], FREE) for p in prepared]).astype(np.int8)
    origins = np.where(labels >= 0, INITIAL, 0).astype(np.int8)
    if method == "zero_paid":
        return labels, origins
    if method == "full_supervision":
        purchased = (labels < 0) & np.stack([p["mask"] for p in prepared])[:, None, :]
        labels[purchased], origins[purchased] = truth[purchased], PAID
        return labels, origins
    if method == "spread_paid":
        depth = max(map(len, alternatives))
        cells = [(i, alternatives[i][j]) for j in range(depth) for i in order if j < len(alternatives[i])][:budget]
        for i, (w, col) in cells:
            a = np.flatnonzero(prepared[i]["mask"])[col]
            labels[i, w, a], origins[i, w, a] = truth[i, w, a], PAID
        paid = len(cells)
    else:
        paid = 0
        for i in order:
            if paid == budget:
                break
            d = prepared[i]
            if method == "exhaustive":
                snapshots, seq = None, d["exhaustive"]
            else:
                source = "joint_gbs" if method == "joint_paid_only" else method
                snapshots, seq = d["traces"][source]
            take = min(budget - paid, len(seq))
            picked = np.flatnonzero(d["mask"])
            if snapshots is not None and method != "joint_paid_only":
                new = (snapshots[take] >= 0) & (snapshots[0] < 0)
                w, a = np.nonzero(new)
                # Initial free certificates are defined once by the joint prior.
                w, a = w[origins[i, w, picked[a]] == 0], a[origins[i, w, picked[a]] == 0]
                labels[i, w, picked[a]], origins[i, w, picked[a]] = snapshots[take, w, a], INFERRED
                if np.any((snapshots[0] >= 0) != (d["initial"][:, picked] >= 0)):
                    raise ValueError("The prior logical certificates differ by policy")
            for w, a in seq[:take]:
                labels[i, w, picked[a]], origins[i, w, picked[a]] = truth[i, w, picked[a]], PAID
            paid += take
    if not (paid == budget == (origins == PAID).sum() and len(labels) == n):
        raise ValueError(f"Paid quota was not reached: {method} {budget} {paid}")
    return labels, origins


def standardization(feat, mask):
    rows = feat[np.broadcast_to(mask[:, None, :], feat.shape[:3])]
    spread = rows.std(axis=0)
    return rows.mean(axis=0), np.where(spread > 1e-8, spread, 1.)


def predict_student(x, labels, test_x, initial, progress, canonical):
    observed = labels >= 0
    x, y = x[observed], labels[observed].astype(float)
    if not len(y) or y.min() == y.max():
        # Degenerate logistic intercept: symmetric half-count per class, no slopes.
        risk = np.full(initial.shape, (y.sum() + .5) / (len(y) + 1))
    else:
        def loss(theta):
            z = theta[0] + x @ theta[1:]
            err = expit(z) - y
            return (np.sum(np.logaddexp(0, z) - y * z) + np.dot(theta[1:], theta[1:]) / 2,
                    np.r_[err.sum(), x.T @ err + theta[1:]])

        fit = minimize(loss, np.zeros(x.shape[1] + 1), jac=True, method="L-BFGS-B",
                       options={"gtol": 1e-7, "ftol": 1e-11, "maxiter": 500})
        if not fit.success:
            raise RuntimeError(f"Student optimizer failed: {fit.message}")
        risk = expit(fit.x[0] + test_x @ fit.x[1:])
    risk = np.where(initial >= 0, initial, risk)
    return rank_slots(risk, progress, canonical), risk


def rank_slots(risk, progress, allowed):
    mean = np.where(allowed, risk.mean(axis=1), np.inf)
    return np.lexsort((np.broadcast_to(np.arange(10), progress.shape), -progress, mean), axis=1)[:, 0]


def progress_sets(progress, canonical):
    """Use the 80% threshold and keep the fastest public option as an explicit empty-set fallback."""
    threshold = .8 * np.maximum(progress.max(axis=1, keepdims=True), 0.)
    feasible = canonical & (progress >= threshold)
    effective = feasible.copy()
    empty = ~feasible.any(axis=1)
    effective[empty] = canonical[empty] & (progress[empty] == progress[empty].max(axis=1, keepdims=True))
    return feasible, effective


def stats(labels, origins, truth, mask):
    possible = int(np.count_nonzero(mask) * truth.shape[1])
    affected = (origins == PAID).any(axis=(1, 2))
    complete = (np.sum(origins > 0, axis=(1, 2)) == mask.sum(axis=1) * truth.shape[1])
    return {"possible_canonical_cells": possible, "paid": int((origins == PAID).sum()),
            "inferred": int((origins == INFERRED).sum()), "initial": int((origins == INITIAL).sum()),
            "available": int((origins > 0).sum()), "anchors_with_paid": int(affected.sum()),
            "anchors_complete": int(complete.sum()), "partial_anchors_with_paid": int((affected & ~complete).sum()),
            "anchors_new_entailment": int((origins == INFERRED).any(axis=(1, 2)).sum()),
            "any_errors": int(((origins > 0) & (labels != truth)).sum()),
            "inferred_errors": int(((origins == INFERRED) & (labels != truth)).sum()),
            "initial_errors": int(((origins == INITIAL) & (labels != truth)).sum()),
            "false_safe": int(((origins > 0) & (labels == 0) & (truth == 1)).sum())}
