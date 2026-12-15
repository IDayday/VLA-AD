"""Scene-wise diagonal-metric preference feasibility in the registered physical box."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
import os
from pathlib import Path
import shutil
from time import monotonic
import uuid
import warnings

import numpy as np
from scipy import __version__ as scipy_version
from scipy.optimize import OptimizeWarning, linprog

from features_data import TASK
from features_pack import sha
from adaptive_metric_data import PROTOCOLS, box, coefficients, edges, load_design
from adaptive_metric_math import DIMS, RANGES, PROOF_TOL, ROUNDING_GUARD, closed_lower, original_upper


def linear(objective, **kwargs):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=OptimizeWarning, message="Unrecognized options detected.*")
        result = linprog(objective, method="highs", options={"threads": 1, "dual_feasibility_tolerance": 1e-8,
                                                             "primal_feasibility_tolerance": 1e-8}, **kwargs)
    if not result.success:
        raise ArithmeticError(result.message)
    return result


def repair_weights(w, counts, bounds):
    lo, hi = bounds
    w = np.clip(w, lo, hi).copy()
    remainder = 32. - counts @ w
    for g, c in enumerate(counts):
        move = max(lo - w[g], min(hi - w[g], remainder / c))
        w[g] += move
        remainder -= move * c
    if abs(remainder) > 2e-11:
        raise ValueError("Could not normalize the primal weights within their box")
    return np.clip(w, lo, hi)


def solve(points, left, right, mode, span):
    groups, bounds = DIMS[mode], RANGES[span]
    low, high = box()
    counts = np.bincount(groups)
    counts_dim = len(counts)
    if not len(left):
        result = {"status": "no_edges", "lp_slack": 0., "closed_lower": None, "replayed_upper": 0.,
                  "certified": False, "strictly_feasible": False, "weight_count": counts_dim}
        return result, {"witness_w": np.ones(counts_dim).tolist(), "witness_z": ((low + high) / 2).tolist(), "dual": None}
    h, m = coefficients(points, left, right)
    center, radius = (low + high) / 2, (high - low) / 2
    mapping = np.eye(counts_dim)[groups]
    # t = center*w + radius*u. This is a diagonal affine reparameterization
    # of the requested t-LP and gives well-scaled |u_d| <= w[g(d)] rows.
    inequalities = np.column_stack((-h * radius, (m - h * center) @ mapping, -np.ones(len(h))))
    positive = np.column_stack((np.eye(32), -mapping, np.zeros(32)))
    negative = np.column_stack((-np.eye(32), -mapping, np.zeros(32)))
    norm = np.r_[np.zeros(32), counts, 0.]
    if mode == "fixed":
        # Remove known weights and equivalent box rows to mirror the old numerical problem.
        sol = linear(np.r_[np.zeros(32), 1.], A_ub=inequalities[:, np.r_[0:32, 33]],
                     b_ub=-inequalities[:, 32], bounds=[(-1., 1.)] * 32 + [(None, None)])
        w = np.ones(1)
    else:
        sol = linear(np.r_[np.zeros(32 + counts_dim), 1.], A_ub=np.concatenate((inequalities, positive, negative)),
                     b_ub=np.zeros(len(h) + 64), A_eq=norm[None], b_eq=[32.],
                     bounds=[(None, None)] * 32 + [bounds] * counts_dim + [(None, None)])
        w = repair_weights(sol.x[32:-1], counts, bounds)
    z = np.clip(center + radius * sol.x[:32] / w[groups], low, high)
    upper = original_upper(points, left, right, w, z, groups, bounds, low, high)
    raw = -sol.ineqlin.marginals[:len(left)]
    if np.min(raw) < -1e-9 or raw.sum() < 1e-12:
        raise ArithmeticError("The slack optimum did not yield valid preference multipliers")
    lam = np.maximum(raw, 0)
    lam /= lam.sum()
    support = lam > 0
    lower, c, minimizing = closed_lower(points, left[support], right[support], lam[support], groups, bounds, low, high)
    if lower > upper + ROUNDING_GUARD or abs(lower - sol.fun) > 5e-6 or abs(upper - sol.fun) > 5e-6:
        raise ArithmeticError(f"Closed bounds and HiGHS disagree: {lower}, {sol.fun}, {upper}")
    certified = lower - ROUNDING_GUARD > PROOF_TOL
    feasible = upper + ROUNDING_GUARD < 0
    result = {"status": "certified_infeasible" if certified else "strictly_feasible" if feasible else "boundary_unresolved",
              "lp_slack": float(sol.fun), "closed_lower": lower, "replayed_upper": upper, "certified": certified,
              "strictly_feasible": feasible, "weight_count": counts_dim}
    proof = {"witness_w": w.tolist(), "witness_z": z.tolist(),
             "dual": {"preferred": left[support].tolist(), "other": right[support].tolist(), "lambda": lam[support].tolist(),
                      "group_c": c.tolist(), "greedy_w": minimizing.tolist()}}
    return result, proof


def aliases(extreme):
    ranges = ("half_double", "quarter_quad", "sixteenth_sixteen") if extreme else ("half_double", "quarter_quad")
    return [("fixed", "fixed"), *[(mode, span) for mode in ("group3", "diag32") for span in ranges]]


def analyze(payload):
    job, settings = payload
    if len(set(job["ids"])) != 64:
        raise ValueError("Original action menu contains duplicate IDs")
    records = []
    for size in job["sizes"]:
        p = job["points"][:size]
        for version in PROTOCOLS:
            vals = job["scores"][version][:size]
            left, right, degenerate = edges(p, vals)
            base = None
            families = {}
            for mode, span in settings:
                result, proof = solve(p, left, right, mode, span)
                if mode == "fixed":
                    count, slack, mark = job["old"][version, size]
                    if count != len(left) or abs(slack - result["lp_slack"]) > 5e-6:
                        raise ValueError("Fixed-metric solve does not reproduce the registered edge count or slack")
                    if mark != result["certified"] and abs(result["lp_slack"] - PROOF_TOL) > 5e-6:
                        raise ValueError("Fixed-metric certified classification did not reproduce")
                    result["legacy_slack"] = slack
                    result["legacy_certified"] = mark
                    base = result
                elif result["lp_slack"] > base["lp_slack"] + 5e-6:
                    raise ValueError("An adaptive family excludes the fixed w=1 solution")
                families[mode, span] = result["lp_slack"]
                record = {"row": job["row"], "token": job["token"], "session": job["session"], "pair_id": job["pair_id"],
                          "version": version, "K": size, "mode": mode, "range": span,
                          "edges": len(left), "degenerate_edges_removed": degenerate, **result}
                # Original menu IDs make the proof independently portable across row permutations.
                if proof["dual"] is not None:
                    ids = job["ids"][:size]
                    proof["dual"]["preferred_bank_ids"] = ids[proof["dual"]["preferred"]].tolist()
                    proof["dual"]["other_bank_ids"] = ids[proof["dual"]["other"]].tolist()
                records.append((record, proof))
            for span in {name for _, name in settings} - {"fixed"}:
                if families["diag32", span] > families["group3", span] + 5e-6:
                    raise ValueError("Free coordinate family must contain the grouped family")
            for mode in ("group3", "diag32"):
                curve = [families[m, r] for m, r in settings if m == mode]
                if np.any(np.diff(curve) > 5e-6):
                    raise ValueError("Relaxing weight ranges cannot worsen feasibility")
    return records


def clustered(numerator, denominator, sessions):
    labels, inverse = np.unique(sessions, return_inverse=True)
    a = np.bincount(inverse, weights=numerator)
    b = np.bincount(inverse, weights=denominator)
    rng = np.random.default_rng(270821)
    draws = rng.integers(len(labels), size=(2000, len(labels)))
    q = b[draws].sum(axis=1)
    p = a[draws].sum(axis=1)
    ok = q > 0
    return {"count": int(a.sum()), "denominator": int(b.sum()),
            "fraction": float(a.sum() / b.sum()) if b.sum() else None,
            "sessions": int(np.count_nonzero(b)), "ci95_resampled_sessions": np.quantile(p[ok] / q[ok], [.025, .975]).tolist()
            if ok.any() and np.count_nonzero(b) > 1 else None}


def summarize(records):
    groups, fixed = {}, {}
    for row in records:
        key = (row["version"], row["K"], row["mode"], row["range"])
        groups.setdefault(key, []).append(row)
        if row["mode"] == "fixed":
            fixed[row["version"], row["K"], row["row"]] = row
    output = {}
    for (version, size, mode, span), group in groups.items():
        sess = np.array([row["session"] for row in group])
        ones = np.ones(len(group), dtype=int)
        cert = np.array([row["certified"] for row in group])
        feas = np.array([row["strictly_feasible"] for row in group])
        unresolved = np.array([row["status"] == "boundary_unresolved" for row in group])
        no_edges = np.array([row["edges"] == 0 for row in group])
        fixed_cert = np.array([fixed[version, size, row["row"]]["legacy_certified"] for row in group])
        fields = {"scenes": len(group), "sessions": len(set(sess)), "average_edges": float(np.mean([r["edges"] for r in group])),
                  "no_preference_edges": int(no_edges.sum()), "certified_infeasible": clustered(cert, ones, sess),
                  "strictly_feasible": clustered(feas, ones, sess),
                  "boundary_unresolved": clustered(unresolved, ones, sess),
                  "rescued_among_original_fixed_certified": clustered(feas & fixed_cert, fixed_cert, sess),
                  "still_certified_among_original_fixed_certified": clustered(cert & fixed_cert, fixed_cert, sess),
                  "unresolved_among_original_fixed_certified": clustered(unresolved & fixed_cert, fixed_cert, sess),
                  "endpoint_slack_quantiles": np.quantile([r["lp_slack"] for r in group], [.1, .25, .5, .75, .9, .99]).tolist(),
                  "fixed_infeasibility_rate_change": clustered(cert.astype(int) - fixed_cert.astype(int), ones, sess)}
        if mode == "fixed":
            fields["legacy_certified_count"] = int(fixed_cert.sum())
            fields["legacy_certified_status_mismatches"] = int((cert != fixed_cert).sum())
            fields["legacy_max_abs_slack_delta"] = max(abs(r["lp_slack"] - r["legacy_slack"]) for r in group)
        output[f"{version}/K{size}/{mode}/{span}"] = fields
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit-pairs", type=int, choices=range(2, 17), metavar="[2..16]")
    parser.add_argument("--k32-scenes", type=int, default=256)
    parser.add_argument("--extreme", action="store_true")
    args = parser.parse_args()
    out = args.out.resolve()
    if (not out.is_relative_to(TASK / "runtime") or not out.name.startswith("adaptive_metric") or out.exists()
            or not 1 <= args.workers <= len(os.sched_getaffinity(0))
            or not 2 <= args.k32_scenes <= 2048 or args.k32_scenes % 2):
        raise ValueError("Invalid isolated output, CPU count, or K32 paired population")
    start = monotonic()
    jobs, design = load_design(args.limit_pairs, args.k32_scenes)
    settings = aliases(args.extreme)
    root = out.with_name(f".{out.name}-{uuid.uuid4().hex}")
    root.mkdir()
    rows = []
    try:
        with (root / "per-scene.jsonl").open("x") as res, gzip.open(root / "raw-certificates.jsonl.gz", "wt", compresslevel=3) as cert:
            pool = ProcessPoolExecutor(args.workers) if args.workers > 1 else None
            payloads = ((job, settings) for job in jobs)
            try:
                outputs = pool.map(analyze, payloads, chunksize=2) if pool else map(analyze, payloads)
                for step, records in enumerate(outputs, 1):
                    for row, proof in records:
                        rows.append(row)
                        fields = {name: row[name] for name in ("row", "token", "K", "version", "mode", "range")}
                        res.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
                        cert.write(json.dumps({**fields, **proof}, separators=(",", ":"), allow_nan=False) + "\n")
                    if step % 128 == 0:
                        print(f"Completed {step}/{len(jobs)} TRAIN scenes", flush=True)
            finally:
                if pool:
                    pool.shutdown()
        design.update(status="complete", engineering=args.limit_pairs is not None, limit_pairs=args.limit_pairs,
                      k32_requested=args.k32_scenes, extreme=args.extreme, solver=f"SciPy {scipy_version} HiGHS",
                      weight_ranges=RANGES, dimensions={key: value.tolist() for key, value in DIMS.items()},
                      proof_threshold=PROOF_TOL, rounding_guard=ROUNDING_GUARD, results=summarize(rows),
                      files={name: sha(root / name) for name in ("per-scene.jsonl", "raw-certificates.jsonl.gz")},
                      source_sha256={name: sha(TASK / "src" / name) for name in
                                     ("adaptive_metric.py", "adaptive_metric_data.py", "adaptive_metric_math.py")},
                      seconds=monotonic() - start)
        (root / "summary.json").write_text(json.dumps(design, indent=2, allow_nan=False) + "\n")
        root.rename(out)
    finally:
        if root.exists():
            shutil.rmtree(root)
    print(json.dumps({"scenes": len(jobs), "LPs": sum(row["edges"] > 0 for row in rows), "seconds": design["seconds"]}), flush=True)


if __name__ == "__main__":
    main()
