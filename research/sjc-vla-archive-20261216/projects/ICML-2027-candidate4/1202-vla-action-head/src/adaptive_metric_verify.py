"""Replay raw preference and primal witnesses without running the HiGHS solver."""
import argparse
import gzip
import json
from pathlib import Path
from time import monotonic

import numpy as np

from features_pack import sha
from adaptive_metric_data import PROTOCOLS, box, edges, load_design
from adaptive_metric_math import DIMS, RANGES, PROOF_TOL, ROUNDING_GUARD, closed_lower, original_upper


def replay(root):
    meta = json.loads((root / "summary.json").read_text())
    for name, digest in meta["files"].items():
        if sha(root / name) != digest:
            raise ValueError(f"Proof file changed: {name}")
    for name, digest in meta["source_sha256"].items():
        if sha(Path(__file__).parent / name) != digest:
            raise ValueError(f"Frozen proof source changed: {name}")
    jobs, recon = load_design(meta["limit_pairs"], meta["k32_requested"])
    if recon["sources_sha256"] != meta["sources_sha256"]:
        raise ValueError("Source evidence has changed since solving")
    source = {job["row"]: job for job in jobs}
    variants = {(mode, span) for mode in ("group3", "diag32") for span in RANGES
                if span != "fixed" and (meta["extreme"] or span != "sixteenth_sixteen")} | {("fixed", "fixed")}
    expected = {(job["row"], k, v, m, s) for job in jobs for k in job["sizes"]
                for v in PROTOCOLS for m, s in variants}
    lows, highs = box()
    visited, checks = set(), {}
    max_delta = [0., 0.]
    with (root / "per-scene.jsonl").open() as rows, gzip.open(root / "raw-certificates.jsonl.gz", "rt") as raw:
        for row_line, proof_line in zip(rows, raw, strict=True):
            row, proof = json.loads(row_line), json.loads(proof_line)
            keys = ("row", "K", "version", "mode", "range")
            ident = tuple(row[key] for key in keys)
            if ident not in expected or ident in visited or any(row[key] != proof[key] for key in (*keys, "token")):
                raise ValueError("Unexpected duplicate or reordered raw certificate")
            visited.add(ident)
            job = source[row["row"]]
            if any(job[key] != row[key] for key in ("token", "session", "pair_id")):
                raise ValueError("Recorded token, pair or session is not valid")
            k = row["K"]
            mode, span = row["mode"], row["range"]
            groups, bounds = DIMS[mode], RANGES[span]
            points = job["points"][:k]
            left, right, degenerate = edges(points, job["scores"][row["version"]][:k])
            if row["edges"] != len(left) or row["degenerate_edges_removed"] != degenerate:
                raise ValueError("Archived statistical row differs from source actions")
            upper = original_upper(points, left, right, proof["witness_w"], proof["witness_z"], groups, bounds, lows, highs)
            if len(left):
                dual = proof["dual"]
                a, b = np.asarray(dual["preferred"]), np.asarray(dual["other"])
                ids = job["ids"][:k]
                support = list(zip(a.tolist(), b.tolist(), strict=True))
                if (not set(support).issubset(set(zip(left.tolist(), right.tolist(), strict=True)))
                        or len(set(support)) != len(support) or not np.array_equal(ids[a], dual["preferred_bank_ids"])
                        or not np.array_equal(ids[b], dual["other_bank_ids"])):
                    raise ValueError("Raw proof uses an unregistered signed action pair")
                lower, c, w = closed_lower(points, a, b, dual["lambda"], groups, bounds, lows, highs)
                if (np.max(abs(c - dual["group_c"])) > 1e-11 or np.max(abs(w - dual["greedy_w"])) > 1e-11
                        or lower > upper + ROUNDING_GUARD):
                    raise ValueError("Independent grouped greedy bound failed")
                max_delta[0] = max(max_delta[0], abs(lower - row["closed_lower"]))
                cert, feas = lower - ROUNDING_GUARD > PROOF_TOL, upper + ROUNDING_GUARD < 0
                status = "certified_infeasible" if cert else "strictly_feasible" if feas else "boundary_unresolved"
            else:
                cert, feas = False, False
                status = "no_edges"
                if proof["dual"] is not None:
                    raise ValueError("A scene without edges cannot have preference multipliers")
            max_delta[1] = max(max_delta[1], abs(upper - row["replayed_upper"]))
            if status != row["status"] or cert != row["certified"] or feas != row["strictly_feasible"]:
                raise ValueError("The claims are not reconstructible without the optimization solver")
            for bundle in (["all"], [f"{row['version']}/K{k}/{mode}/{span}"]):
                count = checks.setdefault(bundle[0], {})
                count[status] = count.get(status, 0) + 1
    if expected != visited or max(max_delta) > 1e-10:
        raise ValueError("Raw witness set incomplete or its arithmetic disagrees")
    return {"status": "PASS_INDEPENDENT_LEGACY_PHI_NATIVE_CERTIFICATE_REPLAY", "rows": len(visited),
            "lower_max_abs_delta": max_delta[0], "upper_max_abs_delta": max_delta[1], "verified_counts": checks,
            "summary_sha256": sha(root / "summary.json"), "solver_called": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    start = monotonic()
    result = replay(args.root.resolve())
    result["elapsed_s"] = monotonic() - start
    path = args.root / "verified.json"
    if path.exists():
        previous = json.loads(path.read_text())
        previous.pop("elapsed_s", None)
        if previous != {k: v for k, v in result.items() if k != "elapsed_s"}:
            raise ValueError("Verified receipt already exists with different evidence")
    else:
        with path.open("x") as handle:
            handle.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "verified_counts"}), flush=True)


if __name__ == "__main__":
    main()
