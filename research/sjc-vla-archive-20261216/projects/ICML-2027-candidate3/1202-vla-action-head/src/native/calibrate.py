"""Recover the DriveSuprim dense EP denominator using NAVTRAIN-only native anchors."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
from io import StringIO
import json
import multiprocessing
from pathlib import Path
from time import monotonic

import score
from banks import StaticBank
from reference import audit
import numpy as np


def initialize(runtime_dir):
    global bank
    score.initialize("v2.2", "TRAIN", 0.1, runtime_dir)
    bank = StaticBank()


def select(q, count):
    eligible = np.flatnonzero((q >= 0.10) & (q <= 0.90))
    if len(eligible) < count:
        eligible = np.flatnonzero((q > 0) & (q < 1))
    ordered = eligible[np.argsort(q[eligible], kind="stable")]
    if len(ordered) <= count:
        return ordered
    return ordered[np.round(np.linspace(0, len(ordered) - 1, count)).astype(int)]


def inspect(job):
    token, cache_path, count, check, tolerance = job
    source = bank.root / "train" / f"{token}.npz"
    with np.load(source, allow_pickle=False) as file:
        q = file["ego_progress"].astype(np.float64)
        donor_gates = np.prod([file[name] for name in ("no_at_fault_collisions", "drivable_area_compliance",
                                                       "driving_direction_compliance", "traffic_light_compliance")], axis=0)
    if q.shape != (len(bank.vocabulary),) or not np.isfinite(q).all() or (q < 0).any() or (q > 1).any():
        raise ValueError(f"Invalid dense progress at {token}")
    anchor_ids = select(q, count)
    held = np.empty(0, dtype=int)
    if check:
        q_held = q.copy()
        q_held[anchor_ids] = -1
        fractional = select(q_held, 3)
        # Include low/zero and high/one omitted candidates even if the row is saturated.
        available = np.flatnonzero(q_held >= 0)
        bounds = available[[q_held[available].argmin(), q_held[available].argmax()]]
        held = np.unique(np.concatenate([fractional, bounds]))
    ids = np.concatenate([held, anchor_ids])
    if not len(ids):
        ids = np.array([0])
    cache = score.load_cache(cache_path)
    if cache.log_name != cache_path.parts[-4]:
        raise ValueError(f"Wrong cache log for {token}")
    cache_token = getattr(cache, "token", None)
    if cache_token is not None and cache_token != token:
        raise ValueError(f"Wrong cache token for {token}")
    rows = audit(cache, bank.vocabulary[ids], "v2.2", score.sampling, score.trajectory_sampling,
                 score.simulator, score.scorer, score.traffic, len(held))
    r = rows[0]["reference_masked_progress_m"]
    threshold = rows[0]["progress_threshold_m"]
    human_override = rows[0]["ego_progress_human_override"]
    anchor_rows = rows[len(held):len(held) + len(anchor_ids)]
    anchor_raw = np.array([row["candidate_raw_progress_m"] for row in anchor_rows])
    anchor_gates = np.array([row["candidate_raw_gate"] for row in anchor_rows])
    ratios = anchor_raw * anchor_gates / q[anchor_ids]
    z = float(np.median(ratios)) if len(ratios) else None
    dispersion = float(np.max(np.abs(ratios / z - 1))) if z and len(ratios) > 1 else None
    reference_ratio_error = float(np.max(np.abs(ratios / r - 1))) if r > 0 and len(ratios) else None
    dense_case = "all_one" if np.all(q == 1) else "all_zero" if np.all(q == 0) else "mixed"
    if human_override:
        status = "human_override" if dense_case == "all_one" else "inconsistent_human_override"
    elif r <= threshold:
        status = "reference_at_or_below_threshold"
    elif dense_case != "mixed":
        status = dense_case
    elif any(q[i] == 0 and row["candidate_masked_progress_m"] > tolerance for i, row in zip(held, rows)):
        status = "inconsistent_zero"
    elif len(ratios) < 2:
        status = "insufficient_anchors"
    elif reference_ratio_error <= tolerance:
        status = "matches_masked_two_way"
    elif z < r * (1 - tolerance) or dispersion is None or dispersion > tolerance:
        status = "inconsistent_denominator"
    else:
        status = "consistent_pool_denominator_only"
    held_rows = rows[:len(held)]
    if status in ("reference_at_or_below_threshold", "human_override"):
        estimated = np.ones(len(held))
    elif status in ("matches_masked_two_way", "consistent_pool_denominator_only"):
        gates = np.array([row["candidate_raw_gate"] for row in held_rows])
        estimated = np.full(len(held), np.nan)
        scale = 1 if status == "matches_masked_two_way" else z / r
        np.divide(q[held] * scale, gates, out=estimated, where=gates > 0)
        estimated = np.minimum(1, estimated)
    else:
        estimated = None
    available = np.isfinite(estimated) if estimated is not None else np.zeros(len(held), dtype=bool)
    observed = np.array([row["independent_progress"] for row in held_rows])
    error = float(np.max(np.abs(estimated[available] - observed[available]))) if available.any() else None
    error_8 = None
    evidence = []
    if len(held):
        from navsim.common.dataclasses import Trajectory
        from navsim.evaluate.pdm_score import pdm_score
        from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

        at_8 = TrajectorySampling(num_poses=8, interval_length=0.5)
        for i, (candidate, row40) in enumerate(zip(held, held_rows, strict=True)):
            plan8 = Trajectory(bank.vocabulary[candidate, 4::5].astype(np.float64), at_8)
            result, _ = pdm_score(cache, plan8, score.sampling, score.simulator, score.scorer, score.traffic)
            donor_ep = None
            if status in ("reference_at_or_below_threshold", "human_override"):
                donor_ep = 1.0
            elif donor_gates[candidate] > 0:
                donor_ep = float(min(1, q[candidate] / donor_gates[candidate]))
            evidence.append({"candidate_id": int(candidate), "dense_progress": q[candidate],
                             "native_40": row40["independent_progress"], "native_8": float(result.at[0, "ego_progress"]),
                             "raw_gate_40": row40["candidate_raw_gate"],
                             "filtered_gate_40": row40["candidate_filtered_gate"],
                             "donor_filtered_gate": float(donor_gates[candidate]), "estimated_from_donor_gate": donor_ep,
                             "estimated_40": float(estimated[i]) if available[i] else None})
        error_8 = max(abs(row["native_8"] - row["native_40"]) for row in evidence)
    if error is not None and error > tolerance:
        status = "inconsistent_held_out"
    return dict(token=token, status=status, dense_case=dense_case, reference_raw_m=rows[0]["reference_raw_progress_m"],
                reference_gate=rows[0]["reference_raw_gate"], reference_masked_m=r, threshold_m=threshold,
                human_override=human_override, human_gate_overrides=rows[0]["human_gate_overrides"],
                dense_denominator_m=z, relative_dispersion=dispersion, relative_error_to_reference=reference_ratio_error,
                anchor_ids=anchor_ids.tolist(), anchor_dense=q[anchor_ids].tolist(), anchor_raw_m=anchor_raw.tolist(),
                anchor_raw_gates=anchor_gates.tolist(),
                anchor_donor_gates=donor_gates[anchor_ids].tolist(),
                anchor_denominators_m=ratios.tolist(), max_held_error_40=error, max_40_to_8_error=error_8, held=evidence)


def main(args):
    if (not 0 <= args.shard < args.shards or args.anchors < 2 or args.workers < 1
            or args.audit_tokens < 0 or args.limit < 0 or args.relative_tolerance <= 0):
        raise ValueError("Invalid workers, shards, anchors, or tolerance")
    if not args.output.resolve().is_relative_to(score.TASK / "evidence/native"):
        raise ValueError("Write calibration under task-local evidence/native")
    cases, _, manifest = score.population(args.split, "v2.2", args.cache_root)
    tokens = sorted(cases)
    if args.token_list is not None:
        tokens = args.token_list.read_text().split()
        if not tokens or len(tokens) != len(set(tokens)) or set(tokens) - cases.keys():
            raise ValueError("Token list must be unique, nonempty and contained in its NAVTRAIN partition")
    if args.limit:
        tokens = tokens[:args.limit]
    tokens = tokens[args.shard::args.shards]
    if not tokens:
        raise ValueError("Empty calibration shard")
    jobs = [(token, cases[token][1], args.anchors, i < args.audit_tokens, args.relative_tolerance)
            for i, token in enumerate(tokens)]
    started = monotonic()
    runtime = score.TASK / "cache/native/runtime"
    if args.workers == 1:
        initialize(runtime)
        rows = list(map(inspect, jobs))
    else:
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn"),
                                 initializer=initialize, initargs=(runtime,)) as pool:
            rows = []
            for i, row in enumerate(pool.map(inspect, jobs, chunksize=8), 1):
                rows.append(row)
                if i % 100 == 0:
                    print(f"{i}/{len(tokens)} scenarios calibrated", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    prefix = f"calibration-{args.split.lower()}-{args.shard:04d}"
    csv_text = StringIO()
    fields = [name for name in rows[0] if name != "held"]
    writer = csv.DictWriter(csv_text, fieldnames=fields)
    writer.writeheader()
    for row in rows:
        writer.writerow({name: json.dumps(row[name]) if isinstance(row[name], list) else row[name] for name in fields})
    score.atomic(args.output / f"{prefix}.csv", csv_text.getvalue().encode())
    score.dump(args.output / f"{prefix}.json", {
        "split": args.split, "shard": args.shard, "shards": args.shards, "tokens": len(tokens),
        "anchors": args.anchors, "relative_tolerance": args.relative_tolerance, "limit": args.limit,
        "tokens_sha256": score.sha256(("\n".join(tokens) + "\n").encode()).hexdigest(),
        "status": dict(Counter(row["status"] for row in rows)), "audits": [row for row in rows if row["held"]],
        "manifest_sha256": score.digest(manifest), "elapsed_seconds": monotonic() - started,
        "cache_root": str(args.cache_root) if args.cache_root else str(score.V2 / "metric_cache_v2"),
        "source_sha256": {name: score.digest(Path(__file__).with_name(name))
                          for name in ("calibrate.py", "reference.py", "score.py", "banks.py")},
        "csv_sha256": score.digest(args.output / f"{prefix}.csv"),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("TRAIN", "TUNE"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--token-list", type=Path)
    parser.add_argument("--anchors", type=int, default=4)
    parser.add_argument("--audit-tokens", type=int, default=0)
    parser.add_argument("--relative-tolerance", type=float, default=0.01)
    parser.add_argument("--cache-root", type=Path)
    main(parser.parse_args())
