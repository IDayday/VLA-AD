"""Evaluate native 10 Hz arc-length factorization under the official 2 Hz NAVSIM interface."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
import gzip
import io
import json
import multiprocessing
import os
from pathlib import Path
import pickle
import sys
from time import monotonic

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "src/projection")]
import score_main as projection
from inputs_v1 import BINDING, SEEDS, digest, file_bytes, finite_plan, read_json, retry

ARMS = ("aa", "bb", "dense_ab", "dense_ba")
COLS = ("len_a_4s", "len_b_4s", "len_a_5s", "len_b_5s", "ab_supported", "ba_supported")
SAMPLES = np.arange(4, 40, 5)


def arclength(plan):
    path = np.vstack((np.zeros((1, 3)), plan))
    return path, np.r_[0., np.cumsum(np.linalg.norm(np.diff(path[:, :2], axis=0), axis=1))]


def crossed(geometry, geom_arc, travel):
    keep = np.r_[True, np.diff(geom_arc) > 1e-10]
    length = geom_arc[keep]
    last = int(np.flatnonzero(keep)[-1])
    positions = np.column_stack([np.interp(travel, length, geometry[keep, i]) for i in range(2)])
    yaw = np.interp(travel, length, np.unwrap(geometry[:, 2])[keep])
    tangent = geometry[last, :2] - geometry[last-1, :2] if last else np.array([1., 0.])
    tangent = tangent / np.linalg.norm(tangent)
    positions += np.maximum(0., travel - length[-1])[:, None] * tangent
    return np.column_stack((positions, np.arctan2(np.sin(yaw), np.cos(yaw))))


def new_paths(a, b):
    geo_a, arc_a = arclength(a)
    geo_b, arc_b = arclength(b)
    # Travel schedules come from native 10 Hz chord increments. Keep only NAVSIM's 2 Hz output times.
    time_a, time_b = arc_a[SAMPLES + 1], arc_b[SAMPLES + 1]
    variants = {"aa": a[SAMPLES], "bb": b[SAMPLES], "dense_ab": crossed(geo_a, arc_a, time_b),
                "dense_ba": crossed(geo_b, arc_b, time_a)}
    support = dict(zip(COLS, (float(arc_a[40]), float(arc_b[40]), float(arc_a[-1]), float(arc_b[-1]),
                              bool(arc_b[40] <= arc_a[-1] + 1e-8), bool(arc_a[40] <= arc_b[-1] + 1e-8)), strict=True))
    return variants, support


def native_group(group, seed):
    binary = file_bytes(group["qwen_path"])
    if digest(binary) != group["qwen_sha256"]:
        raise ValueError(f"Committed trajectory archive changed in {group['qwen_path']}")
    members = {row["query"]: row for row in group["rows"]}
    by_query = {}
    for line in gzip.decompress(binary).splitlines():
        row = json.loads(line)
        query, head = row["query"], row["model"]
        if query not in members or row["seed"] != seed:
            continue
        entry = members[query]
        plan = finite_plan(row["native_trajectory"], 50)
        if ((row["source_hz"], row["submitted_hz"], row["token"], row["log_name"], row["action_seed"]) !=
                (10, 2, entry["token"], entry["log_name"], seed) or
                not np.array_equal(plan[SAMPLES], finite_plan(row["submitted_trajectory"]))):
            raise ValueError(f"Trajectory or identity changed for {query}/{head}")
        heads = by_query.setdefault(query, {})
        if head in heads:
            raise ValueError(f"Duplicate plan for {query}/{head}")
        heads[head] = plan, row["processed_input_sha256"], row["expert_noise_sha256"]
    for query, entry in members.items():
        (a, ia, na), (b, ib, nb) = [by_query[query][x] for x in ("il", "rl")]
        if (ia, na) != (ib, nb):
            raise ValueError(f"Native geometry factors need matched vision and noise for {query}")
        yield entry, a, b


def score_group(group, output, version, seed, run_hash):
    path = output / "raw" / (group["id"] + ".pkl.gz")
    receipt_path = output / "raw" / (group["id"] + ".json")
    identity = {"protocol_sha256": run_hash, "tokens": [r["token"] for r in group["rows"]],
                "trajectory_sha256": group["qwen_sha256"]}
    if receipt_path.exists():
        mark = read_json(receipt_path)
        if mark["identity"] != identity or mark["sha256"] != digest(file_bytes(path)):
            raise ValueError(f"Dense-score checkpoint changed at {receipt_path}")
        return mark
    data = []
    for case, a, b in native_group(group, seed):
        paths, coverage = new_paths(a, b)
        request = {"token": case["token"], "model": "qwen_dense", "candidate_count": 1,
                   "plans": [finite_plan(paths[arm]) for arm in ARMS], "seeds": range(len(ARMS))}
        if version == 1:
            records = retry(lambda: projection.v1.score_case(1, dict(case, metric_cache=case["cache_v1"]), request,
                                                             projection.v1.settings))
        else:
            records = retry(lambda: projection.v2.score_case(2, case, request, projection.v2.settings))
        data.extend(dict(row, cell=arm, log_id=case["log_name"], query=case["query"], seed=seed,
                         **coverage, plan=paths[arm]) for arm, row in zip(ARMS, records, strict=True))
    payload = gzip.compress(pickle.dumps(data, protocol=5), compresslevel=1, mtime=0)
    marker = dict(identity=identity, sha256=digest(payload))
    projection.v1.atomic_bytes(path, payload)
    projection.v1.atomic_bytes(receipt_path, projection.v1.encode(marker))
    return marker


def coarse_scores(version, seed):
    columns = {"ab": "coarse_ab", "ba": "coarse_ba", "ext_ab": "coarse_ext_ab", "ext_ba": "coarse_ext_ba"}
    if version == 1:
        path = ROOT / "results" / f"dlc-qwen-test-{seed}"
        if read_json(path / "acceptance.json")["status"] != "accepted":
            raise ValueError("Main coarse v1 result must have passed acceptance")
        results = []
        for file in sorted((path / "scores").glob("*.jsonl")):
            for line in file_bytes(file).splitlines():
                row = json.loads(line)
                results.append({"token": row["token"], **{name: row["scores"][arm]["score"] for arm, name in columns.items()}})
        return pd.DataFrame(results).set_index("token").sort_index()
    path = ROOT / "results/v2" / f"dlc-qwen-test-{seed}"
    if read_json(path / "acceptance.json")["status"] != "accepted":
        raise ValueError("Main coarse v2 result must have passed acceptance")
    return pd.DataFrame({name: pd.read_csv(io.BytesIO(file_bytes(path / f"{arm}.csv.gz")), compression="gzip",
                                           dtype={"token": str}).set_index("token").score for arm, name in columns.items()}).sort_index()


def aggregate(output, receipts, tokens, version, split, seed):
    raw = []
    for ident, receipt in receipts.items():
        payload = file_bytes(output / "raw" / (ident + ".pkl.gz"))
        if digest(payload) != receipt["sha256"]:
            raise ValueError(f"Dense-score checkpoint mutated in {ident}")
        raw.extend(pickle.loads(gzip.decompress(payload)))
    frame = pd.DataFrame.from_records(raw)
    if len(frame) != len(tokens) * len(ARMS) or frame.duplicated(["cell", "token"]).any():
        raise ValueError("Dense-score panel is not paired")
    if version == 1:
        fields = projection.v1.METRICS[1:]
    else:
        from aggregate import V2_FIELDS, reduce_seed
        fields = V2_FIELDS
    scores, parity, details = {}, {}, {}
    for arm, rows in frame.groupby("cell", sort=False):
        if set(rows.token) != tokens:
            raise ValueError(f"Dense-score panel missing tokens for {arm}")
        if version == 1:
            result = rows.copy()
        else:
            result, details[arm] = reduce_seed(rows.copy(), 2, None)
        if arm in ("aa", "bb"):
            parity[arm] = projection.parity(result, version, split, "il" if arm == "aa" else "rl", seed, fields)
        selected = result.set_index("token").sort_index()
        columns = ["log_id", *COLS, "score", *fields]
        if version == 2:
            columns.extend(("start_time", "pdm_score"))
        csv = selected[columns].to_csv().encode()
        projection.v1.atomic_bytes(output / (arm + ".csv.gz"), gzip.compress(csv, compresslevel=3, mtime=0))
        scores[arm] = selected.score
    meta = frame[frame.cell == "aa"].set_index("token").sort_index()
    sessions = meta.log_id.str.replace(r"_\d+_\d+$", "", regex=True)
    values = pd.DataFrame(scores)
    values["geometry"] = (values.dense_ba - values.aa + values.bb - values.dense_ab) / 2
    values["timing"] = (values.dense_ab - values.aa + values.bb - values.dense_ba) / 2
    values["interaction"] = values.bb - values.dense_ba - values.dense_ab + values.aa
    if split == "TEST":
        coarse = coarse_scores(version, seed)
        if not values.index.equals(coarse.index):
            raise ValueError("Coarse and dense cohorts differ")
        values = pd.concat((values, coarse), axis=1)
        for side in ("ab", "ba"):
            for baseline in ("coarse_", "coarse_ext_"):
                values[f"dense_{side}_minus_{baseline}{side}"] = values[f"dense_{side}"] - values[baseline + side]
        baseline_geom = (values.coarse_ext_ba - values.aa + values.bb - values.coarse_ext_ab) / 2
        baseline_time = (values.coarse_ext_ab - values.aa + values.bb - values.coarse_ext_ba) / 2
        values["geometry_minus_coarse_ext"] = values.geometry - baseline_geom
        values["timing_minus_coarse_ext"] = values.timing - baseline_time
    has_support = meta.ab_supported & meta.ba_supported
    lengths = {name: {"median": float(meta[name].median()), "p90": float(meta[name].quantile(.9))} for name in COLS[:4]}
    return {"max_baseline_delta": parity, "full_v2_summary": details, "acquisition_sessions": int(sessions.nunique()),
            "support": {"ab": int(meta.ab_supported.sum()), "ba": int(meta.ba_supported.sum()), "both": int(has_support.sum())},
            "lengths_m": lengths, "paired_session_bootstrap_0_1": projection.paired_summary(values, sessions),
            "joint_support_bootstrap_0_1": projection.paired_summary(values[has_support], sessions[has_support]) if has_support.any() else {}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True, type=int, choices=(1, 2))
    parser.add_argument("--split", required=True, choices=("TEST", "TUNE"))
    parser.add_argument("--seed", type=int, choices=SEEDS, default=20261122)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(ROOT / "results") or not 1 <= args.workers <= len(os.sched_getaffinity(0)):
        parser.error("Use task-local results and an assigned CPU budget")
    if args.smoke and args.split != "TUNE":
        parser.error("Smoke selection uses adjacent TUNE frames")
    started = monotonic()
    for name in ("raw", "cache"):
        (output / name).mkdir(exist_ok=True, parents=True)
    cache = output / "cache"
    os.environ.update(XDG_CACHE_HOME=str(cache), NUMBA_CACHE_DIR=str(cache / "numba"),
                      MPLCONFIGDIR=str(cache / "matplotlib"), TMPDIR=str(cache))
    selected = read_json(BINDING)[args.split]
    if len(selected) != projection.v2.COUNTS[args.split]:
        raise ValueError("Frozen NAVSIM population changed")
    if args.smoke:
        tokens = projection.v2.smoke_selection(args.split)
        selected = [row for row in selected if row["token"] in tokens]
    else:
        tokens = {row["token"] for row in selected}
    groups = projection.prediction_groups(args.split, selected)
    files = (Path(__file__), BINDING, ROOT / "src/projection/score_main.py", ROOT / "src/inputs_v1.py",
             ROOT / "src/score_v1.py", ROOT / "src/v2/score.py")
    protocol = {"split": args.split, "version": args.version, "seed": args.seed, "cells": ARMS,
                "geometry_horizon_s": 5.0, "donor_horizon_s": 4.0, "native_hz": 10, "official_hz": 2,
                "files_sha256": {str(p): digest(file_bytes(p)) for p in files},
                "tokens_sha256": digest(projection.v1.encode(sorted(tokens))),
                "source_shards": {g["id"]: g["qwen_sha256"] for g in groups}}
    payload = projection.v1.encode(protocol)
    run_hash = digest(payload)
    with (output / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = output / "protocol.json"
        if path.exists() and file_bytes(path) != payload:
            raise ValueError("Existing results use a different dense-score protocol")
        if not path.exists():
            projection.v1.atomic_bytes(path, payload)
        if args.version == 1:
            projection.v1.init_worker(cache)
        else:
            projection.v2.initialize(args.split, cache)
        count, receipts, next_report = 0, {}, 0.0
        report = projection.v1.make_progress()
        report(0, len(tokens))
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("fork")) as pool:
            work = {pool.submit(score_group, group, output, args.version, args.seed, run_hash): group["id"] for group in groups}
            for job in as_completed(work):
                receipt = job.result()
                receipts[work[job]] = receipt
                count += len(receipt["identity"]["tokens"])
                elapsed = monotonic() - started
                if elapsed >= next_report or count == len(tokens):
                    report(count, len(tokens))
                    print(f"Cohort {count}/{len(tokens)}, {elapsed:.1f}s", flush=True)
                    next_report = elapsed + 10.0
        if count != len(tokens):
            raise ValueError("Incomplete native geometry comparator coverage")
        result = aggregate(output, receipts, tokens, args.version, args.split, args.seed)
        result.update(scenes=count, status="accepted", seconds=monotonic() - started, protocol_sha256=run_hash)
        projection.v1.atomic_bytes(output / "acceptance.json", projection.v1.encode(result))
        print(f"Accepted {count} scenarios; exact controls {result['max_baseline_delta']}", flush=True)


if __name__ == "__main__":
    main()
