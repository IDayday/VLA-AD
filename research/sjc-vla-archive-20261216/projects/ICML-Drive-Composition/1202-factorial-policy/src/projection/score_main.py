"""Evaluate frozen action-space projections with official NAVSIM v1.1 or v2.2."""

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from functools import lru_cache
import fcntl
import gzip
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
sys.path.insert(0, str(ROOT / "src"))
import score_v1 as v1
from inputs_v1 import BINDING, QWEN_BASE, digest, file_bytes, finite_plan, make_group, paired, read_json, retry
from v2 import score as v2
from method import bank
from comparators import controls

MODELS = ("il", "rl")
ARMS = ("aa", "bb", "low", "high", "endpoint", "rlsmooth", "il_low", "mid", "free_rl", "posavg", "retime")
QUERIES = QWEN_BASE / "resources/nav-queries.json"


@lru_cache(maxsize=16)
def log_frames(path):
    # The public log is a packed list. The twist accessor reads only the matched anchor and its predecessor.
    return pickle.loads(file_bytes(path))


def yaw(rotation):
    w, x, y, z = rotation
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def observed_twist(case):
    query = query_rows[case["query"]]
    frames = log_frames(query["raw_path"])
    index = query["frame_index"]
    if index is None:
        # Synthetic observations bind the anchor by token. Stop at its first occurrence.
        index = next((i for i, frame in enumerate(frames) if frame["token"] == case["token"]), -1)
    if index < 1:
        raise ValueError(f"No causal predecessor for {case['token']}")
    previous, current = frames[index - 1:index + 1]
    if current["token"] != case["token"]:
        raise ValueError(f"Published anchor does not match {case['token']}")
    if "history_frame_tokens" in query and [previous["token"], current["token"]] != query["history_frame_tokens"][-2:]:
        raise ValueError(f"Published predecessor does not match {case['token']}")
    dt = (current["timestamp"] - previous["timestamp"]) * 1e-6
    if dt <= 0:
        raise ValueError(f"Non-increasing observed timestamps at {case['token']}")
    headings = yaw(previous["ego2global_rotation"]), yaw(current["ego2global_rotation"])
    delta = headings[1] - headings[0]
    vx, vy = current["ego_dynamic_state"][:2]
    twist = np.array([vx, vy, np.arctan2(np.sin(delta), np.cos(delta)) / dt], dtype=np.float64)
    if not np.isfinite(twist).all():
        raise ValueError(f"Nonfinite observed twist at {case['token']}")
    return twist, {"source": query["raw_path"], "previous_token": previous["token"],
                   "previous_timestamp_us": int(previous["timestamp"]), "anchor_timestamp_us": int(current["timestamp"])}


def prediction_groups(split, rows):
    partitions = {"TEST": ("v1-test",), "TUNE": ("v1-train",), "NAVHARD": ("v1-test", "v2-hard")}[split]
    remaining = {row["query"]: row for row in rows}
    groups = []
    for partition in partitions:
        base = v2.QWEN_RUN / "nav-inference" / partition
        for source in sorted(base.glob("[0-9]*")):
            try:
                receipt = read_json(source / "COMPLETE.json")
            except FileNotFoundError:
                continue
            wanted = remaining.keys() & set(receipt["queries"])
            if not wanted:
                continue
            if receipt["predictions"] != 6 * len(receipt["queries"]):
                raise ValueError(f"Incomplete Qwen prediction archive {source}")
            members = sorted((remaining.pop(q) for q in wanted), key=lambda row: row["token"])
            plans = source / "predictions.jsonl.gz"
            groups.append(make_group(partition + "-" + source.name, members, {}, plans, receipt["sha256"][plans.name]))
            if not remaining:
                return groups
    raise ValueError(f"Missing {len(remaining)} committed Qwen observations")


def score_one(case, a, b, origins, version, split, seed):
    for name in ("expert_noise_sha256", "processed_input_sha256"):
        if origins["a"][name] != origins["b"][name]:
            raise ValueError(f"Unpaired {name} at {case['token']}")
    twist, provenance = observed_twist(case)
    plans = bank(a.copy(), b.copy(), twist.copy())
    plans.update(controls(b.copy()))
    if set(plans) != set(ARMS) or not np.array_equal(plans["aa"], a) or not np.array_equal(plans["bb"], b):
        raise ValueError(f"Projection changed arm identities at {case['token']}")
    plans = {arm: np.ascontiguousarray(finite_plan(plans[arm])) for arm in ARMS}
    unique, ids = {}, []
    for arm in ARMS:
        key = plans[arm].tobytes()
        ids.append(unique.setdefault(key, len(unique)))
    predictions = {"token": case["token"], "candidate_count": 1, "model": "projection",
                   "seeds": range(len(unique)), "plans": [np.frombuffer(k).reshape(8, 3) for k in unique]}
    if version == 1:
        rows = retry(lambda: v1.score_case(1, dict(case, metric_cache=case["cache_v1"]), predictions, v1.settings))
    else:
        cache_dir = "metric_cache_navhard_v2" if split == "NAVHARD" else "metric_cache_v2"
        expected = v2.V2RUN / cache_dir / case["log_name"] / "unknown" / case["token"] / "metric_cache.pkl"
        if str(expected) != case["cache_v2"]:
            raise ValueError(f"Pinned v2 cache path changed at {case['token']}")
        rows = retry(lambda: v2.score_case(2, dict(case, navhard=split == "NAVHARD"), predictions, v2.settings))
    scored = [dict(rows[i], arm=arm, seed=seed, log_id=case["log_name"]) for arm, i in zip(ARMS, ids, strict=True)]
    source = {"token": case["token"], "log_id": case["log_name"], "query": case["query"],
              "twist": twist.tolist(), "observed_state": provenance, "trajectory_sources": origins,
              "candidates": {arm: plan.tolist() for arm, plan in plans.items()}}
    return scored, source, len(unique)


def paths(output, group):
    raw = output / "raw" / (group["id"] + ".pkl.gz")
    plans = output / "inputs" / (group["id"] + ".jsonl.gz")
    return raw, plans, output / "raw" / (group["id"] + ".json")


def shard(group, output, run_hash, version, split, seed):
    started = monotonic()
    raw, input_file, receipt = paths(output, group)
    tokens = [row["token"] for row in group["rows"]]
    identity = {"run_hash": run_hash, "tokens": tokens, "source_sha256": group["qwen_sha256"]}
    if receipt.exists():
        saved = read_json(receipt)
        if (saved["identity"] != identity or saved["score_sha256"] != digest(file_bytes(raw)) or
                saved["input_sha256"] != digest(file_bytes(input_file))):
            raise ValueError(f"Projection checkpoint changed at {receipt}")
        return len(tokens), saved["calls"]
    scores, inputs, calls = [], [], 0
    for case, a, b, _, _, origins in paired(group, MODELS, seed):
        result, source, count = score_one(case, a, b, origins, version, split, seed)
        scores.extend(result)
        inputs.append(v1.encode(source))
        calls += count
    score_data = gzip.compress(pickle.dumps(scores, protocol=5), compresslevel=1, mtime=0)
    input_data = gzip.compress(b"".join(inputs), compresslevel=3, mtime=0)
    v1.atomic_bytes(raw, score_data)
    v1.atomic_bytes(input_file, input_data)
    v1.atomic_bytes(receipt, v1.encode(dict(identity=identity, score_sha256=digest(score_data),
                                           input_sha256=digest(input_data), calls=calls,
                                           seconds=monotonic() - started)))
    return len(tokens), calls


def score_all(groups, output, run_hash, version, split, seed, workers):
    count, calls = 0, 0
    jobs = iter(groups)
    report = v1.make_progress()
    total = sum(len(group["rows"]) for group in groups)
    report(0, total)
    start = monotonic()
    next_progress = 0.0
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("fork")) as pool:
        inflight = set()
        exhausted = False
        while inflight or not exhausted:
            while not exhausted and len(inflight) < 2 * workers:
                job = next(jobs, None)
                if job is None:
                    exhausted = True
                else:
                    inflight.add(pool.submit(shard, job, output, run_hash, version, split, seed))
            if not inflight:
                continue
            done, inflight = wait(inflight, return_when=FIRST_COMPLETED)
            for future in done:
                n, c = future.result()
                count += n
                calls += c
            dt = monotonic() - start
            if dt >= next_progress or count == total:
                report(count, total)
                print(f"Score coverage {count}/{total}, {calls} singleton calls, {dt:.1f}s", flush=True)
                next_progress = dt + 10.0
    if count != total:
        raise ValueError(f"Scored {count} of {total} projection inputs")
    return calls


def reference(version, split, model, seed):
    if version == 2:
        return v2.reference_dir(split) / f"{model}-{seed}.csv.gz"
    part = "v1-test" if split == "TEST" else "v1-train"
    return v2.QWEN_RUN / f"nav-score/{part}/v1-{split}/summary/{model}-{seed}.csv.gz"


def parity(final, version, split, model, seed, metrics):
    archived = pd.read_csv(reference(version, split, model, seed), dtype={"token": str}).set_index("token")
    scored = final.set_index("token")
    fields = ["score", *metrics]
    if split == "NAVHARD":
        fields.append("weight")
    actual = scored[fields].to_numpy(dtype=float)
    expected = archived.loc[scored.index, fields].to_numpy(dtype=float)
    if not np.allclose(actual, expected, equal_nan=True, rtol=0, atol=1e-10):
        raise ValueError(f"{model} baseline mismatch {np.nanmax(abs(actual-expected)):.12g}")
    return float(np.nanmax(abs(actual - expected)))


def weighted_score(frame, tokens):
    rows = frame.loc[tokens]
    return float(np.average(rows["score"], weights=rows["weight"]))


def navhard_groups(final, mapping):
    by_token = final.set_index("token")
    results = {}
    for pair, children in mapping.items():
        first, second = pair
        branch_one = weighted_score(by_token, [first]) * weighted_score(by_token, [group[0] for group in children])
        branch_two = weighted_score(by_token, [second]) * weighted_score(by_token, [group[1] for group in children])
        results[first] = (0.5 * (branch_one + branch_two), by_token.loc[first, "log_name"])
    return pd.DataFrame.from_dict(results, orient="index", columns=["score", "log_id"])


def paired_summary(values, clusters):
    data = values.to_numpy(dtype=float)
    if not np.isfinite(data).all():
        raise ValueError("Nonfinite official score in the matched panel")
    codes, names = pd.factorize(clusters)
    size = np.bincount(codes)
    counts = np.random.default_rng(20261202).multinomial(len(names), np.full(len(names), 1 / len(names)), size=4000)
    totals = np.zeros((len(names), data.shape[1]))
    np.add.at(totals, codes, data)
    lower, upper = np.quantile(counts @ totals / (counts @ size)[:, None], [0.025, 0.975], axis=0)
    return {key: {"mean": float(value), "lo": float(lo), "hi": float(hi)}
            for key, value, lo, hi in zip(values, data.mean(axis=0), lower, upper, strict=True)}


def aggregate(output, groups, run_hash, version, split, seed):
    tokens = {row["token"] for group in groups for row in group["rows"]}
    mapping = None
    if version == 1:
        metrics = v1.METRICS[1:]
    else:
        from aggregate import V2_FIELDS, reduce_seed
        metrics = V2_FIELDS
        if split == "NAVHARD":
            mapping = {(a, b): [tuple(pair) for pair in matches] for a, b, matches in read_json(v2.MAPPING).values()}
            matched = {token for (a, b), pairs in mapping.items() for token in (a, b, *[t for pair in pairs for t in pair])}
            if len(mapping) != 225 or tokens != matched:
                raise ValueError("NAVHARD requires the frozen 225 two-stage mappings")
    raw = []
    for group in groups:
        file, _, receipt = paths(output, group)
        payload, mark = file_bytes(file), read_json(receipt)
        if mark["identity"]["run_hash"] != run_hash or mark["score_sha256"] != digest(payload):
            raise ValueError(f"Invalid accepted shard {file}")
        raw.extend(pickle.loads(gzip.decompress(payload)))
    raw = pd.DataFrame.from_records(raw)
    if len(raw) != len(tokens) * len(ARMS) or raw.duplicated(["arm", "token"]).any():
        raise ValueError("Incomplete matched scores")
    parity_errors, arm_values, results = {}, {}, {}
    log_ids = None
    for arm, part in raw.groupby("arm", sort=False):
        if set(part.token) != tokens:
            raise ValueError(f"Incomplete paired tokens for {arm}")
        if version == 1:
            final = part
            details = {"value": float(final.score.mean() * 100)}
        else:
            final, details = reduce_seed(part.copy(), 2, mapping)
        if arm in ("aa", "bb"):
            parity_errors[arm] = parity(final, version, split, "il" if arm == "aa" else "rl", seed, metrics)
        keep = ["token", "score", *metrics]
        if version == 2:
            keep += ["log_name", "start_time", "pdm_score"]
        if mapping:
            keep.append("weight")
        else:
            keep.append("log_id")
        data = final[keep].sort_values("token").to_csv(index=False).encode()
        v1.atomic_bytes(output / f"{arm}.csv.gz", gzip.compress(data, compresslevel=3, mtime=0))
        per_pair = navhard_groups(final, mapping) if mapping else final.set_index("token")[["score", "log_id"]]
        if not np.isclose(per_pair.score.mean() * 100, details["value"], atol=1e-10, rtol=0):
            raise ValueError(f"Group average differs from official result for {arm}")
        arm_values[arm] = per_pair.score.sort_index()
        arm_logs = per_pair.log_id.sort_index()
        if log_ids is not None and not arm_logs.equals(log_ids):
            raise ValueError(f"Official grouping changed by arm {arm}")
        log_ids = arm_logs
        results[arm] = details
    estimates = pd.DataFrame(arm_values)
    for comparator in ARMS:
        if comparator != "low":
            estimates[f"low_minus_{comparator}"] = estimates.low - estimates[comparator]
    sessions = log_ids.str.replace(r"_\d+_\d+$", "", regex=True)
    return {"arm_metrics": results, "max_baseline_delta": parity_errors, "paired_units": len(estimates),
            "acquisition_sessions": int(sessions.nunique()), "driving_logs": int(log_ids.nunique()),
            "paired_session_bootstrap_0_1": paired_summary(estimates, sessions),
            "paired_log_bootstrap_0_1": paired_summary(estimates, log_ids),
            "navhard_groups": len(mapping) if mapping else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", type=int, choices=(1, 2), required=True)
    parser.add_argument("--split", choices=v2.COUNTS, required=True)
    parser.add_argument("--seed", type=int, choices=v1.SEEDS, default=20261122)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--smoke", action="store_true", help="Limit to a genuine adjacent TUNE pair")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(ROOT / "results") or not 1 <= args.workers <= len(os.sched_getaffinity(0)):
        parser.error("Choose a task-local results path and workers within the assigned CPU quota")
    if (args.smoke and args.split != "TUNE") or (args.version == 1 and args.split == "NAVHARD"):
        parser.error("Smoke requires TUNE and NAVHARD requires v2")
    started = monotonic()
    for dirname in ("raw", "inputs", "cache"):
        (output / dirname).mkdir(exist_ok=True, parents=True)
    cache = output / "cache"
    os.environ.update(XDG_CACHE_HOME=str(cache), NUMBA_CACHE_DIR=str(cache / "numba"),
                      MPLCONFIGDIR=str(cache / "matplotlib"), TMPDIR=str(cache))
    bindings = read_json(BINDING)[args.split]
    if len(bindings) != v2.COUNTS[args.split] or len({row["token"] for row in bindings}) != len(bindings):
        raise ValueError("Frozen NAVSIM membership changed")
    if args.smoke:
        wanted = v2.smoke_selection(args.split)
        bindings = [row for row in bindings if row["token"] in wanted]
    print(f"Preparing v{args.version} {args.split}, {len(bindings)} matched scenarios, {args.workers} workers", flush=True)
    groups = prediction_groups(args.split, bindings)
    global query_rows
    wanted_queries = {row["query"] for row in bindings}
    query_rows = {key: row for key, row in read_json(QUERIES).items() if key in wanted_queries}
    for row in bindings:
        query = query_rows[row["query"]]
        if (query["token"], query["log_name"]) != (row["token"], row["log_name"]):
            raise ValueError(f"Scoring and observation bindings disagree at {row['token']}")
    scorer = v1.OFFICIAL_WRAPPER if args.version == 1 else v2.HELPER
    sources = [Path(__file__), Path(__file__).with_name("method.py"), Path(__file__).with_name("comparators.py"),
               ROOT / "src/inputs_v1.py",
               ROOT / "src/v2/score.py", ROOT / "src/score_v1.py", ROOT / "src/operators.py", BINDING,
               QUERIES, scorer / "score.py", v2.HELPER / "aggregate.py", v2.MAPPING]
    protocol = {"version": args.version, "split": args.split, "seed": args.seed, "smoke": args.smoke,
                "arms": ARMS, "files_sha256": {str(p): digest(file_bytes(p)) for p in sources},
                "sources": {group["id"]: group["qwen_sha256"] for group in groups},
                "tokens_sha256": digest(v1.encode(sorted(row["token"] for row in bindings))),
                "ego_twist": "published body-frame ego_dynamic_state[:2] and backward difference of observed heading"}
    run_hash = digest(v1.encode(protocol))
    with (output / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        target = output / "protocol.json"
        if target.exists() and digest(file_bytes(target)) != run_hash:
            raise ValueError(f"Use a new output directory for a changed protocol: {output}")
        if not target.exists():
            v1.atomic_bytes(target, v1.encode(protocol))
        if args.version == 1:
            v1.init_worker(cache)
        else:
            v2.initialize(args.split, cache)
        calls = score_all(groups, output, run_hash, args.version, args.split, args.seed, args.workers)
        collected = aggregate(output, groups, run_hash, args.version, args.split, args.seed)
        result = dict(status="accepted", protocol_sha256=run_hash, scenes=len(bindings), singleton_calls=calls,
                      seconds=monotonic() - started, **collected)
        v1.atomic_bytes(output / "acceptance.json", v1.encode(result))
        print(f"Accepted {len(bindings)} scenarios in {result['seconds']:.1f}s; {calls} singleton calls; {result['max_baseline_delta']}", flush=True)


if __name__ == "__main__":
    main()
