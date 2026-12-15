"""Rescore frozen Qwen path/time crossings under the pinned NAVSIM v2.2 protocols."""
import argparse
import fcntl
import gzip
import json
import multiprocessing
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import monotonic
from uuid import uuid4

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from inputs_v1 import ALPA_BASE, BINDING, QWEN_BASE, QWEN_RUN, WORKSPACE, digest, file_bytes, make_group, paired, read_json
from operators import extended_bank

CELLS = ("aa", "ab", "ba", "bb", "ext_ab", "ext_ba")
HELPER = ALPA_BASE / "code/navsim_r2"
V2RUN = WORKSPACE / "ReCogDrive/1102-navsim_v2_epdms_evaluation"
VENDOR = V2RUN / "vendor/navsim_v2"
COUNTS = {"TUNE": 17475, "TEST": 12146, "NAVHARD": 5912}
MAPPING = QWEN_BASE / "resources/navhard-mapping.json"


def encoded(value):
    return (json.dumps(value, allow_nan=False, sort_keys=True) + "\n").encode()


def atomic(path, data):
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_bytes(data)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def reference_dir(split):
    name = "v2-hard" if split == "NAVHARD" else "v2-single"
    return QWEN_RUN / f"nav-score/{name}/v2-{split}/summary"


def smoke_selection(split):
    first = pd.read_csv(reference_dir(split) / "il-20261122.csv.gz", dtype={"token": str},
                        usecols=["token", "log_name", "start_time"])
    for _, group in first.sort_values(["log_name", "start_time"]).groupby("log_name", sort=True):
        previous = None
        is_start = True
        for row in group.itertuples():
            if previous is not None:
                adjacent = 0 < row.start_time - previous.start_time < 0.55
                if adjacent and is_start:
                    return {previous.token, row.token}
                is_start = not adjacent
            previous = row
    raise ValueError("No adjacent pair found")


def input_groups(split, selected):
    # Only v2-hard has new sensor queries. Its original frames can be in v1-test.
    partitions = {"TEST": ("v1-test",), "TUNE": ("v1-train",), "NAVHARD": ("v1-test", "v2-hard")}[split]
    by_query = {row["query"]: row for row in selected}
    seen = set()
    groups = []
    for partition in partitions:
        for receipt in sorted((QWEN_RUN / "nav-inference" / partition).glob("[0-9]*/COMPLETE.json")):
            rec = read_json(receipt)
            queries = by_query.keys() & set(rec["queries"])
            if not queries:
                continue
            if seen & queries or rec["predictions"] != 6 * len(rec["queries"]):
                raise ValueError(f"Non-unique or incomplete predictions in {receipt}")
            seen.update(queries)
            rows = sorted((by_query[q] for q in queries), key=lambda r: r["token"])
            groups.append(make_group(f"{partition}-{receipt.parent.name}", rows, {},
                                     receipt.parent / "predictions.jsonl.gz", rec["sha256"]["predictions.jsonl.gz"]))
            if seen == by_query.keys():
                return groups
    if seen != by_query.keys():
        raise ValueError(f"Missing {len(by_query.keys() - seen)} queries")
    return groups


def initialize(split, cache_dir):
    global score_case, settings
    sys.path.insert(0, str(HELPER))
    # Import the pinned wrapper with its own name so that its contract resolves correctly.
    from score import runtime, score_case, scoring
    runtime(2)
    os.environ["NAVSIM_EXP_ROOT"] = str(cache_dir)
    settings = scoring(2, navhard=split == "NAVHARD")


def shard(group, split, seed, output, run_hash):
    start = monotonic()
    target = output / "raw" / (group["id"] + ".pkl.gz")
    receipt = target.with_suffix(".json")
    tokens = [row["token"] for row in group["rows"]]
    identity = dict(run_hash=run_hash, tokens=tokens, source_sha256=group["qwen_sha256"])
    if receipt.exists():
        saved = read_json(receipt)
        if (saved["identity"] != identity or digest(file_bytes(target)) != saved["sha256"]):
            raise ValueError(f"Invalid raw checkpoint {target}")
        return len(tokens), saved["native_calls"]
    rows = []
    calls = 0
    for case, a, b, extra_a, extra_b, origins in paired(group, ("il", "rl"), seed):
        for name in ("expert_noise_sha256", "processed_input_sha256"):
            if origins["a"][name] != origins["b"][name]:
                raise ValueError(f"Unpaired {name} at {case['token']}")
        bank = extended_bank(a, b, extra_a, extra_b)
        if not np.array_equal(bank["aa"], a) or not np.array_equal(bank["bb"], b):
            raise ValueError("Native diagonal changed")
        # Each unique plan goes through the official singleton pdm_score; share only the decoded input cache.
        canonical = {}
        plans = []
        indices = []
        for cell in CELLS:
            plan = np.ascontiguousarray(bank[cell], dtype=np.float64)
            key = plan.tobytes()
            if key not in canonical:
                canonical[key] = len(plans)
                plans.append(plan)
            indices.append(canonical[key])
        cache = V2RUN / ("metric_cache_navhard_v2" if split == "NAVHARD" else "metric_cache_v2")
        if str(cache / case["log_name"] / "unknown" / case["token"] / "metric_cache.pkl") != case["cache_v2"]:
            raise ValueError("Pinned cache binding changed")
        found = score_case(2, dict(case, navhard=split=="NAVHARD"),
                           {"token": case["token"], "candidate_count": 1, "model": "qwen",
                            "seeds": range(len(plans)), "plans": plans}, settings)
        calls += len(plans)
        rows.extend(dict(found[pos], cell=cell, seed=seed) for cell, pos in zip(CELLS, indices, strict=True))
    data = gzip.compress(pickle.dumps(rows, protocol=5), compresslevel=1, mtime=0)
    atomic(target, data)
    atomic(receipt, encoded(dict(identity=identity, sha256=digest(data), native_calls=calls,
                                 elapsed_s=monotonic()-start)))
    return len(tokens), calls


def aggregate(output, groups, tokens, seed, split, smoke, run_hash):
    sys.path.insert(0, str(HELPER))
    from score import runtime
    runtime(2)
    os.environ["NAVSIM_EXP_ROOT"] = str(output / "cache")
    from aggregate import V2_FIELDS, reduce_seed
    records = []
    for group in groups:
        target = output / "raw" / (group["id"] + ".pkl.gz")
        rec = read_json(target.with_suffix(".json"))
        data = file_bytes(target)
        if rec["identity"]["run_hash"] != run_hash or digest(data) != rec["sha256"]:
            raise ValueError(f"Corrupt score shard {target}")
        records.extend(pickle.loads(gzip.decompress(data)))
    raw = pd.DataFrame.from_records(records)
    del records
    if len(raw) != len(tokens) * len(CELLS) or raw.duplicated(["cell", "token"]).any():
        raise ValueError("Incomplete or duplicate scored rows")
    mapping = None
    if split == "NAVHARD":
        mapping = {(a,b): [tuple(pair) for pair in pairs] for a,b,pairs in read_json(MAPPING).values()}
        group_tokens = {t for (a,b), pairs in mapping.items() for t in (a,b,*[v for p in pairs for v in p])}
        if not (len(mapping) == 225 and group_tokens == tokens):
            raise ValueError("Full NAVHARD group membership required")
    summary = {}
    max_errors = {}
    for cell in CELLS:
        cohort = raw[raw.cell == cell].copy()
        if set(cohort.token) != tokens:
            raise ValueError("Cell missing cohort tokens")
        final, metrics = reduce_seed(cohort, 2, mapping)
        if cell in ("aa", "bb"):
            base = "il" if cell == "aa" else "rl"
            archived = pd.read_csv(reference_dir(split) / f"{base}-{seed}.csv.gz", dtype={"token":str}).set_index("token")
            inspect = list(V2_FIELDS) + ["score"] + (["weight"] if split=="NAVHARD" else [])
            expected = archived.loc[sorted(tokens), inspect].to_numpy(dtype=float)
            actual = final.set_index("token").loc[sorted(tokens), inspect].to_numpy(dtype=float)
            if not np.allclose(expected, actual, equal_nan=True, rtol=0, atol=1e-10):
                raise ValueError(f"{cell} differs from upstream {base} by {np.nanmax(abs(expected-actual))}")
            max_errors[cell] = float(np.nanmax(abs(expected-actual)))
        keep = ["token", "log_name", "start_time", "pdm_score", "score", *V2_FIELDS]
        if "weight" in final:
            keep.append("weight")
        data = final[keep].sort_values("token").to_csv(index=False).encode()
        atomic(output / f"{cell}.csv.gz", gzip.compress(data, compresslevel=3, mtime=0))
        summary[cell] = metrics
    return dict(cells=summary, max_diagonal_error=max_errors, groups=len(mapping) if mapping else None,
                paired_ec=summary["aa"]["metric_counts"]["two_frame_extended_comfort"],
                score_protocol="official two-stage weighted" if mapping else "one-stage full adjacency within selected evaluation")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=COUNTS, required=True)
    parser.add_argument("--smoke", action="store_true", help="First TUNE log with a true adjacent pair")
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--seed", type=int, default=20261122, choices=[20261121,20261122,20261123])
    parser.add_argument("--name", required=True)
    args = parser.parse_args()
    if (not args.name.replace("-","").isalnum() or args.workers < 1 or
            args.workers > len(os.sched_getaffinity(0)) or (args.smoke and args.split != "TUNE")):
        parser.error("Invalid output name, worker allocation, or smoke split")
    output = ROOT / "results/v2" / args.name
    for subdir in ["raw", "cache"]:
        (output / subdir).mkdir(exist_ok=True, parents=True)
    for key, subdir in [("TMPDIR","tmp"),("MPLCONFIGDIR","mpl"),("XDG_CACHE_HOME","xdg"),("NUMBA_CACHE_DIR","numba")]:
        path = output / "cache" / subdir
        path.mkdir(exist_ok=True)
        os.environ[key]=str(path)
    started = monotonic()
    bindings = read_json(BINDING)[args.split]
    if len(bindings) != COUNTS[args.split] or len({r["token"] for r in bindings}) != len(bindings):
        raise ValueError("Published split size or token identity changed")
    if args.smoke:
        wanted = smoke_selection(args.split)
        bindings = [r for r in bindings if r["token"] in wanted]
    groups = input_groups(args.split, bindings)
    files = [Path(__file__), ROOT/"src/operators.py", ROOT/"src/inputs_v1.py", HELPER/"score.py",
             HELPER/"aggregate.py", V2RUN/"frozen_code/r035/nv2_fast_ec.py",
             VENDOR/"navsim/evaluate/pdm_score.py", VENDOR/"navsim/planning/script/run_pdm_score.py",
             VENDOR/"navsim/planning/script/run_pdm_score_one_stage.py", BINDING, MAPPING]
    protocol = dict(split=args.split, seed=args.seed, smoke=args.smoke, cells=CELLS,
                    files={str(p):digest(file_bytes(p)) for p in files}, groups={
                        g["id"]: [g["qwen_sha256"], [r["token"] for r in g["rows"]]] for g in groups})
    run_hash = digest(encoded(protocol))
    with (output / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        old = output / "protocol.json"
        if old.exists() and digest(file_bytes(old)) != run_hash:
            raise ValueError("Earlier protocol uses different sources")
        atomic(old, encoded(protocol))
        # Import once before fork to share the read-only evaluator modules across CPU workers.
        initialize(args.split, output/"cache")
        count = calls = 0
        ctx = multiprocessing.get_context("fork")
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as executor:
            future = [executor.submit(shard,g,args.split,args.seed,output,run_hash) for g in groups]
            for done in as_completed(future):
                n, n_calls = done.result()
                count += n
                calls += n_calls
                print(f"{count}/{len(bindings)} scenes, {calls} singleton calls, {monotonic()-started:.1f}s", flush=True)
        tokens = {r["token"] for r in bindings}
        results = aggregate(output, groups, tokens, args.seed, args.split, args.smoke, run_hash)
        result = dict(status="accepted", scenes=len(tokens), native_calls=calls, protocol_sha256=run_hash,
                      seconds=monotonic()-started, **results)
        atomic(output/"acceptance.json",encoded(result))
        print(f"Accepted {len(tokens)} scenes; {results['paired_ec']} EC rows; {results['max_diagonal_error']}", flush=True)


if __name__ == "__main__":
    main()
