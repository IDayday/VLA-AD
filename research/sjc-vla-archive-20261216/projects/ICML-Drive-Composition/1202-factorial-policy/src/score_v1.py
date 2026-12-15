"""Apply paired policy interventions and score all candidates with NAVSIM v1.1."""

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import fcntl
import json
import multiprocessing
import os
from pathlib import Path
import pickle
import sys
from time import monotonic
from uuid import uuid4

import numpy as np

from inputs_v1 import (ALPA_BASE, ALPA_MODELS, BINDING, MODELS, QWEN_RUN, SEEDS, SPLIT_COUNTS, WORKSPACE,
                       digest, file_bytes, finite_plan, paired, read_json, retry, selected_rows, source_groups,
                       source_partition)

ROOT = Path(__file__).resolve().parents[1]
OFFICIAL_WRAPPER = ALPA_BASE / "code/navsim"
OFFICIAL_ROOT = WORKSPACE / "ReCogDrive/1015-query_fp32_baseline"
METRICS = ("score", "no_at_fault_collisions", "drivable_area_compliance", "ego_progress",
           "time_to_collision_within_bound", "comfort", "driving_direction_compliance")


def init_worker(cache_root):
    global score_case, settings, intervention_bank, extended_bank
    from operators import intervention_bank, extended_bank

    sys.path.insert(0, str(OFFICIAL_WRAPPER))
    from score import runtime, score_case, scoring

    runtime(1)
    os.environ["NAVSIM_EXP_ROOT"] = str(cache_root)
    settings = scoring(1)
    if np.__version__.startswith("1."):
        sys.modules.setdefault("numpy._core.numeric", np.core.numeric)
        sys.modules.setdefault("numpy._core.multiarray", np.core.multiarray)


def encode(value):
    return (json.dumps(value, allow_nan=False, separators=(",", ":")) + "\n").encode()


def atomic_bytes(path, data):
    target = path.with_name(f".{path.name}.{uuid4().hex}.temp")
    try:
        retry(lambda: target.write_bytes(data))
        try:
            retry(lambda: os.replace(target, path))
        except FileNotFoundError:
            if file_bytes(path) != data:
                raise
    finally:
        retry(lambda: target.unlink(missing_ok=True))


def path_length(plan):
    xy = np.vstack((np.zeros((1, 2)), plan[:, :2]))
    return float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum())


def score_scene(entry, a, b, extra_a, extra_b, sources, protocol):
    start = monotonic()
    expected = {"aa", "bb", "ab", "ba", "polar_ab", "polar_ba", "mean"}
    if protocol["extend"]:
        bank = extended_bank(a.copy(), b.copy(), extra_a.copy(), extra_b.copy())
        expected.update(("ext_ab", "ext_ba", "aba", "aab", "bab", "bba"))
    else:
        bank = intervention_bank(a.copy(), b.copy())
    if set(bank) != expected:
        raise ValueError(f"Unexpected intervention names at {entry['token']}: {list(bank)}")
    original = {"aa": a, "bb": b}
    if any(not np.array_equal(bank[name], plan) for name, plan in original.items()):
        raise ValueError(f"Intervention changed an original candidate at {entry['token']}")
    plans = {name: finite_plan(plan) for name, plan in bank.items()}
    token = entry["token"]
    raw = retry(lambda: score_case(1, {"token": token, "metric_cache": entry["cache_v1"]},
                {"token": token, "candidate_count": 1, "model": "factorial",
                 "seeds": list(range(len(plans))), "plans": list(plans.values())}, settings))
    scores = {name: {metric: float(row[metric]) for metric in METRICS}
              for name, row in zip(plans, raw, strict=True)}
    if any(not 0.0 <= v <= 1.0 for row in scores.values() for v in row.values()):
        raise ValueError(f"Official metric outside [0, 1] at {token}")
    return {"token": token, "query": entry["query"], "log_id": entry["log_name"], "split": protocol["split"],
            "seed": protocol["seed"], "sources": sources, "metric_cache": entry["cache_v1"],
            "len_a": path_length(a), "len_b": path_length(b),
            "len_ext_a": None if extra_a is None else path_length(np.vstack((a, extra_a))),
            "len_ext_b": None if extra_b is None else path_length(np.vstack((b, extra_b))),
            "candidates": {name: plan.tolist() for name, plan in plans.items()}, "scores": scores,
            "elapsed_s": monotonic() - start}


def verify_originals(group, scored, protocol):
    split = protocol["split"]
    part = source_partition(split)
    if group["qwen_path"] is not None:
        path = QWEN_RUN / f"nav-score/{part}/v1-{split}/scores/{part}-{group['id']}.pkl"
        archived = {(row["token"], row["model"], row["seed"]): row for row in pickle.loads(file_bytes(path))}
    else:
        archived = {}
    max_delta = 0.0
    cache = {}
    for row in scored:
        for label, side, model in zip(("aa", "bb"), ("a", "b"), protocol["models"], strict=True):
            token, seed = row["token"], row["seed"]
            if model in ALPA_MODELS:
                source = Path(row["sources"][side]["path"])
                batch = (int(source.stem) // 64) * 64
                reference = source.parents[1] / f"score-v1/{batch:06d}.pkl"
                if reference not in cache:
                    cache[reference] = {(x["token"], x["model"], x["seed"]): x
                                        for x in pickle.loads(file_bytes(reference))}
                expect = cache[reference][token, model, seed]
            else:
                expect = archived[token, model, seed]
            difference = max(abs(row["scores"][label][metric] - expect[metric]) for metric in METRICS)
            max_delta = max(max_delta, difference)
            if difference > 1e-10:
                raise ValueError(f"Archived baseline score differs by {difference:.12g} at {token} {model} {seed}")
    return max_delta


def score_group(job):
    group, protocol, target = job
    begin = monotonic()
    stem = target / "scores" / group["id"]
    receipt = stem.with_suffix(".json")
    output = stem.with_suffix(".jsonl")
    expected = {"protocol_sha256": protocol["sha256"], "source_sha256": group["qwen_sha256"],
                "scenes": len(group["rows"]), "tokens_sha256": digest(encode([r["token"] for r in group["rows"]]))}
    with retry(lambda: stem.with_suffix(".lock").open("a")) as lock:
        retry(lambda: fcntl.flock(lock, fcntl.LOCK_EX))
        if receipt.exists():
            record = read_json(receipt)
            if any(record[k] != v for k, v in expected.items()) or record["scores_sha256"] != digest(file_bytes(output)):
                raise ValueError(f"Incompatible existing score checkpoint {receipt}")
            return record, True
        scored = [score_scene(*item, protocol) for item in paired(group, protocol["models"], protocol["seed"])]
        parity = verify_originals(group, scored, protocol) if protocol["check_archive"] else None
        data = b"".join(encode(row) for row in scored)
        record = dict(expected, scores_sha256=digest(data), candidates=sum(len(row["scores"]) for row in scored),
                      max_baseline_delta=parity, elapsed_s=monotonic() - begin)
        atomic_bytes(output, data)
        atomic_bytes(receipt, encode(record))
        return record, False


def parallel(groups, protocol, output, workers, cache_root):
    context = multiprocessing.get_context("fork")
    with ProcessPoolExecutor(max_workers=workers, mp_context=context, initializer=init_worker,
                             initargs=(cache_root,)) as executor:
        remaining = iter(groups)
        active = set()
        exhausted = False
        while not exhausted or active:
            while not exhausted and len(active) < 2 * workers:
                group = next(remaining, None)
                if group is None:
                    exhausted = True
                else:
                    active.add(executor.submit(score_group, (group, protocol, output)))
            if active:
                done, active = wait(active, return_when=FIRST_COMPLETED)
                for task in done:
                    yield task.result()


def make_progress():
    if "COMPUTE_POOL_RUN_DIR" not in os.environ:
        return lambda completed, total: None
    sys.path.append(str(WORKSPACE / "compute-pool"))
    from poollib.monitor import progress

    def report(completed, total):
        try:
            retry(lambda: progress(completed, total, "official_v1_scoring"))
        except OSError as error:
            print(f"Pool progress temporarily unavailable: {error}", file=sys.stderr, flush=True)

    return report


def run(args):
    started = monotonic()
    output = args.output.resolve()
    if not output.is_relative_to(ROOT / "results"):
        raise ValueError("Score outputs must be under this task's results directory")
    if args.workers < 1 or args.workers > len(os.sched_getaffinity(0)):
        raise ValueError("Workers must fit the assigned CPU allocation")
    if args.offset < 0 or (args.limit is not None and args.limit <= 0) or args.group_size <= 0:
        raise ValueError("Expected nonnegative offset and positive limit/group size")
    if args.models[0] == args.models[1]:
        raise ValueError("Select two different models")
    if args.extend and set(args.models) & ALPA_MODELS:
        raise ValueError("5 s extension requires 10 Hz Qwen source trajectories from both policies")
    tokens = args.tokens.read_text().split() if args.tokens else None
    rows, binding_sha256 = selected_rows(args.split, tokens, args.limit, args.offset)
    protocol = {"protocol": "NAVSIM v1.1 official singleton PDMS", "split": args.split, "seed": args.seed,
                "models": args.models, "binding": str(BINDING), "binding_sha256": binding_sha256,
                "check_archive": args.check_archive, "extend": args.extend, "group_size": args.group_size,
                "ordered_selection_sha256": digest(encode([row["token"] for row in rows])), "scenes": len(rows),
                "code_sha256": {path.name: digest(file_bytes(path)) for path in (
                    Path(__file__), ROOT / "src/inputs_v1.py", ROOT / "src/operators.py",
                    OFFICIAL_WRAPPER / "score.py", OFFICIAL_ROOT / "inputs/binding.json")}}
    protocol["sha256"] = digest(encode(protocol))
    (output / "scores").mkdir(parents=True, exist_ok=True)
    cache_root = output / "cache"
    cache_root.mkdir(parents=True, exist_ok=True)
    os.environ.update(XDG_CACHE_HOME=str(cache_root), NUMBA_CACHE_DIR=str(cache_root / "numba"),
                      MPLCONFIGDIR=str(cache_root / "matplotlib"), TMPDIR=str(cache_root))
    with (output / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_binding = output / "protocol.json"
        if run_binding.exists() and file_bytes(run_binding) != encode(protocol):
            raise ValueError(f"Use a fresh output path for changed inputs or code: {output}")
        if not run_binding.exists():
            atomic_bytes(run_binding, encode(protocol))
        groups = source_groups(args.split, rows, args.models, args.group_size)
        scenes, candidates, reused, shards = 0, 0, 0, 0
        parity = 0.0 if args.check_archive else None
        print(f"{args.split} seed {args.seed} {args.models}, {len(rows)} scenes, {args.workers} workers", flush=True)
        next_report = 0.0
        report_progress = make_progress()
        report_progress(0, len(rows))
        for record, skipped in parallel(groups, protocol, output, args.workers, cache_root):
            scenes += record["scenes"]
            candidates += record["candidates"]
            reused += record["scenes"] if skipped else 0
            shards += 1
            if args.check_archive:
                parity = max(parity, record["max_baseline_delta"])
            elapsed = monotonic() - started
            if elapsed >= next_report:
                print(f"{scenes}/{len(rows)} scenes in {elapsed:.1f}s ({reused} reused)", flush=True)
                report_progress(scenes, len(rows))
                next_report = elapsed + 10.0
        if scenes != len(rows):
            raise ValueError(f"Scored {scenes} of {len(rows)} selected scenes")
        receipt = {"status": "accepted", "protocol_sha256": protocol["sha256"], "scenes": scenes,
                   "candidates": candidates, "shards": shards, "reused_scenes": reused, "workers": args.workers,
                   "max_baseline_delta": parity, "wall_seconds": monotonic() - started}
        atomic_bytes(output / "acceptance.json", encode(receipt))
        report_progress(scenes, len(rows))
        print(json.dumps(receipt), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=SPLIT_COUNTS, required=True)
    parser.add_argument("--seed", choices=SEEDS, type=int, default=20261122)
    parser.add_argument("--models", nargs=2, choices=MODELS, default=["il", "rl"])
    parser.add_argument("--tokens", type=Path, help="Optional ordered whitespace-separated scene tokens")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--group-size", type=int, default=48, help="Alpamayo-only scenes per parallel shard")
    parser.add_argument("--no-extend", action="store_false", dest="extend", help="Disable Qwen 5 s geometry support")
    parser.add_argument("--check-archive", action="store_true", help="Check both raw scores against archived components")
    args = parser.parse_args()
    if set(args.models) & ALPA_MODELS:
        args.extend = False
    run(args)


if __name__ == "__main__":
    main()
