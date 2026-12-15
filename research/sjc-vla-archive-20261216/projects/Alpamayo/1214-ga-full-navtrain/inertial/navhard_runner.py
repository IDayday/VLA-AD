"""Use recorded past-frame links to re-rank model candidates on all NAVHARD stages."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import lzma
import os
from pathlib import Path
import pickle
from runpy import run_path
import subprocess
import sys
import time

import numpy as np

from common import BATCH4, ROOT, SEED, atomic, read, report_progress
from contract import V2_RUN
from navtest import init_rollout, run_log
from poollib.common import retry, sha
from score import runtime


HERE = Path(__file__).resolve().parent
EARLY = BATCH4 / "selection/early_test"


def inputs(case):
    path = V2_RUN / "metric_cache_navhard_v2" / case["log_name"] / "unknown" / case["token"] / "metric_cache.pkl"
    cache = pickle.loads(lzma.decompress(retry(path.read_bytes)))
    assert cache.log_name == case["log_name"] and cache.timepoint.time_us == cache.ego_state.time_point.time_us
    return case["token"], (cache.ego_state, cache.timepoint.time_us, cache.log_name, case["history_frame_tokens"][-2])


def run(selection, output, smoke, base=False, reuse=None):
    started = time.monotonic()
    choice = read(selection)
    checkpoint = Path(choice["checkpoint"])
    proof = read(checkpoint / "accepted.json")
    assert (choice["status"], choice["seed"], choice["group"], choice["epoch"], choice["checkpoint_sha256"]) == (
        "PASS", SEED, proof["group"], proof["epoch"], proof["state_sha256"])
    cases_path = EARLY / "index/navhard-cases.json"
    cases = read(cases_path)
    pairs = read(EARLY / "index/navhard-pairs.json")
    frozen = read(EARLY / "index/navhard-accepted.json")
    assert sha(cases_path) == frozen["cases_sha256"] and (len(cases), len(pairs)) == (5912, 225)
    output.mkdir(parents=True, exist_ok=True)
    if smoke:
        pair = min(pairs, key=lambda row: len(row[2]))
        tokens = {*pair[:2], *(token for link in pair[2] for token in link)}
        cases = [case for case in cases if case["token"] in tokens]
        cases_path = output / "cases.json"
        atomic(cases_path, cases)
        atomic(output / "pairs.json", [pair])
    assert not (reuse and base)
    identity = dict(seed=SEED, checkpoint_sha256=choice["checkpoint_sha256"],
                    cases_sha256=sha(cases_path), coverage=len(cases))
    pool = (reuse if reuse else output) / "pool"
    bank = output / "candidate-bank.json"
    if reuse:
        source = read(reuse / "candidate-bank.json")
        assert source["identity"] == identity and source["policy"] == "ga2"
    else:
        pool.mkdir(exist_ok=True)
    cpus = sorted(os.sched_getaffinity(0))
    driver = os.environ["EDGE_VLA_PY"]
    predict = [driver, "-B", HERE / "navhard_predict.py", checkpoint, cases_path, pool]
    if smoke and not reuse:
        with (output / "predict.log").open("ab") as log:
            subprocess.run([*map(str, predict), "0", "1"], stdout=log, stderr=subprocess.STDOUT, check=True)
    elif not reuse:
        devices = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
        assert len(devices) == len(set(devices)) == 16 and all(devices)
        assert len(cpus) >= 96
        helpers = run_path(str(EARLY / "run.py"))
        children = {}
        try:
            for rank in range(64):
                helpers["launch"](children, output, f"pool-{rank:02d}", [*predict, rank, 64],
                                  cpus[rank::64], devices[rank % 16])
            target = (len(cases) + 31) // 32
            while True:
                done = len(list(pool.glob("*.npz")))
                report_progress(done, target, "NAVHARD candidate bank")
                for label, proc in children.items():
                    if proc.poll() not in (None, 0):
                        raise RuntimeError(f"{label} failed. See {output}/{label}.log")
                if all(proc.returncode == 0 for proc in children.values()):
                    break
                time.sleep(3)
        finally:
            helpers["stop_children"](children)
    candidates, hashes = {}, {}
    for i in range((len(cases) + 31) // 32):
        shard = pool / f"{i:05}.npz"
        hashes[shard.name] = sha(shard)
        if reuse:
            assert hashes[shard.name] == source["shards"][shard.name]
        with np.load(shard, allow_pickle=False) as data:
            assert data["token"].tolist() == [case["token"] for case in cases[i*32:(i+1)*32]]
            for token, tracks, scores in zip(data["token"], data["candidates"], data["base"], strict=True):
                assert token not in candidates and tracks.shape == (64, 8, 3) and scores.shape == (64,)
                assert np.isfinite(tracks).all() and np.isfinite(scores).all()
                candidates[str(token)] = (tracks, scores, int(scores.argmax()))
    assert candidates.keys() == {case["token"] for case in cases}
    atomic(bank, dict(identity=identity, policy="ga2" if base else "causal-inertial-lambda1",
                      shards=hashes, reused_from=str(reuse) if reuse else None))
    if base:
        rows = {token: (index, index, None, None, tracks[index])
                for token, (tracks, _, index) in candidates.items()}
        expected = 0
    else:
        rows, expected = rerank(cases, candidates, cpus, smoke)

    predictions = output / "pred"
    predictions.mkdir(exist_ok=True)
    for i in range(0, len(cases), 32):
        tokens = [c["token"] for c in cases[i:i+32]]
        with (predictions / f"{i//32:05}.npz").open("wb") as stream:
            np.savez(stream, token=tokens, plan=[rows[t][-1] for t in tokens], seed=SEED,
                     selected_index=[rows[t][1] for t in tokens])
    score = [sys.executable, "-B", EARLY / "navhard_score.py", output, SEED, "--workers", 2 if smoke else 32]
    if smoke:
        score.append("--smoke")
    with (output / "score.log").open("ab") as log:
        report_progress(0, len(cases), "NAVHARD official two-stage scorer")
        subprocess.run(list(map(str, score)), stdout=log, stderr=subprocess.STDOUT, check=True)
        report_progress(len(cases), len(cases), "NAVHARD official two-stage scorer")
    result = read(output / "v2/accepted.json")
    assert (result["coverage"], result["pairs"], result["seed"]) == (len(cases), 1 if smoke else 225, SEED)
    atomic(output / "accepted.json", dict(result, status="PASS", group=choice["group"], epoch=choice["epoch"],
           checkpoint=str(checkpoint), checkpoint_sha256=choice["checkpoint_sha256"],
           policy="ga2" if base else "causal-inertial-lambda1", continuity_pairs=expected,
           reused_candidates_from=str(reuse) if reuse else None, candidate_bank=str(bank),
           changed=sum(raw[0] != raw[1] for raw in rows.values()), seconds=time.monotonic() - started))


def rerank(cases, candidates, cpus, smoke):
    runtime(2)
    with ProcessPoolExecutor(max_workers=min(24, len(cpus) - 1)) as workers:
        ego = dict(workers.map(inputs, cases, chunksize=12))
    logs = defaultdict(list)
    for token, (state, stamp, log, previous) in sorted(ego.items(), key=lambda item: (item[1][2], item[1][1])):
        if previous not in ego:
            previous = None
        else:
            assert ego[previous][2] == log and 0.0 < (stamp - ego[previous][1]) / 1e6 <= 0.55
        logs[log].append((token, state, stamp, previous, *candidates[token]))
    expected = sum(row[3] is not None for log in logs.values() for row in log)
    if not smoke:
        assert expected == 2956
    rows = {}
    with ProcessPoolExecutor(max_workers=min(24, len(cpus) - 1, len(logs)), initializer=init_rollout) as workers:
        for result in workers.map(run_log, logs.values()):
            rows.update({row[0]: row[1:] for row in result})
            report_progress(len(rows), len(cases), "NAVHARD causal re-ranking")
    assert sum(raw[2] is not None for raw in rows.values()) == expected
    return rows, expected


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("selection", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--base", action="store_true")
    p.add_argument("--reuse", type=Path)
    args = p.parse_args()
    run(args.selection.resolve(strict=True), args.output.resolve(), args.smoke, args.base, args.reuse)
