"""Re-score changed trajectories and recompute official EC over the whole cohort."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path

import numpy as np
import pandas as pd

from common import BATCH4, SEED, atomic, read, report_progress
from aggregate import reduce_seed
from score import runtime, score_case, scoring


def setup(version):
    global SETTINGS
    runtime(version)
    SETTINGS = scoring(version)


def score_rows(version, group, baseline_path, cases, pool):
    raw = pd.read_pickle(baseline_path)
    before, after = [], []
    for row in raw.to_dict("records"):
        token = row["token"]
        if token not in pool:
            continue
        choice, plan = pool[token]
        assert row["seed"] == SEED and row["model"] == group
        before.append(row)
        if choice:
            after.extend(score_case(version, cases[token], dict(token=token, model=group,
                                                                seeds=[SEED], plans=[plan], candidate_count=1), SETTINGS))
        else:
            after.append(row)
    return before, after


def run(version, group, source, output):
    with np.load(output / "selected.npz", allow_pickle=False) as value:
        changed = value["baseline"] != value["selected"]
        pool = {str(token): (change, plan) for token, change, plan in
                zip(value["token"], changed, value["plans"], strict=True)}
    cases = {row["token"]: row for row in read(BATCH4 / "selection/index/TEST-scoring.json")}
    runtime(version)
    baseline = sorted((source / f"navsim-v{version}").glob(f"{group}-pred-*.pkl"))
    assert len(baseline) == len(read(source / "accepted.json")["predictions_sha256"])
    original, updated = [], []
    # Split dictionaries by each shard so tasks serialize only a few rows.
    tasks = []
    for path in baseline:
        stem = path.name.removeprefix(group + "-").removesuffix(".pkl")
        with np.load(source / (stem + ".npz"), allow_pickle=False) as pred:
            tokens = [str(token) for token in pred["token"] if token in pool]
        if tokens:
            tasks.append((path, {t: cases[t] for t in tokens}, {t: pool[t] for t in tokens}))
    workers_requested = min(len(os.sched_getaffinity(0)) - 1, len(tasks))
    with ProcessPoolExecutor(max_workers=workers_requested, initializer=setup, initargs=(version,)) as workers:
        futures = [workers.submit(score_rows, version, group, *args) for args in tasks]
        for future in futures:
            before, after = future.result()
            original.extend(before)
            updated.extend(after)
            report_progress(len(updated), len(pool), f"official NAVSIM v{version}")
    assert len(original) == len(updated) == len(pool)
    assert {r["token"] for r in updated} == pool.keys()
    final, reranked = reduce_seed(pd.DataFrame(updated), version, None)
    _, baseline_result = reduce_seed(pd.DataFrame(original), version, None)
    dest = output / f"navsim-v{version}"
    dest.mkdir(exist_ok=True)
    target = dest / f"{group}.csv"
    tmp = target.with_suffix(".tmp")
    final.drop(columns=["ego_simulated_states"], errors="ignore").to_csv(tmp, index=False)
    tmp.replace(target)
    atomic(dest / "accepted.json", dict(status="PASS", coverage=len(final), seed=SEED, version=version,
                                       baseline=baseline_result, reranked=reranked, csv=str(target)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("version", type=int, choices=(1, 2))
    p.add_argument("group")
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    run(**vars(p.parse_args()))
