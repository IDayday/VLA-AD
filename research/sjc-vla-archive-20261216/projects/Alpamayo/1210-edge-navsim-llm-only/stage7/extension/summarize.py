"""Validate the selected extension and summarize its paired NAVTEST results."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import fmean

import numpy as np
import pandas as pd

from campaign import RECORDS, ROOT, SEED, SEEDS, STAGE, TASK, eval_key
from poollib.common import atomic, read

METRICS = ("pdms", "epdms")
LOSS = ("future_traj_ce", "expert_diffusion")


def lookup(epoch, seed, *, old_baseline=False):
    if (epoch, seed) == (6, SEED):
        return read(STAGE/"records/navtest-e06.json")
    if old_baseline:
        assert epoch == 4
        path = TASK/"records/navtest-epoch-04.json" if seed == SEED else (
            TASK/"stage4/records"/f"navtest-plain-{seed}.json")
        return read(path)
    return read(RECORDS/f"{eval_key(epoch, seed)}.json")


def check_scores(row, ids, fingerprint):
    folder = Path(row["acceptance"]).parent
    accepted = read(folder/"accepted.json")
    identity = accepted["identity"]
    assert (identity["observation_sha"], identity["seed"], identity["candidates"]) == (fingerprint, row["seed"], 1)
    previous = Path(identity["checkpoint"]).is_relative_to(TASK/"runs/train")
    assert identity["optimizer_step"] == row["epoch"] * (1317 if previous else 1585)
    scores = {}
    for metric, version in zip(METRICS, ("v1","v2"), strict=True):
        data = pd.read_csv(folder/version/"scene-scores.csv", dtype={"token":str}).set_index("token")
        assert data.index.is_unique and set(data.index) == ids
        assert np.isclose(100*data.score.mean(), row[metric]) and data.score.between(0,1).all()
        scores[metric] = int(data.score.eq(0).sum())

    columns = ["token", "drivable_area_compliance", "no_at_fault_collisions", "ego_progress"]
    def load(path):
        return pd.read_pickle(path)[columns]
    with ThreadPoolExecutor(4) as pool:
        parts = pool.map(load, sorted((folder/"v2").glob("[0-9]*.pkl")))
        raw = pd.concat(parts, ignore_index=True).set_index("token")
    assert raw.index.is_unique and set(raw.index) == ids
    return dict(zeros=scores, **{c:float(100*raw[c].mean()) for c in columns[1:]})


def loss_pair(previous, current, sessions):
    tokens = sorted(previous)
    assert previous.keys() == current.keys() and len(tokens) == 11989
    diffs = np.array([current[t] for t in tokens]) - np.array([previous[t] for t in tokens])
    labels, inv = np.unique([sessions[t] for t in tokens], return_inverse=True)
    totals = np.zeros((len(labels), len(LOSS)))
    np.add.at(totals, inv, diffs)
    counts = np.bincount(inv)
    weights = np.random.default_rng(20261213).multinomial(len(labels), np.full(len(labels), 1/len(labels)), 20000)
    interval = np.quantile((weights @ totals)/(weights @ counts)[:, None], [.025,.975], axis=0)
    return {metric:dict(delta=float(diffs[:,i].mean()), ci95=interval[:,i].tolist(),
                        sessions_lower=int((totals[:,i]<0).sum())) for i,metric in enumerate(LOSS)}


def main():
    info = read(STAGE/"loss/data.json")
    source = TASK.parent/"1127-batch4-edge-navsim-posttraining/selection/index/TEST.json"
    ids = {row[0] for row in read(source)}
    assert len(ids) == 12146
    candidate = read(RECORDS/"candidate.json")["epoch"]
    result = dict(status="PASS", selected_epoch=candidate, primary=[], comparisons=[])
    full = {e:[lookup(e, seed, old_baseline=(e == 4)) for seed in SEEDS] for e in (4,6,candidate)}
    selected_again = max((lookup(e, SEED) for e in (7,8)), key=lambda r: (r["epdms"],r["pdms"],r["epoch"]))
    assert candidate == selected_again["epoch"]
    cache = {}

    def with_details(row):
        key = row["acceptance"]
        if key not in cache:
            assert row["status"] == "PASS" and row["coverage"] == len(ids)
            cache[key] = dict(row, **check_scores(row, ids, info["navtest_sha"]))
        return cache[key]

    test_ids = {r[0] for r in read(STAGE/"loss/data/TEST.json")}
    baseline_loss = {}
    for rank in range(16):
        shard = read(STAGE/"loss/results"/f"rank-{rank:02}.json")
        baseline_loss.update({t:v[5] for t,v in shard["rows"].items() if t in test_ids})
    sessions = read(STAGE/"loss/data/sessions.json")
    for e in (6,7,8):
        row = dict(with_details(lookup(e, SEED)))
        if e == 6:
            row["test_loss"] = read(STAGE/"loss/summary.json")["TEST"]["means"][5]
        else:
            loss = read(Path(row["test_loss"]["source"]))
            assert loss["manifest"] == info["manifests"]["TEST.json"] and loss["coverage"] == len(test_ids)
            row["loss_change_from_6"] = loss_pair(baseline_loss, loss["rows"], sessions)
        result["primary"].append(row)
    for e in (4,6,candidate):
        runs = [with_details(r) for r in full[e]]
        if e >= 6:
            assert all("test_loss" not in r for r in runs[1:])
        result["comparisons"].append(dict(epoch=e, seeds=list(SEEDS), scores=runs,
              **{metric:fmean(r[metric] for r in runs) for metric in METRICS}))
    result["second_seed"] = [with_details(lookup(e, SEED+1)) for e in range(1,9)]
    assert all("test_loss" not in r for r in result["second_seed"])
    atomic(ROOT/"summary.json", result)
    print([(r["epoch"],r["pdms"],r["epdms"]) for r in result["comparisons"]])


if __name__ == "__main__":
    main()
