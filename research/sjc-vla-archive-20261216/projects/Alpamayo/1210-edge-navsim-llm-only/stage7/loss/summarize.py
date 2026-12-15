"""Validate scene coverage and compare paired losses across saved epochs."""
from pathlib import Path

import numpy as np

from poollib.common import atomic, read, sha

ROOT = Path(__file__).resolve().parent
FIELDS = ("future_traj_ce", "expert_diffusion", "joint")


def statistics_for_split(values, sessions):
    count, epochs, _ = values.shape
    assert epochs == 6 and np.isfinite(values).all() and (values >= 0).all()
    values = np.concatenate([values, values.sum(axis=2, keepdims=True)], axis=2)
    mean = values.mean(axis=0)
    labels, groups = np.unique(sessions, return_inverse=True)
    counts = np.bincount(groups)
    totals = np.zeros((len(labels), epochs, len(FIELDS)))
    np.add.at(totals, groups, values)
    # Resample whole recording sessions, weighting each draw by its scene count.
    rng = np.random.default_rng(20261213)
    weights = rng.multinomial(len(labels), np.full(len(labels), 1 / len(labels)), 20000)
    draws = (weights @ totals.reshape(len(labels), -1)).reshape(-1, epochs, len(FIELDS))
    draws /= (weights @ counts)[:, None, None]
    changes = {}
    for before in range(epochs - 1):
        for after in range(before + 1, epochs):
            diff = draws[:, after] - draws[:, before]
            bounds = np.quantile(diff, [.025, .975], axis=0)
            changes[f"{before+1}_to_{after+1}"] = {
                name: dict(delta=float(mean[after, i] - mean[before, i]),
                           ci95=bounds[:, i].tolist(),
                           sessions_lower=int((totals[:, after, i] < totals[:, before, i]).sum()))
                for i, name in enumerate(FIELDS)}
    return dict(count=count, sessions=len(labels),
                means=[dict(zip(FIELDS, row.tolist())) for row in mean], paired=changes)


def main():
    data = read(ROOT / "data.json")
    for name, expected in data["manifests"].items():
        assert sha(ROOT / "data" / name) == expected
    sessions = read(ROOT / "data/sessions.json")
    subsets = {name: [r[0] for r in read(ROOT / "data" / f"{name}.json")]
               for name in ("TEST", "TRAIN_PROBE")}
    assert set(subsets["TEST"]).isdisjoint(subsets["TRAIN_PROBE"])
    order = subsets["TEST"] + subsets["TRAIN_PROBE"]
    assert len(set(order)) == len(order) == len(sessions) == data["navtest"] + data["train_probe"]
    rows = {}
    for rank in range(16):
        shard = read(ROOT / "results" / f"rank-{rank:02}.json")
        assert (shard["status"], shard["rank"], shard["world"]) == ("PASS", rank, 16)
        assert shard["fields"] == list(FIELDS[:2]) and shard["paired_native_check"]
        assert list(shard["rows"]) == order[rank::16]
        rows.update(shard["rows"])
    smoke = read(ROOT / "dsw/rank-00.json")
    errors = [np.abs(np.array(rows[token]) - values) for token, values in smoke["rows"].items()]
    max_diff = float(np.max(errors))
    assert max_diff < 1e-5, max_diff
    result = dict(status="PASS", epochs=list(range(1, 7)), steps=[1585*i for i in range(1,7)],
                  dsw_max_diff=max_diff, seed_rule="sha256(s7-loss:<token>)[:8] big endian",
                  draws_per_scene=1, paired_session_bootstrap=20000,
                  bootstrap_seed=20261213, manifest_sha=sha(ROOT / "data.json"))
    for name, tokens in subsets.items():
        values = np.array([rows[t] for t in tokens])
        assert values.shape == (len(tokens), 6, 2)
        result[name] = statistics_for_split(values, [sessions[t] for t in tokens])
        print(name, result[name]["count"], result[name]["sessions"])
        for epoch, row in enumerate(result[name]["means"], 1):
            print(epoch, {key: round(num, 6) for key, num in row.items()})
        for pair in ["3_to_6","4_to_6","5_to_6"]:
            print(pair, result[name]["paired"][pair])
    atomic(ROOT / "summary.json", result)


if __name__ == "__main__":
    main()
