"""Paired effects of the objective. Each input must be the output of one fresh training run."""
from pathlib import Path
import argparse

import numpy as np
from panels import outcomes, paired, read, CHECKS, ARMS, SEEDS
from held_policy import sha, load_json, write_json, KEYS, BANK


def fetch(root, fold):
    file = root / (fold + ".npz")
    info = load_json(file.with_suffix(".json"))
    assert info["file"] == sha(file)
    assert info["keys"] == list(KEYS) and info["steps"] == list(CHECKS)
    assert info["seeds"] == list(SEEDS) and info["arms"] == list(ARMS)
    with np.load(file, allow_pickle=False) as data:
        return info, dict(data)


def changed(z, y, diff):
    result = {}
    for ai, arm in enumerate(ARMS):
        result[arm] = {}
        for si, seed in enumerate(SEEDS):
            delta = diff[:, si, -1, ai]
            switch = z[:, si, -1, ai]
            execution = y[:, si, -1, ai]
            assert np.max(np.abs(delta[~switch]), initial=0.0) < 1.0e-5
            result[arm][str(seed)] = dict(
                switch=int(switch.sum()),
                execution=int(execution.sum()),
                win=int((delta > 1.0e-6).sum()),
                loss=int((delta < -1.0e-6).sum()),
                large_win=int((delta > 0.02).sum()),
                large_loss=int((delta < -0.02).sum()),
                tie=int((abs(delta) <= 1.0e-6).sum()),
            )
    return result


def contrast(left, right, fold, dest):
    a, first = fetch(left, fold)
    b, second = fetch(right, fold)
    bank = read(BANK / (fold + "-137.npz"))
    assert bank["token"].tolist() == (BANK / (fold + ".txt")).read_text().splitlines()
    assert a["single_calls"] == b["single_calls"] == len(bank["log"]) * 144
    for k in ["eps", "x", "b", "u"]:
        np.testing.assert_array_equal(first[k], second[k])
    for k in ["prob", "z"]:
        np.testing.assert_array_equal(first[k][:, :, 0], second[k][:, :, 0])
    # Independent hardware evaluations can differ in the last bits. Retain
    # both unrounded results and check *all* matching requests at all steps.
    common = first["z"] == second["z"]
    plan = np.abs(first["plan"][common] - second["plan"][common])
    score = np.abs(first["score"][common] - second["score"][common])
    assert plan.max() < 1e-5 and score.max() < 1e-6
    assert not score[:, [1, 2, 4, 5, 6, 7, 8]].any()
    for threshold in (0.8, 0.9):
        np.testing.assert_array_equal(first["score"][common][:, 0] >= threshold,
                                      second["score"][common][:, 0] >= threshold)
    audit = dict(count=int(common.sum()), max_coordinate=float(plan.max()),
                 max_component=score.max(0).tolist(), threshold_flips=0)
    for i, name in enumerate(["top1", "soft"]):
        arrays = []
        for d in [first, second]:
            v = d["score"][..., i, :]
            selected = d["z"][..., i]
            arrays.append((outcomes(v, selected, d["prob"]), selected, v[..., 8]))
        (x, z0, y0), (y, z1, y1) = arrays
        diff = {k: y[k].astype(float) - x[k].astype(float) for k in x}
        diff["requests_differ"] = z0 != z1
        diff["executions_differ"] = y0 != y1
        result = paired(diff, bank["log"])
        result["end_counts"] = changed(z0 != z1, y0 != y1, diff["R"])
        result["common_requests"] = audit
        result["paired_hashes"] = [a["file"], b["file"]]
        for k in ARMS:
            assert all(abs(v[0]) < 1e-6 for v in result["arms"][k]["log_equal"].values())
        write_json(dest / f"{fold}-contrast-{name}.json", result)
        print(
            fold,
            name,
            [round(t["last"]["R"]["mean"] * 100, 4) for t in result["arms"].values()],
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("fixed", type=Path)
    parser.add_argument("relative", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    args.dest.mkdir(exist_ok=True, parents=True)
    for f in ["cal", "eval"]:
        contrast(args.fixed, args.relative, f, args.dest)
