"""Compute paired gains on the saved 256-scene, four-key panel. CPU, no simulator."""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "noisemap20-stage1/p1-value/50"
SPEC = importlib.util.spec_from_file_location(
    "paired_audit", HERE.parent / "noisemap20-intent-attribution/audit.py")
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


def decompose(old, new, logs):
    s0, f0, h0 = old
    s1, f1, h1 = new
    w0, w1 = f0 & h0, f1 & h1
    delta = s1-s0
    rows = {"new_W_gain": w1*delta, "new_pass_miss_gain": (f1 & ~h1)*delta,
            "new_fail_gain": (~f1)*delta, "not_both_W_gain": (~(w0 & w1))*delta,
            "delta_W90": (w1 & (s1 >= .90))*1.0 - (w0 & (s0 >= .90))*1.0}
    np.testing.assert_allclose(rows["new_W_gain"] + rows["new_pass_miss_gain"] +
                               rows["new_fail_gain"], delta)
    values = audit.paired(old, new, logs)
    values.update(audit.summary(rows, logs))
    np.testing.assert_allclose(values["delta_S"][0], values["pass_hit_11_delta_S"][0] +
                               values["not_both_W_gain"][0], atol=1e-7)
    return values


def evaluate(path, design):
    checkpoint = json.loads((DATA / "additional-checkpoints.json").read_text())
    published = json.loads((HERE / "evidence.json").read_text())["epoch50"]["natural256"]
    with np.load(path, allow_pickle=False) as d:
        names = d["names"].tolist()
        n = len(names)
        np.testing.assert_array_equal(d["keys"], [701, 709, 719, 727])
        assert n == len(checkpoint) and dict(zip(names, d["sha"].tolist())) == checkpoint
        ids, fold, turn = d["parts"].T
        m = (fold == 2) & (turn == 0)
        assert m.sum() == len(np.unique(ids[m])) == 256
        logs = np.load(design / "group.npy", allow_pickle=False)[ids[m]]
        split = np.load(design / "split.npy", allow_pickle=False)[ids[m]]
        assert (split == 1).all() and len(np.unique(logs)) == 13
        s = d["score"].reshape(512, n, 4, 7)[m].astype(float)
        y = d["y"].reshape(512, n, 4)[m]
        f = d["F"].reshape(512, n, 4)[m].astype(bool)
        z = d["choices"].T[m]
        assert z.shape == (256, n)
    audit.validate(s, f, y)
    def get(i):
        assert np.isin(z[:, i], range(8)).all()
        return s[:, i, :, 0], f[:, i], y[:, i] == z[:, i, None]
    results = {}
    for name, ref in published.items():
        i, j = names.index(ref["reference"]), names.index(name)
        same = z[:, i] == z[:, j]
        np.testing.assert_allclose(s[same, i], s[same, j], atol=1e-6, rtol=0)
        np.testing.assert_array_equal(y[same, i], y[same, j])
        row = decompose(get(i), get(j), logs)
        for key, expected in [("delta_S", ref["delta_S"]), ("delta_pass_hit", ref["delta_W"]),
                              ("delta_hit_R", ref["observed_with_log_CI"]["hit_R"][0]),
                              ("delta_W90", ref["observed_with_log_CI"]["hit90"][0])]:
            np.testing.assert_allclose(row[key][0], expected, atol=2e-5, rtol=0)
        for metric, bound in [("pass_hit_11_delta_S", "both_W_S_contribution_bounds"),
                              ("new_W_gain", "new_W_S_contribution_bounds")]:
            lo, hi = ref[bound]
            assert lo-2e-5 <= row[metric][0] <= hi+2e-5
        results[name] = dict(reference=ref["reference"], metrics=row)
    return results


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("p1", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    data = evaluate(args.p1 / "value-study/50/extended/replay.npz", args.p1 / "design")
    with args.out.open("x", encoding="utf-8") as out:
        json.dump(data, out, indent=2, allow_nan=False)
        out.write("\n")
