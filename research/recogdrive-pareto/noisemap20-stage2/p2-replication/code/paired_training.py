"""Audit the paired intervention on policy-dependent actions under identical latent innovations."""

import json
import argparse
from pathlib import Path
import numpy as np
from route import ARMS, SEEDS


def read(path):
    return json.loads(path.read_bytes())


def compare(src, dst, limit):
    a, b = read(src / "config.json"), read(dst / "config.json")
    diff = set(a) | set(b)
    dif = {k for k in diff if a.get(k) != b.get(k)}
    assert dif == {"floor", "code", "protocol"} and b["floor"] == 0.20
    same = np.zeros(4, dtype=int)
    switched = np.zeros((4, 2, 2), dtype=int)
    maxplan = maxscore = 0.0
    mismatch = np.zeros((4, 4), dtype=int)
    condition = np.zeros((4, 3), dtype=int)
    steps = 0
    for j in range(25, limit + 1, 25):
        file = f"step-{j:04}.npz"
        with np.load(src / file) as r, np.load(dst / file) as f:
            for k in ["idx", "step", "u", "eps", "innov"]:
                np.testing.assert_array_equal(r[k], f[k])
            if j == 25:
                for k in ["p", "before", "z", "q", "iw"]:
                    np.testing.assert_array_equal(r[k][0], f[k][0])
            match = r["z"] == f["z"]
            assert match[:, 3].all()
            same += match.sum(axis=(0, 2, 3))
            s, t = r["table"], f["table"]

            def plans(a):
                return a["plans"].reshape(25, 16, 4, 16, 8, 3).swapaxes(1, 2)

            maxplan = max(
                maxplan, float(np.max(np.abs(plans(r)[match] - plans(f)[match])))
            )
            maxscore = max(
                maxscore, float(np.abs(s[match][:, :7] - t[match][:, :7]).max())
            )
            for i, x in enumerate(
                [
                    s[..., 0] != t[..., 0],
                    s[..., 7] != t[..., 7],
                    s[..., 8] != t[..., 8],
                    (s[..., 0] >= 0.90) != (t[..., 0] >= 0.90),
                ]
            ):
                mismatch[:, i] += (x & match).sum((0, 2, 3))
            rstd = (s[..., 0] * s[..., 7]).std(-1)
            fstd = (t[..., 0] * t[..., 7]).std(-1)
            for p in range(2):
                for q in range(2):
                    switched[:, p, q] += (
                        ((rstd < 0.20) == p) & ((fstd < 0.20) == q)
                    ).sum((0, 2))
            for i, h in enumerate([rstd <= 1.0e-12, rstd < 0.20, fstd < 0.20]):
                condition[:, i] += h.sum((0, 2))
            steps += 25
    assert steps == limit and same[3] == limit * 256
    np.testing.assert_array_equal(switched.sum((1, 2)), np.full(4, limit * 16))
    assert maxplan < 0.002 and maxscore < 0.001 and not mismatch[:, 1:].any()
    return dict(
        model=a["name"],
        seed=a["seed"],
        steps=steps,
        slots_per_arm=steps * 256,
        common=same.tolist(),
        changed_values=mismatch.tolist(),
        max_plan=maxplan,
        max_score=maxscore,
        below_threshold_both=switched.tolist(),
        constant_low_and_intervention=condition.tolist(),
    )


def main(root, limit, models, seeds):
    assert limit % 25 == 0
    data = []
    for k in models:
        for s in seeds:
            rec = compare(root / "relative" / k / str(s), root / "bounded" / k / str(s), limit)
            data.append(rec)
            print(k, s, rec["common"], rec["max_plan"], rec["max_score"], flush=True)
    out = dict(
        arms=ARMS, rows=data, comparisons=["PDMS", "F", "execution", "threshold90"]
    )
    if len(data) == 6:
        (root / f"paired-{limit}.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--limit", type=int, default=1600)
    p.add_argument("--models", nargs="+", default=["D0", "neg"])
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    main(**vars(p.parse_args()))
