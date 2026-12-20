"""Assess a single precommitted category per frame on independent draw tables."""

import argparse
from pathlib import Path
import numpy as np
from held_contrasts import measure, policy, ARMS, MODELS, bootstrap, ROOT, METRICS
from gather_dm import record, sha, read


def panel(out, folder, fold, keys, n):
    fitted = read(out / "predicted.json")
    assert len(fitted) == 4
    groups = np.load(ROOT / "design/group.npy")
    split = np.load(ROOT / "design/split.npy")
    with np.load(out / "context.npz") as c:
        tests = c["tests"]
        fit = c["ids"]
        ix = slice(0, 256) if fold == 2 else slice(256, 876)
        ids = tests[ix]
        prior = c["test"][ix, -8:].astype(float)
    labels, rev = np.unique(groups[ids], return_inverse=True)
    assert (
        len(labels) == {256: 13, 620: 31}[n]
        and len(set(ids)) == len(ids) == n
        and (split[ids] == 1).all()
    )
    assert not set(labels) & set(groups[fit])
    proj = np.eye(len(labels))[rev] / np.bincount(rev)
    ci = bootstrap(len(labels))
    result = dict(frames=n, logs=len(labels), metrics=METRICS, keys=keys)
    allz = {}
    for model in MODELS:
        with np.load(folder / model / "scored.npz") as raw:
            order = np.argsort(raw["idx"])
            take = order[np.searchsorted(raw["idx"][order], ids)]
            np.testing.assert_array_equal(raw["idx"][take], ids)
            assert (raw["fold"][take] == fold).all()
            if model == "D0":
                np.testing.assert_allclose(prior, raw["pi"][take], atol=2e-6, rtol=0)
                prior = raw["pi"][take].astype(float)
            km = np.isin(raw["keys"], keys)
            assert km.sum() == 2 and raw["score"].shape[-3:] == (8, 16, 7)
            table = measure(raw, km)[take]

        def effect(z):
            assert z.shape == (3, 4, n) and z.min() >= 0 and z.max() < 8
            point = table[np.arange(n), z]
            return np.einsum("safm,fl->aslm", point, proj, optimize=True)

        train = ROOT / "route-repeat/relative"
        start = policy(train, model, 0, prior).argmax(-1)
        learned = policy(train, model, 1600, prior).argmax(-1)
        actions = dict(start=start, policy=learned)
        for scope in ("full", "prob"):
            p = out / f"action-{scope}-{model}.npz"
            assert [
                a["output"]
                for a in fitted
                if a["model"] == model and a["scope"] == scope
            ] == [sha(p)]
            with np.load(p) as f:
                np.testing.assert_array_equal(f["ids"], tests)
                z = f["z"][:, :, ix]
                np.testing.assert_array_equal(z, f["pred"][:, :, ix, :, 0].argmax(-1))
                actions[scope] = z
        values = {name: effect(a) for name, a in actions.items()}
        allz[model] = values
        stats = {}
        for scope in ("full", "prob"):
            data = {}
            for i, arm in enumerate(ARMS):
                y = values[scope][i]
                row = dict(
                    level=ci(y),
                    seeds=(100 * y.mean(1)).tolist(),
                    vs_start=ci(y - values["start"][i]),
                    vs_policy=ci(y - values["policy"][i]),
                    vs_iid=ci(y - values[scope][0]),
                    changed_pct=100
                    * float(
                        (
                            (actions[scope][:, i] != start[:, i]).astype(float) @ proj
                        ).mean()
                    ),
                )
                if scope == "full":
                    row["vs_prob"] = ci(y - values["prob"][i])
                data[arm] = row
            stats[scope] = data
        stats["start"] = ci(values["start"][0])
        stats["policy"] = {a: ci(values["policy"][j]) for j, a in enumerate(ARMS)}
        result[model] = stats
    result["cross"] = {}
    for scope in ("full", "prob"):
        d = allz["D0"][scope] - allz["neg"][scope]
        result["cross"][scope] = {
            arm: dict(gap=ci(d[j]), interaction=ci(d[j] - d[0]))
            for j, arm in enumerate(ARMS)
        }
    v = result["D0"]["full"]["balanced"]
    result["criterion"] = all(v[k]["R"][1] > 0 for k in ["vs_iid", "vs_start"])
    print(
        n,
        result["criterion"],
        *[
            np.round(v[k]["R"], 3)
            for k in ("level", "vs_iid", "vs_start", "vs_policy", "vs_prob")
        ],
    )
    record(out / f"panel-{n}.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    opt = p.parse_args()
    panel(opt.out, ROOT / "route-repeat/extra100/extra", 3, [383113, 383117], 620)
    panel(opt.out, ROOT / "bridge/100", 2, [91, 137], 256)
