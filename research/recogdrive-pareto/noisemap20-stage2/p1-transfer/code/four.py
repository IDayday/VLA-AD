"""Run the unchanged training-prior rule on the original 512 scenes and four keys."""
import argparse
import json
import multiprocessing as mp
from pathlib import Path
from unittest.mock import patch

import numpy as np
import one
import test_panel as panel

ARMS = ("D0", "D10")


def load(p):
    with np.load(p, allow_pickle=False) as d:
        return dict(d)


def generate(out, arm, epoch):
    import curve

    def design():
        _, parts = curve.cohort()
        ids = np.array(parts)[:, 0]
        assert ids.shape == (512,) and len(np.unique(ids)) == 512
        return ids, None

    out.mkdir(parents=True, exist_ok=True)
    with patch.object(panel, "KEYS", one.KEYS), patch.object(panel, "design", design):
        panel.generate(out, arm + "freq", epoch)


def score(out, epoch, workers):
    from original import sc, original, compare
    from followup import write

    src = panel.BASE / "value-study" / str(epoch) / "fresh"
    a, b = [load(src / (x + ".npz")) for x in ["fresh", "replay"]]
    for k in ("parts", "names", "sha", "choices", "keys"):
        np.testing.assert_array_equal(a[k], b[k])
    np.testing.assert_array_equal(a["keys"], one.KEYS)
    idx, fold, turn = a["parts"].T
    assert len(np.unique(idx)) == 512
    assert (np.load(panel.BASE / "design/split.npy")[idx] == 1).all()
    np.testing.assert_array_equal(a["tokens"], [sc.rows[i]["token"] for i in idx])
    f, h, offset = panel.shift(epoch)
    baseline = a["names"].tolist()
    extra = []
    table = dict(epoch=epoch, keys=one.KEYS, offset=offset.tolist(), checks={})
    for arm in ARMS:
        tag = arm + "freq"
        j = baseline.index(arm)
        d = load(out / (tag + ".npz"))
        assert d["epoch"] == epoch and d["sha"] == a["sha"][j] and d["name"] == tag
        np.testing.assert_array_equal(d["ids"], idx)
        np.testing.assert_array_equal(d["keys"], one.KEYS)
        np.testing.assert_allclose(d["offset"], offset, atol=1e-10, rtol=1e-10)
        np.testing.assert_array_equal(d["raw"].argmax(1), a["choices"][j])
        np.testing.assert_array_equal((d["raw"] + offset.astype("f")).argmax(1), d["z"])
        same = d["z"] == a["choices"][j]
        err = float(abs(d["p"][same] - a["plans"][j, same]).max())
        assert same.any() and err < 1e-5
        table["checks"][tag] = dict(
            checkpoint=d["sha"].item(), same=int(same.sum()), max_error=err
        )
        extra.append(d)
    p = np.concatenate([v["p"] for v in extra], axis=1)
    with mp.get_context("fork").Pool(workers, initializer=sc.replay.init) as pool:
        ref = original(pool, idx, p)
        fast = pool.map(sc.work, zip(idx, p), chunksize=2)
    table["replay"] = compare(ref, tuple(np.stack(v) for v in list(zip(*fast))[:3]))
    assert table["replay"]["calls"] == 4096
    names = baseline + [arm + "freq" for arm in ARMS]
    z = np.vstack([a["choices"]] + [v["z"][None] for v in extra])
    s, F, y = [
        np.concatenate([b[k], v], axis=1)
        .reshape(len(idx), len(names), 4, *v.shape[2:])
        .swapaxes(0, 1)
        for k, v in zip(["score", "F", "y"], ref)
    ]
    target = json.loads((src / "one.json").read_text())
    for i, t, tag in [
        (1, 0, "dev"),
        (1, 1, "dev_turn"),
        (2, 0, "natural"),
        (2, 1, "turn"),
    ]:
        use = (fold == i) & (turn == t)
        report = one.aggregate(
            s[:, use], F[:, use], y[:, use], z[:, use], names, sc.group[idx[use]]
        )
        models = report["models"]
        for base in baseline:
            for k, v in models[base]["level"].items():
                np.testing.assert_allclose(
                    v, target[tag]["models"][base]["level"][k], atol=1e-9
                )
        report["models"] = {k: models[k] for k in ("D0freq", "D10freq")}
        for j, arm in enumerate(ARMS):
            ix = [len(baseline) + j, baseline.index(arm + "hr")]
            q = one.aggregate(
                s[ix][:, use],
                F[ix][:, use],
                y[ix][:, use],
                z[ix][:, use],
                [names[r] for r in ix],
                sc.group[idx[use]],
            )
            report["models"][arm + "freq"]["hr_minus_freq"] = q["models"][arm + "hr"][
                "vs_first"
            ]
        table[tag] = report
    write(out / "four-keys.json", table)
    print(epoch, table["checks"], table["replay"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("epoch", type=int)
    p.add_argument("task", choices=(*ARMS, "score"))
    p.add_argument("--workers", type=int, default=24)
    a = p.parse_args()
    if a.task == "score":
        score(a.out, a.epoch, a.workers)
    else:
        generate(a.out, a.task, a.epoch)
