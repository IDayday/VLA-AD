"""Transfer the locked 8192-frame value rules, without fitting on the new panel."""
import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np

import one
import test_panel as panel
from four import load

NAMES = ("FullR", "FullFP", "HighR", "HighFP")


def produce(src, epoch, name):
    import torch
    import intent_model
    import solo

    assert name in NAMES
    kind = "high" if name.startswith("High") else "full"
    base = "High" if kind == "high" else "D0"
    folder = panel.BASE / "route-value" / str(epoch) / kind
    proof = json.loads(
        (panel.HIGH / "matched" / str(epoch) / "verified.json").read_text()
    )[kind]
    members = solo.load_readouts(folder, proof["frozen"])
    old = load(src / (base + ".npz"))
    assert old["sha"] == proof["archive"]
    calls = []

    def decision(model, x):
        original, pick, vals = solo.decide(model, x, members, name.endswith("FP"))
        calls.append((original, pick))
        return torch.nn.functional.one_hot(
            torch.tensor([pick], device="cuda"), 8
        ).float()

    out = src / "large" / name
    out.mkdir(parents=True, exist_ok=True)
    with patch.object(intent_model, "route", decision):
        panel.generate(out, base, epoch)
    new = load(out / (base + ".npz"))
    assert new["sha"] == old["sha"]
    np.testing.assert_array_equal(old["z"], np.array(calls)[:, 0])
    np.testing.assert_array_equal(new["z"], np.array(calls)[:, 1])
    np.testing.assert_array_equal(old["keys"], new["keys"])
    print("validation choices checked", name, len(calls))


def score(src, epoch, workers):
    from original import sc, original, compare
    from followup import write

    old = load(src / "private.npz")
    meta = json.loads((src / "panel.json").read_text())
    assert meta["epoch"] == epoch and meta["names"] == list(panel.NAMES)
    ids, g = panel.design()
    np.testing.assert_array_equal(ids, old["ids"])
    checks = {}
    additions = []
    for tag in NAMES:
        name = "High" if tag.startswith("High") else "D0"
        old_plan = load(src / (name + ".npz"))
        d = load(src / "large" / tag / (name + ".npz"))
        assert d["epoch"] == epoch and d["name"] == name and d["sha"] == old_plan["sha"]
        np.testing.assert_array_equal(d["keys"], panel.KEYS)
        np.testing.assert_array_equal(d["ids"], ids)
        np.testing.assert_array_equal(d["z"], d["raw"].argmax(1))
        keep = d["z"] == old_plan["z"]
        err = float(abs(d["p"][keep] - old_plan["p"][keep]).max())
        assert keep.any() and err < 1e-5
        checks[tag] = dict(
            checkpoint=d["sha"].item(), same=int(keep.sum()), max_error=err
        )
        additions.append(d)
    p = np.concatenate([d["p"] for d in additions], axis=1)
    assert p.shape == (992, 8, 8, 3)
    with mp.get_context("fork").Pool(workers, initializer=sc.replay.init) as pool:
        ref = original(pool, ids, p)
        fast = pool.map(sc.work, zip(ids, p), chunksize=2)
    parity = compare(ref, tuple(np.stack(v) for v in list(zip(*fast))[:3]))
    assert parity["calls"] == 7936
    names = list(panel.NAMES) + list(NAMES)
    z = np.vstack([old["z"]] + [v["z"][None] for v in additions])
    s, F, y = [
        np.concatenate([old[key], v.reshape(992, 4, 2, *v.shape[2:]).swapaxes(0, 1)])
        for key, v in zip(["s", "F", "y"], ref)
    ]
    result = dict(
        epoch=epoch, keys=panel.KEYS, replay=parity, checks=checks, comparisons={}
    )
    for name in ("D0", "High", "D0freq", "B", "IL"):
        ix = [names.index(k) for k in (name, *NAMES)]
        block = one.aggregate(s[ix], F[ix], y[ix], z[ix], [names[i] for i in ix], g)
        np.testing.assert_allclose(
            block["models"][name]["level"]["R"],
            meta["summary"]["models"][name]["level"]["R"],
        )
        result["comparisons"][name] = block
    write(src / "large" / "results.json", result)
    print("done", epoch, parity)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("epoch", type=int)
    p.add_argument("task", choices=(*NAMES, "score"))
    p.add_argument("--workers", type=int, default=24)
    a = p.parse_args()
    if a.task == "score":
        score(a.out, a.epoch, a.workers)
    else:
        produce(a.out, a.epoch, a.task)
