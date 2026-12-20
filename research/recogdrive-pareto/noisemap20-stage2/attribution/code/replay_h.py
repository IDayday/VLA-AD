"""Original polygon replay of every H deployment, including the extra single-demo baselines."""

from pathlib import Path
import argparse
import json
import numpy as np
from audit import validate
from choice import METHODS
from boundary import ROOT, replay_original, file_sha, flags
from evaluate_matched import panels
import test_panel as test

BASE = ["D0", "D0freq", "D0hr", "FullR", "FullFP", "B", "A", "IL", "VR", "V"]
NAMES = BASE + list(METHODS)


def read(path):
    with np.load(path) as a:
        return dict(a)


def plans(root, e, fold, d):
    w = ROOT / "value-study"
    t = w / "transfer" / str(e)
    p = root / "plans"
    n = len(d["ids"])
    truth = {}
    out = {}
    if fold == 0:
        v = w / str(e) / "extended"
        model = read(v / "fresh.npz")
        labels = read(v / "replay.npz")
        for field in ("names", "parts", "choices", "keys"):
            np.testing.assert_array_equal(model[field], labels[field])
        ids, f, a = model["parts"].T
        j = np.flatnonzero((f == 2) & (a == 0))
        np.testing.assert_array_equal(ids[j], d["ids"])
        np.testing.assert_array_equal(model["keys"], d["keys"])
        s = np.concatenate(
            [labels["score"], labels["F"][..., None], labels["y"][..., None]], -1
        )
        for name in BASE:
            if name not in ("D0freq", "A", "IL"):
                k = model["names"].tolist().index(name)
                out[name] = dict(
                    ids=ids[j],
                    keys=model["keys"],
                    z=model["choices"][k, j],
                    p=model["plans"][k, j],
                    sha=model["sha"][k],
                )
                truth[name] = s[j, 4 * k : 4 * k + 4]
            elif name == "D0freq":
                r = read(t / "four/D0freq.npz")
                np.testing.assert_array_equal(r["ids"], ids)
                out[name] = dict(
                    ids=r["ids"][j],
                    keys=r["keys"],
                    z=r["z"][j],
                    p=r["p"][j],
                    sha=r["sha"],
                )
            else:
                out[name] = read(p / (name + ".npz"))
    else:
        raw = read(t / "private.npz")
        np.testing.assert_array_equal(raw["ids"], d["ids"])
        for name in BASE:
            if name in test.NAMES:
                k = test.NAMES.index(name)
                r = read(t / (name + ".npz"))
                np.testing.assert_array_equal(r["z"], raw["z"][k])
                truth[name] = np.concatenate(
                    [raw["s"][k], raw["F"][k, ..., None], raw["y"][k, ..., None]], -1
                )
            else:
                r = read(t / "large" / name / "D0.npz")
            out[name] = r
    for name, item in out.items():
        np.testing.assert_array_equal(item["ids"], d["ids"])
        np.testing.assert_array_equal(item["keys"], d["keys"])
        assert item["p"].shape == (n, len(d["keys"]), 8, 3)
        if name in ("B", "A", "IL"):
            assert np.all(item["z"] == -1)
        else:
            assert np.isin(item["z"], range(8)).all()
    return out, truth


def join(root, d, fold, base, world):
    parts = []
    for rank in range(world):
        a = read(root / "plans" / f"p{fold}-{rank}.npz")
        assert a["world"] == world and a["sha"] == base["D0"]["sha"]
        assert a["code"] == file_sha(Path(__file__).with_name("deploy_h.py"))
        assert a["choice"] == file_sha(Path(__file__).with_name("choice.py"))
        assert a["heads"] == file_sha(root / "heads/fit.json")
        np.testing.assert_array_equal(d["keys"], a["keys"])
        np.testing.assert_array_equal(a["seq"], np.arange(rank, len(d["ids"]), world))
        parts.append(a)
    idx = np.concatenate([v["seq"] for v in parts]).argsort()

    def merge(key):
        return np.concatenate([a[key] for a in parts])[idx]

    np.testing.assert_array_equal(merge("ids"), d["ids"])
    q = merge("z")
    for j, k in enumerate(("D0", "FullFP")):
        np.testing.assert_array_equal(q[:, j], base[k]["z"])
    proposals = merge("p")
    for j, name in enumerate(METHODS):
        base[name] = dict(z=q[:, 2 + j], p=proposals[:, j], sha=base["D0"]["sha"])
    bad = merge("bad")
    return dict(
        heads=file_sha(root / "heads/fit.json"),
        same_route_max_abs=max(float(a["err"]) for a in parts),
        checks=sum(int(a["checks"]) for a in parts),
        order_violation=bad.mean((0, 1)).tolist(),
        order_any=float(bad.any(-1).mean()),
    )


def score(root, epoch, world, workers):
    width = json.loads((root / "width.json").read_bytes())
    assert width["code"] == file_sha(Path(__file__).with_name("boundary.py"))
    proof = []
    for fold, d in enumerate(panels(epoch)):
        dst = root / f"outcomes-{fold}.npz"
        old, checks = plans(root, epoch, fold, d)
        summary = join(root, d, fold, old, world)
        req, p = [
            np.stack([old[name][k] for name in NAMES], axis=1) for k in ("z", "p")
        ]
        ids = d["ids"]
        groups = np.load(ROOT / "design/group.npy")[ids]
        n = len(ids)
        calls = n * len(d["keys"])
        assert np.isfinite(p).all() and calls == [1024, 1984][fold]
        if dst.exists():
            prior = read(dst)
            for k, v in dict(ids=ids, keys=d["keys"], z=req, p=p, names=NAMES).items():
                np.testing.assert_array_equal(prior[k], v)
            lab, geo = prior["y"], prior["geo"]
            assert prior["code"] == file_sha(Path(__file__))
        else:
            lab, geo = replay_original(ids, p, workers)
        validate(lab[..., :7], lab[..., 7].astype(bool), lab[..., 8])
        np.testing.assert_array_equal(lab[..., 8], geo[..., 4])
        for name, ref in checks.items():
            np.testing.assert_allclose(
                ref, lab[:, NAMES.index(name)], rtol=0, atol=1.0e-6
            )
        for i, name in enumerate(NAMES):
            if name in ("B", "A", "IL"):
                continue
            for j in range(i):
                if NAMES[j] in ("B", "A", "IL"):
                    continue
                mask = req[:, i] == req[:, j]
                if mask.any():
                    np.testing.assert_allclose(
                        p[mask, i], p[mask, j], atol=2.0e-4, rtol=0
                    )
                    np.testing.assert_allclose(
                        lab[mask, i], lab[mask, j], atol=1e-6, rtol=0
                    )
        if not dst.exists():
            with dst.with_suffix(".tmp").open("wb") as f:
                np.savez(
                    f,
                    ids=ids,
                    logs=groups,
                    keys=d["keys"],
                    z=req,
                    p=p,
                    names=NAMES,
                    y=lab,
                    geo=geo,
                    border=flags(geo, width["width"]),
                    code=file_sha(Path(__file__)),
                )
            dst.with_suffix(".tmp").replace(dst)
        summary.update(
            frames=n,
            logs=len(set(groups)),
            keys=d["keys"].tolist(),
            calls_generated_H=4 * calls,
            calls_generated_control=0 if fold else 2 * calls,
            replay=len(NAMES) * calls,
            checks_old=list(checks),
            weights={n: str(old[n]["sha"]) for n in NAMES},
            outcome=file_sha(dst),
        )
        print(fold, n, summary["same_route_max_abs"], flush=True)
        proof.append(summary)
    (root / "direct-checks.json").write_text(json.dumps(proof, indent=2) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--epoch", type=int, default=50)
    ap.add_argument("--world", type=int, default=8)
    ap.add_argument("--workers", type=int, default=20)
    score(**vars(ap.parse_args()))
