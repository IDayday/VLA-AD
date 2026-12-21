"""Aggregate scores only. Run after replay, never imported into the planner."""

import json
import os
import sys
from pathlib import Path

import numpy as np

P = Path(os.environ["P"])
sys.path.insert(0, str(P / "noisemap20-selector"))
from replay import ci_fn, metrics

out = Path(os.environ["OUT"])
p1 = Path(os.environ["P1"])


def publish(name, d):
    with (out / f"{name}.json").open("x") as f:
        json.dump(d, f, indent=1, allow_nan=False)
        f.write("\n")


def compare(ci, a, b):
    diff = a["S"] - b["S"]
    return ci(
        {k: a[k] * 1.0 - b[k] for k in a if k in b}
        | dict(gained=diff.clip(min=0), given_back=(-diff).clip(min=0))
    )


def info(y, z):
    s = y[..., 0]
    return metrics(y, z) | dict(
        zero=s == 0, low60=s < 0.60, S90=s >= 0.90, comfort=y[..., 5], DDC=y[..., 6]
    )


def history(y, old):
    new = metrics(y, np.arange(8))["W90"].astype(bool)
    w = metrics(old, np.arange(8))["W90"].astype(bool)
    n = w.shape[1]
    same = new[:, :n]
    other = new.sum(1, keepdims=True) > same.astype(int)
    fresh = new[:, 2:].any(1, keepdims=True)

    def count(mask, rare):
        base = w & mask
        lost = base & ~same
        f = y[:, :n, ..., 7] > 0
        correct = y[:, :n, ..., 8] == np.arange(8)
        total = lambda x: int(x.sum())
        a = dict(
            old=total(base),
            kept=total(base & same),
            lost=total(lost),
            recovered_other_key=total(lost & other),
            lost_failed=total(lost & ~f),
            lost_wrong=total(lost & f & ~correct),
            lost_under90=total(lost & f & correct),
        )
        if not rare:
            a.update(added=total(same & ~w & mask), now=total(same & mask))
        if n == 2:
            a.update(recovered_six=total(lost & fresh))
        assert a["old"] == a["kept"] + a["lost"]
        assert a["lost"] == a["lost_failed"] + a["lost_wrong"] + a["lost_under90"]
        return a

    def one(mask):
        return dict(
            all=count(mask, False),
            rare=count(mask & (w.sum(1, keepdims=True) == 1), True),
        )

    return dict(total=one(True), by_request=[one(np.arange(8) == k) for k in range(8)])


def coverage(part):
    with np.load(out / part / "scores.npz") as f:
        d = dict(f)
    ids = d["row"]
    j = int(part == "extra")
    src = p1 / "attribution/e50/g19/eval/60/G0"
    with np.load(src / f"score-{j}.npz") as old:
        ix = np.argsort(old["ids"])[np.searchsorted(np.sort(old["ids"]), ids)]
        np.testing.assert_array_equal(old["ids"][ix], ids)
        g0 = old["y"][ix, :16].reshape(len(ids), 2, 8, 9)
    assert metrics(g0, np.arange(8))["W90"].sum() == [567, 3049][j]
    logs = np.load(p1 / "design/group.npy")[ids]
    sup = np.load(p1 / "design/support.npy")[ids].astype(bool)
    n = sup.sum(1)
    assert min(n) >= 1
    ci = ci_fn(logs)
    use = n >= 2
    c2 = ci_fn(logs[use])
    ys = {m: y for (_, m), y in zip(d["arms"], d["y"].swapaxes(0, 1))}
    res = dict(
        frames=len(ids),
        logs=len(set(logs)),
        multi_frames=int(use.sum()),
        keys=d["keys"].tolist(),
        multi_logs=len(set(logs[use])),
        weights=json.loads(str(d["sig"])),
        max_batch_error=float(d["checks"].max()),
        actors={},
    )
    records = {}
    pairs = {}
    for name, y in ys.items():
        u = info(y, np.arange(8))
        hit = u["W"].astype(bool)
        stable = (hit.all(1) & sup).sum(1)

        def double(h):
            k = (h & sup).sum(1)[use]
            return k * (k - 1) / (n[use] * (n[use] - 1))

        pair = dict(stable2=double(hit[:, :2].all(1)), stable8=double(hit.all(1)))
        best = np.where(u["F"] > 0, u["S"], 0).max((1, 2))
        actual = np.stack(
            [((y[..., 8] == k) & (u["F"] > 0)).any((1, 2)) for k in range(8)], 1
        )
        more = dict(
            maxS=u["S"].max((1, 2)),
            maxR=best,
            any90=(best >= 0.90),
            anyW90=u["W90"].any((1, 2)),
            witness=(actual & sup).sum(1) / n,
            stable_witness=stable / n,
            classes_per8=actual.mean(1),
            called_per8=hit.any(1).mean(1),
        )
        sg = ci(u | more)
        records[name] = u | more
        pairs[name] = pair
        res["actors"][name] = dict(
            levels=sg,
            paired=c2(pair),
            by_request=[ci({k: v[:, :, z] for k, v in u.items()}) for z in range(8)],
            vs_g0_two=history(y, g0),
            vs_d0_two=history(y, ys["off"][:, :2]),
            vs_d0_eight=history(y, ys["off"]),
        )
        print(
            part,
            name,
            *(round(sg[k][0], 3) for k in ("S", "F", "W", "maxS", "maxR", "witness")),
            *(round(c2(pair)[k][0], 3) for k in pair),
            res["actors"][name]["vs_d0_eight"]["total"]["all"],
        )
    res["changes"] = {
        a + "-" + b: compare(ci, records[a], records[b])
        | c2({k: pairs[a][k] - pairs[b][k] for k in pairs[a]})
        for a, b in [
            ("control", "off"),
            ("good", "off"),
            ("good", "control"),
            ("off", "neg"),
        ]
    }
    publish("coverage-" + part, res)


def delivery():
    def load(p):
        with np.load(p / "scores.npz") as f:
            return dict(f)

    s = load(out / "single")
    f = load(out / "forced")
    for k in ("row", "keys"):
        np.testing.assert_array_equal(s[k], f[k])
    lock = json.loads((out / "current/lock.json").read_bytes())
    sig = json.loads(str(s["sig"]))
    assert all(
        sig[k] == v for k, v in (lock["weights"] | json.loads(str(f["sig"]))).items()
    )
    logs = np.load(p1 / "design/group.npy")[s["row"]]
    ci = ci_fn(logs)
    names = ["/".join(a) for a in s["arms"]]
    assert np.all(s["z"] == s["z"][:, :, :1])
    raw = {}
    zall = {}
    outdoc = dict(
        keys=s["keys"].tolist(),
        frames=len(logs),
        logs=len(set(logs)),
        weights=sig,
        lock=lock,
        peak_MiB_all_models=float(s["peak"].max()) / 2**20,
        per_actor={},
        splits={},
    )
    parent = "Dense4096/off"
    for j, (_, m) in enumerate(f["arms"]):
        a = f["y"][:, j, ..., 0]
        outdoc["per_actor"][m] = dict(
            budget8=ci(dict(maxS=a.max(-1), any90=a.max(-1) >= 0.90))
        )
    for j, (r, m) in enumerate(s["arms"]):
        z = s["z"][:, j]
        y = s["y"][:, j]
        ix = list(f["arms"][:, 1]).index(m)
        ref = f["y"][:, ix]
        alt = ref[..., 0].max(-1)
        cell = ref[np.arange(len(logs))[:, None], np.arange(8), z]
        chosen = y[..., 0]
        raw[names[j]] = info(y, z) | dict(
            severe=(chosen < 0.60) & (alt >= 0.90),
            missed90=(chosen < 0.90) & (alt >= 0.90),
            gap=alt - chosen,
            batch_class_disagreement=cell[..., 8] != y[..., 8],
            batch_abs_S=np.abs(cell[..., 0] - chosen),
        )
        zall[names[j]] = z
        if m in ("good", "control"):
            assert np.array_equal(z, zall[r + "/off"])
    root = Path(os.environ["OLD"]) / "Dense4096"
    archive = {}
    for k in (1, 16):
        x = load(root / f"live{k}")
        assert x["sha"] == sig["off"] and k == x["k"]
        np.testing.assert_array_equal(x["row"], s["row"])
        np.testing.assert_array_equal(x["keys"], s["keys"][:2])
        archive[f"live{k}"] = ci(info(x["y"], x["z"]))
        if k == 1:
            assert x["digest"] == sig["Dense4096"]
            np.testing.assert_array_equal(x["z"], zall[parent][:, :2])
            y = s["y"][:, names.index(parent), :2]
            np.testing.assert_allclose(x["y"], y, rtol=0, atol=2e-6)
            archive["max_abs"] = float(np.abs(y - x["y"]).max())
        else:
            archive["k16_digest"] = x["digest"].item()
            archive["live16_minus_live1"] = compare(
                ci, info(x["y"], x["z"]), {k: v[:, :2] for k, v in raw[parent].items()}
            )
    outdoc["archive"] = archive
    edges = set((a, parent) for a in names if a != parent)
    for r in ("Dense4096", "value", "regret", "winner"):
        for hi, lo in (("good", "off"), ("control", "off"), ("good", "control")):
            edges.add((r + "/" + hi, r + "/" + lo))
    for r, q in (("regret", "value"), ("regret", "winner"), ("value", "winner")):
        for m in ("good", "off", "control"):
            edges.add((r + "/" + m, q + "/" + m))
    edges.update(
        {
            ("native/off", "native/neg"),
            (parent, "Dense4096/neg"),
            (parent, "native/off"),
        }
    )
    for key, sl in {
        "91": slice(0, 1),
        "137": slice(1, 2),
        "old": slice(0, 2),
        "new": slice(2, 8),
        "all": slice(None),
    }.items():
        data = {
            a: {k: v[:, sl].mean(1) for k, v in obj.items()} for a, obj in raw.items()
        }
        edges2 = {}
        for a, b in sorted(edges):
            dx = compare(ci, data[a], data[b])
            changed = zall[a][:, 0] != zall[b][:, 0]
            dx.update(
                ci(
                    dict(
                        changed=changed,
                        added_severe=(raw[a]["severe"] & ~raw[b]["severe"])[:, sl],
                        removed_severe=(raw[b]["severe"] & ~raw[a]["severe"])[:, sl],
                    )
                )
            )
            edges2[a + " minus " + b] = dx
        outdoc["splits"][key] = dict(
            levels={k: ci(v) for k, v in data.items()}, deltas=edges2
        )
    outdoc["distribution"] = {
        a: dict(
            request=ci({str(k): zall[a] == k for k in range(8)}),
            executed=ci({str(k): s["y"][:, i, ..., 8] == k for k in range(-1, 8)}),
        )
        for i, a in enumerate(names)
    }
    publish("delivery", outdoc)
    for a in names:
        print(
            a,
            *[
                round(outdoc["splits"][u]["levels"][a]["S"][0], 4)
                for u in ("91", "137", "new", "all")
            ],
        )


if __name__ == "__main__":
    if sys.argv[1] == "single":
        delivery()
    else:
        coverage(sys.argv[1])
