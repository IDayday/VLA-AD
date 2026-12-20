"""Audit a matched AUTO distillation experiment using paired deployment outcomes."""

import argparse
import json
from pathlib import Path

import numpy as np
from analyze_pools import GROUP, P1, SUP, part
from contrasts import intervals, digest

STEPS = 4
ARMS = ("joint", "explicit")
HEADS = ("Raw", "Match", "Only")
SPECS = ["jointAuto"] + [a + h for a in ARMS for h in HEADS]
BASE = ["D0", "B", "A"]
PRIMARY = ("jointAuto", "explicitMatch")
HERE = Path(__file__).parent


def train(root):
    raw = json.loads((root / "teacher.json").read_bytes())
    assert raw["protocol"] == digest(HERE / "protocol.md")
    assert raw["file"] == digest(root / "teacher.npz")
    ref = None
    history = {}
    for arm in ARMS:
        d = root / "training" / arm
        ctx, trace, end = [
            json.loads((d / (k + ".json")).read_bytes())
            for k in ("config", "trace", "done")
        ]
        assert ctx["teacher"] == raw["file"] and ctx["protocol"] == raw["protocol"]
        assert ctx["arm"] == arm and ctx["code"] == digest(HERE / "train_auto.py")
        common = {k: v for k, v in ctx.items() if k != "arm"}
        if ref is None:
            ref = common
        assert ref == common and not ctx["probe"]
        assert (
            ctx["frozen"] == end["frozen"]
            and end["frames"] == sum(r["count"] for r in trace) == 106272
        )
        assert end["steps"] == len(trace) == 832 and end["overflows"] == sum(
            r["skipped"] for r in trace
        )
        assert (end["auto_norm"] > 0) == (arm == "joint")
        by_epoch = []
        for j in range(1, STEPS + 1):
            rr = trace[(j - 1) * 208 : j * 208]
            assert [r["step"] for r in rr] == list(
                range(1 + (j - 1) * 208, 1 + j * 208)
            )
            assert [r["count"] for r in rr] == [128] * 207 + [72]
            assert all(
                r["epoch"] == j and (r["grad8"] > 0) == (arm == "joint") for r in rr
            )
            assert digest(d / f"epoch{j}.ckpt") == rr[-1]["weights"]
            stat = {
                k: float(np.mean([r[k] for r in rr]))
                for k in ("norm", "ordinary_grad", "grad8", "seconds")
            }
            stat["loss"] = float(
                np.average([r["loss"] for r in rr], weights=[r["count"] for r in rr])
            )
            stat["peak_gib"] = max(r["peak_gib"] for r in rr)
            stat["weights"] = rr[-1]["weights"]
            by_epoch.append(stat)
        assert end["final"] == by_epoch[-1]["weights"]
        history[arm] = dict(
            outcome=end, epochs=by_epoch, trace=digest(d / "trace.json")
        )
    return dict(teacher=raw, settings=ref, arms=history)


def direct(root, prev, matched, hist, fold):
    src = matched / f"scored-{fold}.npz"
    with np.load(src) as m:
        ids, keys, z = [m[k] for k in ("ids", "keys", "z")]
        assert m["names"].tolist() == [
            "D0",
            "B",
            "VR",
            "FullFP",
            "MatchFloor",
            "MatchOnly",
        ]
    group = GROUP[ids]
    n = len(np.unique(group))
    assert (len(ids), n) == [(256, 13), (992, 31)][fold]
    assert keys.tolist() == [[701, 709, 719, 727], [829, 839]][fold]
    ci, means = intervals(group)
    tables = {}
    result = dict(
        frames=len(ids),
        logs=n,
        keys=keys.tolist(),
        requests_reference=digest(src),
        policies={},
        contrasts={},
    )
    for name in SPECS + BASE:
        base = name in BASE
        tag = f"{name}-0" if base else f"{name}-{STEPS}"
        d = (prev if base else root) / "eval"
        p = d / f"{tag}-{fold}.npz"
        q = d / f"{tag}-{fold}-metrics.npz"
        with np.load(q) as data, np.load(p) as policy:
            assert digest(p) == str(data["source"])
            for a in (data, policy):
                np.testing.assert_array_equal(a["ids"], ids)
                np.testing.assert_array_equal(a["keys"], keys)
            req = data["z"]
            np.testing.assert_array_equal(req, policy["z"])
            ck = str(policy["sha"])
            if name == "D0":
                assert ck == hist["settings"]["start"]
            if not base:
                branch = "joint" if name.startswith("joint") else "explicit"
                assert ck == hist["arms"][branch]["outcome"]["final"]
            if name == "jointAuto":
                assert (req == 8).all()
            elif name in ("A", "B"):
                assert (req < 0).all()
            else:
                j = 4 if name.endswith("Match") else 5 if name.endswith("Only") else 0
                np.testing.assert_array_equal(req, z[:, j])
            err = float(policy["checks"].max())
            assert err < 0.002
            score = data["score"].astype(float)
        assert score.shape == (len(ids), len(keys), 9) and np.isfinite(score).all()
        v, nc, dac, ep, ttc, com, ddc, f, y = np.moveaxis(score, -1, 0)
        np.testing.assert_array_equal(
            f, (score[..., [1, 2, 4, 5, 6]] >= 0.999999).all(-1)
        )
        np.testing.assert_allclose(
            v, nc * dac * (5 * ep + 5 * ttc + 2 * com) / 12, atol=1e-6
        )
        tab = dict(
            PDMS=v,
            F=f,
            R=v * f,
            F90=f * (v >= 0.9),
            NC=nc,
            DAC=dac,
            progress=ep,
            TTC=ttc,
            comfort=com,
            DDC=ddc,
            weighted_progress=nc * dac * ep * 5 / 12,
            weighted_other=nc * dac * (ttc * 5 + com * 2) / 12,
        )
        if name not in ("A", "B", "jointAuto"):
            same = (req[:, None] == y).astype(float)
            tab.update(match=same, M=same * f, MP=same * f * ep)
        tables[name] = tab
        result["policies"][name] = dict(
            stats={k: ci(a) for k, a in tab.items()},
            by_key=[float(means(a).mean()) for a in v.T],
            weights=ck,
            metrics=digest(q),
            native_max_error=err,
        )
    pairs = [("jointAuto", x) for x in SPECS[1:] + BASE]
    pairs += [("joint" + k, "explicit" + k) for k in HEADS]
    pairs += [("explicit" + k, x) for k in HEADS for x in BASE]
    pairs += [("explicit" + k, "explicitRaw") for k in HEADS[1:]]
    for a, b in pairs:
        left, right = tables[a], tables[b]
        res = {k: ci(a0 - right[k]) for k, a0 in left.items() if k in right}
        res["pass_to_fail"] = ci(right["F"] * (1 - left["F"]))
        res["fail_to_pass"] = ci((1 - right["F"]) * left["F"])
        result["contrasts"][a + "_vs_" + b] = res
    print(
        len(ids),
        "AUTO",
        np.round(result["policies"]["jointAuto"]["stats"]["PDMS"], 3).tolist(),
    )
    for a, b in (PRIMARY, ("jointAuto", "D0"), ("jointAuto", "B"), ("jointAuto", "A")):
        print(
            b,
            {
                k: np.round(v, 3).tolist()
                for k, v in result["contrasts"][a + "_vs_" + b].items()
                if k in ("PDMS", "F", "progress")
            },
        )
    return result


def controls(root, prev, kind):
    sub, turn, count = [("pools", 0, 256), ("pools", 1, 64), ("repeat", 0, 992)][kind]
    ref = P1 / "curves/50/D0-19" if kind != 2 else prev / "repeat/D0-0"
    ids, p0, t0 = part(ref, turn, count)
    group = GROUP[ids]
    elig = SUP[ids].sum(1) >= 2
    ci = intervals(group)[0]
    pair = intervals(group[elig])[0]

    def report(tab):
        res = {}
        for k, v in tab.items():
            restricted = k.startswith(("stable", "pair"))
            assert len(v) == (elig.sum() if restricted else count)
            interval = (pair if restricted else ci)(v)
            res[k] = (
                np.asarray(interval) / (100.0 if "_classes" in k else 1.0)
            ).tolist()
        return res

    out = dict(
        frames=count,
        logs=len(set(group)),
        eligible=int(elig.sum()),
        policies={},
        contrasts={},
        inputs={},
    )
    tables = {}
    for tag in ["D0", *ARMS]:
        folder = ref if tag == "D0" else root / sub / f"{tag}-{STEPS}"
        rows, pi, tab = part(folder, turn, count)
        np.testing.assert_array_equal(rows, ids)
        np.testing.assert_allclose(pi, p0, rtol=1e-5, atol=1e-6)
        assert tab.keys() == t0.keys()
        out["inputs"][tag] = digest(folder / "private.npz")
        out["policies"][tag] = report(tab)
        tables[tag] = tab
    for a, b in [("joint", "explicit"), ("joint", "D0"), ("explicit", "D0")]:
        comp = report({k: x.astype(float) - tables[b][k] for k, x in tables[a].items()})
        out["contrasts"][a + "_vs_" + b] = comp
        if turn == 0:
            print(
                count,
                a,
                b,
                "stable",
                np.round(comp["stable"], 3).tolist(),
                "high",
                np.round(comp["fixed_classes90"], 3).tolist(),
            )
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--direct-only", action="store_true")
    args = parser.parse_args()
    root = args.root
    prev = P1 / "grpo/pilot"
    matched = P1 / "matched-value/50"
    hist = train(root)
    one = [direct(root, prev, matched, hist, f) for f in range(2)]
    save = dict(training=hist, single=one)
    if not args.direct_only:
        save["control"] = [controls(root, prev, k) for k in range(3)]
    (root / ("direct.json" if args.direct_only else "report.json")).write_text(
        json.dumps(save, indent=2, allow_nan=False) + "\n"
    )
