"""Separate choice of request from choice of demonstration within that request."""

from pathlib import Path
import json
import argparse

import numpy as np
from analyze_pools import GROUP, SUP, part
from analyze_auto import HEADS
from contrasts import intervals, digest

BRANCHES = ("explicit", "bank", "same")
PAIRS = (("explicit", "bank"), ("same", "bank"), ("explicit", "same"))
HERE = Path(__file__).parent


def folders(root, arm):
    return root if arm == "explicit" else root / "library" / arm


def collect(root):
    s = json.loads((root / "library/study.json").read_bytes())
    assert s["protocol"] == digest(HERE / "library.md") and s["code"] == digest(
        HERE / "library.py"
    )
    cfg = None
    runs = {}
    for arm in BRANCHES:
        f = folders(root, arm)
        d = f / "training/explicit"
        c, end, trace = [
            json.loads((d / (name + ".json")).read_bytes())
            for name in ("config", "done", "trace")
        ]
        teacher = s["teacher"] if arm == "explicit" else s["arms"][arm]["file"]
        assert c.pop("teacher") == teacher == digest(f / "teacher.npz")
        if cfg is None:
            cfg = c
        assert c == cfg and c["code"] == digest(HERE / "train_auto.py")
        assert (
            end["steps"] == len(trace) == 832
            and end["frames"] == 106272
            and end["overflows"] == 0
        )
        assert c["frozen"] == end["frozen"] and end["auto_norm"] == 0
        assert end["final"] == digest(d / "epoch4.ckpt")
        assert all(
            r["grad8"] == 0 and r["count"] == (72 if (i + 1) % 208 == 0 else 128)
            for i, r in enumerate(trace)
        )
        runs[arm] = dict(final=end, curve=digest(d / "trace.json"), targets=teacher)
    return dict(study=s, common=cfg, runs=runs)


def compare(data, agg):
    return dict(
        policies={k: agg(r) for k, r in data.items()},
        contrasts={
            a + "_vs_" + b: agg(
                {k: v.astype(float) - data[b][k] for k, v in data[a].items()}
            )
            for a, b in PAIRS
        },
    )


def single(root, tr, fold):
    out = {}
    for mode in HEADS:
        obs = {}
        hashes = {}
        for arm in BRANCHES:
            d = folders(root, arm) / "eval"
            tag = f"explicit{mode}-4-{fold}"
            inp = d / f"{tag}.npz"
            source = d / f"{tag}-metrics.npz"
            hashes[arm] = digest(source)
            with np.load(inp) as p, np.load(source) as y:
                assert digest(inp) == str(y["source"])
                assert str(p["sha"]) == tr["runs"][arm]["final"]["final"]
                assert p["checks"].max() < 0.002
                if not obs:
                    rows, keys, z = [p[k] for k in ("ids", "keys", "z")]
                    assert len(rows) == [256, 992][fold]
                    assert len(np.unique(GROUP[rows])) == [13, 31][fold]
                    ci = intervals(GROUP[rows])[0]
                for a in (p, y):
                    np.testing.assert_array_equal(a["ids"], rows)
                    np.testing.assert_array_equal(a["keys"], keys)
                    np.testing.assert_array_equal(a["z"], z)
                assert (z >= 0).all() and (z < 8).all()
                score = y["score"].astype(float)
            v, nc, dac, ep, ttc, com, ddc, f, actual = np.moveaxis(score, -1, 0)
            np.testing.assert_array_equal(
                f, (score[..., [1, 2, 4, 5, 6]] >= 0.999999).all(-1)
            )
            np.testing.assert_allclose(
                v, nc * dac * (ep * 5 + ttc * 5 + 2 * com) / 12, atol=1.0e-6
            )
            m = f * (actual == z[:, None])
            obs[arm] = dict(
                PDMS=v,
                F=f,
                M=m,
                progress=ep,
                MP=m * ep,
                R=f * v,
                F90=f * (v >= 0.9),
                NC=nc,
                DAC=dac,
                TTC=ttc,
                comfort=com,
                DDC=ddc,
            )

        def summarize(data):
            return {k: ci(v) for k, v in data.items()}

        result = compare(obs, summarize)
        result.update(
            frames=len(rows),
            logs=len(set(GROUP[rows])),
            keys=keys.tolist(),
            scores=hashes,
        )
        if mode == "Match":
            for k, d in result["contrasts"].items():
                print(
                    len(rows),
                    k,
                    {m: np.round(d[m], 2).tolist() for m in ("PDMS", "F", "M")},
                )
        out[mode] = result
    return out


def control(root, sub, turn, n):
    obs = {}
    hashes = {}
    for arm in BRANCHES:
        f = folders(root, arm) / sub / "explicit-4"
        ids, p, t = part(f, turn, n)
        hashes[arm] = digest(f / "private.npz")
        if not obs:
            rows = ids
            p0 = p
            ok = SUP[ids].sum(1) >= 2
            full = intervals(GROUP[ids])[0]
            paired = intervals(GROUP[ids][ok])[0]
        np.testing.assert_array_equal(ids, rows)
        np.testing.assert_allclose(p0, p, atol=1.0e-6, rtol=1.0e-5)
        obs[arm] = t

    def stats(data):
        return {
            k: (
                np.asarray((paired if k.startswith(("stable", "pair")) else full)(v))
                / (100 if "_classes" in k else 1.0)
            ).tolist()
            for k, v in data.items()
        }

    out = compare(obs, stats)
    out.update(
        hashes=hashes, frames=n, logs=len(set(GROUP[ids])), eligible=int(ok.sum())
    )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--single", action="store_true")
    args = p.parse_args()
    tr = collect(args.root)
    doc = dict(training=tr, deployment=[single(args.root, tr, j) for j in (0, 1)])
    if not args.single:
        doc["control"] = [
            control(args.root, s, t, n)
            for s, t, n in (("pools", 0, 256), ("pools", 1, 64), ("repeat", 0, 992))
        ]
    (
        args.root / "library" / ("single.json" if args.single else "report.json")
    ).write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n")
