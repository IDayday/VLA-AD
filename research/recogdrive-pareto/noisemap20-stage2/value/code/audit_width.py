"""Report direct numerical parity separately from the original mixed-width discrepancy."""

import argparse
import json
from pathlib import Path
import os
import numpy as np
from evaluate import digest


def compare(new, old):
    assert new.shape == old.shape == (320, 9)
    diff = np.abs(new - old)
    return dict(
        maxima=diff.max(0).tolist(),
        at_least_original_limit=(diff[:, :7] >= 0.001).sum(0).tolist(),
        abs_max=float(diff[:, :7].max()),
        mean_abs_PDMS=float(diff[:, 0].mean()),
        F_changes=int((diff[:, 7] > 0).sum()),
        label_changes=int((diff[:, 8] > 0).sum()),
    )


def rows(folder, cols, h):
    pieces = []
    for f in sorted(folder.glob("solo-*.npz")):
        with np.load(f) as d:
            assert d["sha"] == h
            pieces.append([d[k] for k in cols])
    x = [np.concatenate(col) for col in zip(*pieces)]
    order = x[0].argsort()
    return [k[order] for k in x]


def read_scores(folder, ids, h):
    with np.load(folder / "single.npz") as r:
        index = r["row"].argsort()
        assert r["sha"] == h
        np.testing.assert_array_equal(ids, r["row"][index])
        return r["score"][index]


def audit(root, e, name):
    source = Path(os.environ["P1" if name == "full" else "QROOT"]) / f"curves/{e}/D0-19"
    fit = root / str(e) / name
    new = root / "width" / str(e) / name
    h = json.loads((fit / "fit.json").read_bytes())["generator"]
    ids, plans, top = rows(new, ["row", "plans", "z"], h)
    assert len(set(ids)) == len(ids) == 320
    calc = read_scores(new, ids, h)
    with np.load(source / "private.npz") as d:
        sel = np.flatnonzero(d["fold"] == 2)
        sel = sel[d["row"][sel].argsort()]
        np.testing.assert_array_equal(d["row"][sel], ids)
        np.testing.assert_array_equal(d["pi"][sel].argmax(1), top)
        baseline = np.column_stack(
            (d["score"][sel, 16], d["F"][sel, 16], d["y"][sel, 16])
        )
    data = []
    for j in range(16):
        with np.load(source / f"{j}.npz") as q:
            data.append((q["row"], q["p"][:, 16]))
    ix, p = [np.concatenate(col) for col in zip(*data)]
    idx = ix.argsort()[np.searchsorted(np.sort(ix), ids)]
    np.testing.assert_array_equal(ix[idx], ids)
    wide = compare(calc[:, 1], baseline)
    wide["max_plan_abs"] = float(abs(p[idx] - plans[:, 1]).max())
    assert wide["abs_max"] < 0.001 and wide["max_plan_abs"] < 0.002
    out = dict(
        weights=h,
        score=digest(new / "single.npz"),
        choices=len(ids),
        single_calls=len(ids),
        wide_calls=len(ids) * 47,
        replayed=len(ids) * 2,
        wide=wide,
    )
    for dest, what in [(fit, "results"), (fit / "progress", "progress")]:
        old, orig, decision = rows(dest, ["row", "plans", "choices"], h)
        np.testing.assert_array_equal(ids, old)
        np.testing.assert_array_equal(decision[:, 0], top)
        sc = read_scores(dest, ids, h)[:, 0]
        exact = compare(calc[:, 0], sc)
        exact["max_plan_abs"] = float(abs(orig[:, 0] - plans[:, 0]).max())
        assert exact["abs_max"] < 0.001 and exact["max_plan_abs"] < 0.002
        mixed = compare(sc, baseline)
        for t in (wide, exact, mixed):
            assert not t["F_changes"] and not t["label_changes"]
        old_proof = json.loads(
            (
                root
                / "reports"
                / str(e)
                / ("progress" if what == "progress" else "")
                / (name + "-results.json")
            ).read_bytes()
        )["proof"]
        assert old_proof["max_score_abs"] == mixed["abs_max"]
        out[what] = dict(
            direct=exact,
            original_mixed=mixed,
            original_pass=mixed["abs_max"] < 0.001,
            source=digest(dest / "single.npz"),
        )
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("epoch", type=int)
    a = ap.parse_args()
    out = {name: audit(a.root, a.epoch, name) for name in ("full", "high")}
    (a.root / "reports" / str(a.epoch) / "batch-width.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )
    for m, d in out.items():
        print(
            m,
            d["wide"]["abs_max"],
            d["results"]["direct"]["abs_max"],
            d["results"]["original_mixed"]["abs_max"],
        )
