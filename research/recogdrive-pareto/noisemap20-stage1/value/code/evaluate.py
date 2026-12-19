"""Single-call replay and cross-checks of the three small value readouts."""
from pathlib import Path
import argparse, os, json, hashlib
import numpy as np
from compare import group, intervals, root


def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def shape(a):
    return dict(
        PDMS=a[..., 0],
        FP=a[..., 7] * a[..., 3],
        F=a[..., 7],
        NC=a[..., 1],
        DAC=a[..., 2],
        progress=a[..., 3],
        TTC=a[..., 4],
        R=a[..., 7] * a[..., 0],
        good80=(a[..., 0] >= 0.80) * a[..., 7],
        slow=(a[..., 8] == 0).astype(float),
    )


def stat(d, logs):
    return intervals(
        {
            k: {int(u): v[logs == u].mean() for u in np.unique(logs)}
            for k, v in d.items()
        }
    )


def compare(a, b, logs):
    assert set(a) == set(b)
    return dict(
        observed=stat(a, logs),
        readout=stat(b, logs),
        change=stat({k: b[k] - v for k, v in a.items()}, logs),
    )


def collect(folder, tag, e, use_progress=False):
    from progress import choose

    dest = folder / "progress" if use_progress else folder
    orig = root if tag == "full" else Path(os.environ["QROOT"])
    model = orig / f"curves/{e}/D0-19/private.npz"
    with np.load(model) as x:
        ref = {k: x[k] for k in ["row", "pi", "fold", "turn", "score", "F", "y"]}
    meta = json.loads((folder / "fit.json").read_text())
    assert meta["predictions"] == digest(folder / "predictions.npz") and meta[
        "labels"
    ] == digest(folder / "labels.npz")
    assert all(
        min(t["history"], key=lambda d: d["R"])["epoch"] == t["epoch"]
        for t in meta["seeds"]
    )
    ids = np.argsort(ref["row"])
    q = ids[ref["fold"][ids] == 2]
    rows = ref["row"][q]
    assert len(rows) == len(np.unique(rows)) == 320
    with np.load(folder / "predictions.npz") as x:
        assert np.array_equal(x["row"], ref["row"][ids])
        j = np.flatnonzero(ref["fold"][ids] == 2)
        p = x["pi"][j]
        z = x["choice"][j]
        pred = x["pred"][:, j]
        assert x["sha"].item() == meta["generator"]
        assert pred.shape == (3, 320, 8, 3) and np.isfinite(pred).all()
        assert np.array_equal(z, pred.mean(0)[..., 0].argmax(-1))
    assert np.array_equal(ref["pi"][q], p)
    if use_progress:
        z = choose(pred.mean(0), p)
    top = p.argmax(-1)
    parts = []
    for f in sorted(dest.glob("solo-*.npz")):
        with np.load(f) as s:
            assert s["sha"].item() == meta["generator"]
            parts.append((s["row"], s["plans"], s["choices"], s["value"]))
    a, b, commands, value = [np.concatenate([s[k] for s in parts]) for k in range(4)]
    j = np.argsort(a)
    assert np.array_equal(a[j], rows)
    assert np.array_equal(commands[j, 0], top) and np.array_equal(commands[j, 1], z)
    assert b.shape == (320, 2, 8, 3)
    np.testing.assert_allclose(value[j], pred.mean(0), atol=3.0e-6)
    with np.load(dest / "single.npz") as x:
        jj = np.argsort(x["row"])
        assert (
            np.array_equal(rows, x["row"][jj]) and x["sha"].item() == meta["generator"]
        )
        s = x["score"][jj]
    assert s.shape == (320, 2, 9)
    np.testing.assert_allclose(s[top == z, 0], s[top == z, 1], atol=1.0e-6)
    # Reconcile the original single draw against the earlier batched exact-window report.
    old = np.concatenate(
        [ref["score"][q], ref["F"][q, :, None], ref["y"][q, :, None]], -1
    )
    diff = np.abs(s[:, 0] - old[:, 16])
    traces = []
    for f in sorted(model.parent.glob("[0-9]*.npz")):
        with np.load(f) as r:
            traces.append((r["row"], r["p"][:, 16]))
    hist, plans = [np.concatenate([x[k] for x in traces]) for k in [0, 1]]
    assert len(np.unique(hist)) == 512
    m = np.searchsorted(np.sort(hist), rows)
    np.testing.assert_array_equal(hist[np.argsort(hist)[m]], rows)
    err = abs(b[j, 0] - plans[np.argsort(hist)[m]])
    proof = dict(
        choices=320,
        model_computations=640,
        max_prediction_delta=float(abs(value[j] - pred.mean(0)).max()),
        max_plan_abs=float(err.max()),
        max_score_abs=float(diff[:, :7].max()),
        F_differences=int((diff[:, 7] > 0).sum()),
        label_differences=int((diff[:, 8] > 0).sum()),
        new_score_sha=digest(dest / "single.npz"),
    )
    record = dict(epoch=e, setting=tag, proof=proof)
    for t, layer in [(0, "natural"), (1, "turn")]:
        u = ref["turn"][q] == t
        logs = group[rows[u]]
        n = len(logs)
        new = z[u]
        base = top[u]
        solo = shape(s[u, 0])
        alt = shape(s[u, 1])
        test = compare(solo, alt, logs)
        groups = dict(
            frames=n,
            logs=len(np.unique(logs)),
            original=stat(shape(old[u, 16]), logs),
            single=test,
            counts=dict(
                observed=np.bincount(base, minlength=8).tolist(),
                readout=np.bincount(new, minlength=8).tolist(),
                switches=int((new != base).sum()),
                rescued=int(((solo["F"] == 0) & (alt["F"] == 1)).sum()),
                lost=int(((solo["F"] == 1) & (alt["F"] == 0)).sum()),
                R_gain_gt02=int((alt["R"] > solo["R"] + 0.02).sum()),
                R_loss_gt02=int((solo["R"] > alt["R"] + 0.02).sum()),
            ),
        )
        for which, c in [
            ("control", old[u, :16].reshape(n, 2, 8, 9)),
            ("rotation", old[u, 81:].reshape(n, 8, 8, 9)),
        ]:

            def take(code):
                v = c[np.arange(n)[:, None], np.arange(c.shape[1]), code[:, None]]
                return {k: y.mean(1) for k, y in shape(v).items()}

            groups[which] = compare(take(base), take(new), logs)
            groups[which]["members"] = {
                str(k): stat(
                    take(
                        choose(pred[i, u], p[u])
                        if use_progress
                        else pred[i, u, :, 0].argmax(-1)
                    ),
                    logs,
                )
                for i, k in enumerate([19, 37, 71])
            }
        record[layer] = groups
    return record, meta


def run(opts):
    opts.out.mkdir(exist_ok=True, parents=True)
    for tag in ["full", "high"]:
        record, details = collect(opts.source / tag, tag, opts.epoch, opts.progress)
        for suffix, item in [("results", record), ("fit", details)]:
            (opts.out / (tag + "-" + suffix + ".json")).write_text(
                json.dumps(item, allow_nan=False, separators=(",", ":")) + "\n"
            )
        a = record["natural"]
        print(tag, record["proof"], a["counts"])
        for k in ["single", "control", "rotation"]:
            print(
                k,
                [
                    (
                        m,
                        *[
                            round(100 * a[k][method][m]["estimate"], 2)
                            for method in ["observed", "readout", "change"]
                        ],
                    )
                    for m in ["R", "PDMS", "F", "progress"]
                ],
            )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--progress", action="store_true")
    ap.add_argument("epoch", type=int)
    ap.add_argument("source", type=Path)
    ap.add_argument("out", type=Path)
    run(ap.parse_args())
