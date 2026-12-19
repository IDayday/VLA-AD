"""Original multi-feasible B and D0. Paired comparisons on prespecified held-out rows."""
import argparse, os, hashlib, json
from pathlib import Path
import numpy as np
from compare import per_log, intervals, group, witness, root
from comparison import parts


def read(f):
    return json.loads(f.read_text())


def sha(f):
    h = hashlib.sha256()
    with f.open("rb") as source:
        for block in iter(lambda: source.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def save(out, k, v):
    (out / (k + ".json")).write_text(
        json.dumps(v, separators=(",", ":"), allow_nan=False) + "\n"
    )


def path(arm, seed, e):
    if e == 1 and seed == 19 and arm in ("B", "D0"):
        return root / "epoch1" / arm
    return root / f"curves/{e}/{arm}-{seed}"


def raw(folder):
    with np.load(folder / "private.npz") as src:
        return {k: src[k] for k in src.files}


def frame_data(d, turn):
    mask = (d["fold"] == 2) & (d["turn"] == turn)
    select = lambda key: d[key][mask]
    n = int(mask.sum())
    assert n == [256, 64][turn]
    y, F, score = [select(k) for k in ("y", "F", "score")]
    rows = select("row")
    g = group[rows]
    assert np.array_equal((score[..., [1, 2, 4, 5, 6]] >= 0.999999).all(-1), F)
    assert (witness[rows].sum(1) > 0).all()
    vals = parts(score[:, 16], F[:, 16])
    vals.update(R=F[:, 16] * score[:, 16, 0], solo_slow=y[:, 16] == 0)
    z = select("pi").argmax(1)
    m = np.arange(n)
    w = witness[rows]
    # Diagnostic on paired control noise independent from autonomous noise.
    ctrl = score[:, :16].reshape(n, 2, 8, 7)
    good = F[:, :16].reshape(n, 2, 8)
    for metric, a in {
        "PDMS": ctrl[..., 0],
        "F": good,
        "progress": ctrl[..., 3],
        "R": ctrl[..., 0] * good,
    }.items():
        base = a[m, :, z].mean(1)
        vals["control_routed_" + metric] = base
        vals["control_uniform_" + metric] = a.mean((1, 2))
        vals["control_route_gain_" + metric] = base - a.mean((1, 2))
    for k in (1, 2, 4, 8, 16, 32, 64):
        sl = slice(17, 17 + k)
        cls = y[:, sl]
        ok = F[:, sl]
        pd = score[:, sl, 0]
        alive = np.eye(8, dtype=bool)[cls] & ok[..., None]
        seen = alive.any(1)
        strong = (alive & (pd >= 0.8)[..., None]).any(1)
        high = (alive & (pd >= 0.9)[..., None]).any(1)
        for label, v in dict(
            PDMS=pd.mean(1),
            best=np.where(ok, pd, 0).max(1),
            R=(ok * pd).mean(1),
            classes80=strong.sum(1),
            classes90=high.sum(1),
            outside90=(high & ~w).sum(1),
            no_F=~seen.any(1),
            no90=~high.any(1),
            candidates90=(ok & (pd >= 0.9)).mean(1),
        ).items():
            vals[f"0-{k}-{label}"] = v
    return {
        k: {int(log): float(v[g == log].mean()) for log in np.unique(g)}
        for k, v in vals.items()
    }


def delta(a, b):
    diff = {}
    for name in a.keys() & b.keys():
        assert set(a[name]) == set(b[name])
        diff[name] = {i: a[name][i] - b[name][i] for i in a[name]}
    return {k: diff[k] for k in sorted(diff)}


def outcomes(a, b, turn):
    sel = (a["fold"] == 2) & (a["turn"] == turn)
    lhs, rhs = (d["F"][sel, 16] for d in (a, b))
    table = np.bincount(lhs.astype(int) * 2 + rhs, minlength=4).reshape(2, 2)
    keep = lhs & rhs
    assert len(lhs) == table.sum()
    rows = a["row"][sel]
    g = group[rows][keep]
    result = {}
    for name, d in [("B", a), ("D0", b)]:
        s = d["score"][sel, 16][keep]
        assert np.all(s[:, [1, 2, 4, 5, 6]] >= 0.999999)
        result[name] = {
            k: {int(log): float(col[g == log].mean()) for log in np.unique(g)}
            for k, col in dict(
                PDMS=s[:, 0], progress=s[:, 3], below80=s[:, 0] < 0.8
            ).items()
        }
    result["D0-B"] = delta(result["D0"], result["B"])
    return dict(
        rows_B_columns_D0=table.tolist(),
        both_pass_frames=int(keep.sum()),
        both_pass_logs=len(np.unique(g)),
        both_pass={name: intervals(x) for name, x in result.items()},
    )


def pair(seed, e, turn):
    rows, logs = {}, {}
    for arm in ["B", "D0"]:
        f = path(arm, seed, e)
        d = raw(f)
        idx, values = per_log(f, turn)
        rows[arm] = d
        values.update(frame_data(d, turn))
        ref = read(f / "report.json")[f"2-{turn}"]
        for key in ["0-64-best", "0-64-F", "0-64-PDMS", "0-64-classes"]:
            np.testing.assert_allclose(
                np.mean(list(values[key].values())), ref["coverage"]["0-64"][key[5:]]
            )
        logs[arm] = values
    for key in ("row", "fold", "turn"):
        np.testing.assert_array_equal(rows["B"][key], rows["D0"][key])
    logs["D0-B"] = delta(logs["D0"], logs["B"])
    return logs, outcomes(rows["B"], rows["D0"], turn)


def train(seed, e, arms):
    design = read(root / "design/exposure.json")["seeds"][str(seed)]
    result = {}
    for arm in arms:
        r = root / f"formal/{arm}-{seed}"
        cur = read(r / "config.json")
        epochs = [
            json.loads(a)
            for a in (r / "progress.jsonl").read_text().splitlines()
            if '"phase": "epoch"' in a
        ]
        final = [v for v in epochs if v["epoch"] <= e]
        assert [a["step"] for a in final] == [665 * i for i in range(1, e + 1)]
        assert (
            cur["indices"] == design["indices"]
            and cur["seed"] == seed
            and cur["epochs"] == 200
        )
        result[arm] = dict(
            checkpoint=sha(r / f"epoch{e}.ckpt"), config=cur, epochs=final
        )
    return dict(
        seed=seed, steps=e * 665, design=design["exposure"][str(e)], runs=result
    )


def analyze(out, seed, e):
    out.mkdir(exist_ok=True, parents=True)
    save(out, "training", train(seed, e, ["B", "D0"]))
    sensitivity = {}
    for arm in ["B", "D0"]:
        folder = path(arm, seed, e)
        save(out, arm, read(folder / "report.json"))
        sensitivity[arm] = read(folder / "sensitivity.json")
    save(out, "sensitivity", sensitivity)
    summary = {}
    for j, fold in enumerate(["natural", "turn"]):
        last = None
        layer = {}
        for epoch in [1, 5, e]:
            stats, matrix = pair(seed, epoch, j)
            if last is not None:
                for arm in ["B", "D0", "D0-B"]:
                    stats[arm + "_change"] = delta(stats[arm], last[arm])
            last = stats
            layer[epoch] = dict(
                contrasts={k: intervals(v) for k, v in stats.items()}, pass_table=matrix
            )
        save(out, fold, layer)
        summary[fold] = {
            ep: {
                arm: {
                    k: est["estimate"]
                    for k, est in v.items()
                    if k
                    in (
                        "F",
                        "PDMS",
                        "R",
                        "progress",
                        "both_correct",
                        "permutation",
                        "stable_pair",
                        "0-64-classes",
                        "0-64-F",
                        "0-64-classes80",
                        "0-64-classes90",
                        "0-64-best",
                        "gate_loss",
                        "progress_loss",
                        "ttc_loss",
                        "comfort_loss",
                        "control_route_gain_R",
                    )
                }
                for arm, v in record["contrasts"].items()
                if arm in ("B", "D0", "D0-B")
            }
            for ep, record in layer.items()
        }
    save(out, "summary", summary)
    print(summary["natural"][e]["D0-B"], flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("out", type=Path)
    a.add_argument("--epoch", default=20, type=int)
    a.add_argument("--seed", default=19, type=int)
    arg = a.parse_args()
    analyze(arg.out, arg.seed, arg.epoch)
