"""Compare only the new D0 and the original full-bank D0 on identical evaluation IDs."""
import argparse, json, hashlib, os, sys
from pathlib import Path
import numpy as np
from compare import intervals, per_log

p = Path(os.environ["P1"])
qroot = Path(os.environ["QROOT"])
g = np.load(p / "design/group.npy")
reference = np.load(p / "design/support.npy")
filtered = np.load(qroot / "table/support.npy")


def parts(score, passed):
    pdms, nc, dac, progress, ttc, comfort, direction = score.T
    gate = nc * dac
    # Exact shortfall from a perfect score, using the V1 component weights.
    losses = dict(
        gate_loss=1.0 - gate,
        progress_loss=gate * (1 - progress) * 5 / 12,
        ttc_loss=gate * (1 - ttc) * 5 / 12,
        comfort_loss=gate * (1 - comfort) * 2 / 12,
    )
    np.testing.assert_allclose(1.0 - sum(losses.values()), pdms, atol=1e-6)
    return dict(
        **losses,
        PDMS=pdms,
        progress=progress,
        F=passed,
        NC=nc,
        DAC=dac,
        TTC=ttc,
        comfort=comfort,
        direction=direction,
        F_and_PDMS_atleast80=passed & (pdms >= 0.8),
        F_and_PDMS_below80=passed & (pdms < 0.8),
        F_and_progress_below50=passed & (progress < 0.5),
    )


def measures(data, mask):
    ids = data["row"][mask]
    scores, F, y, pi = [data[k][mask] for k in ("score", "F", "y", "pi")]
    assert scores.shape[1] == 145
    stats = parts(scores[:, 16], F[:, 16])
    stats.update(route_slow=np.argmax(pi, axis=1) == 0, executed_slow=y[:, 16] == 0)
    stats.update(
        {
            "pool_" + k: val.reshape(len(ids), 64).mean(1)
            for k, val in parts(
                scores[:, 17:81].reshape(-1, 7), F[:, 17:81].ravel()
            ).items()
        }
    )
    maneuvers = y[:, :16].reshape(-1, 2, 8)
    ok = F[:, :16].reshape(-1, 2, 8)
    hit = (maneuvers == np.arange(8)) & ok
    group = g[ids]

    def by_log(v, m):
        return {int(j): float(v[(group == j) & m].mean()) for j in np.unique(group[m])}

    w = reference[ids]
    out = {k: by_log(v, np.ones(len(ids), bool)) for k, v in stats.items()}
    for j in range(8):
        col = hit[:, :, j].mean(1)
        if w[:, j].any():
            out[f"class_{j}_hit"] = by_log(col, w[:, j])
    for label, m in [
        ("all", np.ones(len(ids), bool)),
        ("had_slow", w[:, 0]),
        ("lost_slow", w[:, 0] & ~filtered[ids, 0]),
        ("empty_high", ~filtered[ids].any(1)),
        ("retained", filtered[ids].any(1)),
    ]:
        if not m.any():
            continue
        for k in ["F", "progress", "PDMS", "route_slow", "executed_slow"]:
            out[label + "_" + k] = by_log(stats[k], m)
        if label in ("lost_slow", "had_slow"):
            out[label + "_hit"] = by_log(hit[:, :, 0].mean(1), m)
    sizes = dict(
        frames=len(ids),
        logs=len(np.unique(group)),
        had_slow=int(w[:, 0].sum()),
        lost_slow=int((w[:, 0] & ~filtered[ids, 0]).sum()),
        empty_high=int((~filtered[ids].any(1)).sum()),
        class_frames=w.sum(0).tolist(),
    )
    return sizes, out


def passing(data, mask):
    """Re-evaluate the original low-score failure mode, and separate selection effects."""
    result = {}
    for title, cols in [
        ("solo", [16]),
        ("pool", list(range(17, 81))),
        ("control", list(range(16))),
        ("correct", list(range(16))),
    ]:
        row = data[0]["row"][mask]
        group = g[row]
        eligible = np.ones((len(row), len(cols)), bool)
        if title in ("control", "correct"):
            eligible = np.tile(reference[row], (1, 2))
        keep = [d["F"][mask][:, cols] & eligible for d in data]
        if title == "correct":
            keep = [
                m & (d["y"][mask][:, cols] == np.tile(np.arange(8), 2))
                for m, d in zip(keep, data)
            ]
        score = [d["score"][mask][:, cols] for d in data]
        common = keep[0] & keep[1]
        result[title] = dict(trials=int(eligible.sum()))
        for which, masks in [("passing", keep), ("both_pass", [common, common])]:
            logs = [
                j for j in np.unique(group) if all(m[group == j].any() for m in masks)
            ]
            measures = []
            counts = {}
            for tag, m, s in zip(("full", "high"), masks, score):
                pdms, prog = s[..., 0], s[..., 3]
                low = pdms < 0.8
                # For F, V1 can lose points from progress alone.
                np.testing.assert_allclose(
                    pdms[m], 1.0 - 5 / 12 * (1 - prog[m]), atol=2e-6
                )
                counts[tag] = dict(passed=int(m.sum()), below80=int((low & m).sum()))

                def summarize(x):
                    return {
                        int(j): float(x[m & (group == j)[:, None]].mean()) for j in logs
                    }

                measures.append(
                    {
                        k: summarize(x)
                        for k, x in [
                            ("PDMS", pdms),
                            ("progress", prog),
                            ("below80", low),
                        ]
                    }
                )
            a, b = measures
            delta = {k: {j: v[j] - a[k][j] for j in v} for k, v in b.items()}
            result[title][which] = dict(counts=counts, logs=len(logs))
            if logs:
                result[title][which].update(
                    full=intervals(a),
                    high=intervals(b),
                    high_minus_full=intervals(delta),
                )
    return result


def transitions(data, mask):
    # Rows and columns correspond to fail, pass below 80, pass at least 80.
    table = []
    for d in data:
        ok = d["F"][mask, 16]
        table.append(
            ok.astype(int) * (1 + (d["score"][mask, 16, 0] >= 0.8).astype(int))
        )
    return np.bincount(3 * table[0] + table[1], minlength=9).reshape(3, 3).tolist()


def compare(old, new, turn):
    a0, a = per_log(old, turn)
    b0, b = per_log(new, turn)
    np.testing.assert_array_equal(a0, b0)
    data = [dict(np.load(path / "private.npz")) for path in [old, new]]
    for d in data:
        for k in ("row", "turn", "fold"):
            np.testing.assert_array_equal(d[k], data[0][k])
    mask = (data[0]["turn"] == turn) & (data[0]["fold"] == 2)
    for i, z in enumerate((a, b)):
        s, m = measures(data[i], mask)
        z.update(m)
    diff = {k: {j: v[j] - a[k][j] for j in v} for k, v in b.items()}
    return dict(
        sample=s,
        transitions=transitions(data, mask),
        conditional=passing(data, mask),
        full=intervals(a),
        high=intervals(b),
        high_minus_full=intervals(diff),
    )


def sha(f):
    h = hashlib.sha256()
    with f.open("rb") as g:
        for block in iter(lambda: g.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("epoch", type=int)
    ap.add_argument("output", type=Path)
    arg = ap.parse_args()
    e = arg.epoch
    old = p / "epoch1" / "D0" if e == 1 else p / f"curves/{e}/D0-19"
    new = qroot / f"curves/{e}/D0-19"
    dest = arg.output
    dest.mkdir(exist_ok=True, parents=True)
    training = {}

    def save(k, x, pretty=False):
        (dest / (k + ".json")).write_text(
            json.dumps(
                x,
                allow_nan=False,
                **(dict(indent=2) if pretty else dict(separators=(",", ":"))),
            )
            + "\n"
        )

    for name, root, path in [("full", p, old), ("high", qroot, new)]:
        local = root / "formal/D0-19"
        cfg = json.loads((local / "config.json").read_text())
        history = [
            json.loads(line)
            for line in (local / "progress.jsonl").read_text().splitlines()
        ]
        train = [
            r
            for r in history
            if r["epoch"] <= e and (r["phase"] != "train" or r["epoch"] == e)
        ]
        assert (
            train[-1]["epoch"] == e
            and train[-1]["phase"] == "epoch"
            and train[-1]["step"] == 665 * e
        )
        training[name] = dict(
            config=cfg, weights=sha(local / f"epoch{e}.ckpt"), history=train
        )
        save(name + "-report", json.loads((path / "report.json").read_text()))
    for k in [
        "seed",
        "arm",
        "scale",
        "trunk",
        "train",
        "val",
        "precision",
        "steps",
        "epochs",
        "probe",
        "initialization",
    ]:
        assert training["full"]["config"][k] == training["high"]["config"][k]
    save("train", training, True)
    save("table", json.loads((qroot / "table/manifest.json").read_text()), True)
    save(
        "summary", {k: compare(old, new, j) for j, k in enumerate(["natural", "turn"])}
    )
