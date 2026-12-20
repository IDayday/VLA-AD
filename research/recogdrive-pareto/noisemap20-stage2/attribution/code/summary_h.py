"""Summarize direct decisions, common-denominator transitions and class-boundary diagnostics."""

from pathlib import Path
import argparse
import json
import hashlib
import numpy as np
from audit import summary, paired, validate

KEYS = ["S", "F", "FH", "FHS", "FHP", "matched90", "P", "NC", "DAC", "TTC", "switch"]
ALL_KEYS = KEYS + [
    "H",
    "R",
    "comfort",
    "direction",
    "pass_progress_loss",
    "matched_progress_loss",
    "low_pass",
    "high_pass",
]
BASE = ("D0", "FullFP", "D0freq", "B")
METHODS = ("H1", "H2", "H3", "H4")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write(path, v):
    data = json.dumps(v, allow_nan=False, separators=(",", ":")) + "\n"
    assert len(data.encode()) < 330000, (path, len(data))
    path.write_text(data)


def measures(lab, z, native):
    validate(lab[..., :7], lab[..., 7].astype(bool), lab[..., 8])
    s, nc, dac, p, ttc, c, d, f, y = np.moveaxis(lab, -1, 0)
    out = dict(
        S=s,
        F=f,
        P=p,
        NC=nc,
        DAC=dac,
        TTC=ttc,
        R=f * s,
        comfort=c,
        direction=d,
        pass_progress_loss=(1 - s) * f,
        high_pass=f * (s >= 0.90),
        low_pass=f * (s < 0.80),
    )
    if (z < 0).all():
        assert np.all(z == -1)
        return out
    assert np.isin(z, range(8)).all()
    h = (y == z[:, None]).astype(float)
    m = h * f
    out.update(
        H=h,
        FH=m,
        FHS=m * s,
        FHP=m * p,
        matched90=m * (s >= 0.90),
        matched_progress_loss=m * (1.0 - p) * 5 / 12,
        switch=(z != native).astype(float),
    )
    np.testing.assert_allclose(out["FHS"], (7 * m + 5 * out["FHP"]) / 12, atol=1e-6)
    return out


def gap(a, b, g, raw=False):
    t = {k: a[k].astype(float) - b[k] for k in a if k in b}
    if raw:
        return t
    return summary(t, g)


def decision(v):
    req = {"FH": 0, "FHS": 0, "S": -0.5, "F": -1}
    achieved = {
        k: bool(v[k][1] > d) if d == 0 else bool(v[k][1] >= d)
        for k, d in req.items()
        if k in v
    }
    return dict(
        required=req,
        achieved=achieved,
        accepted=all(achieved.values()) if len(achieved) == 4 else None,
    )


def within(a, labels, logs):
    result = {}
    for i in range(8):
        m = labels == i
        if m.any():
            result[str(i)] = dict(
                rows=int(m.sum()),
                logs=len(set(logs[m])),
                level=summary({k: v[m] for k, v in a.items() if k in KEYS}, logs[m]),
            )
    return result


def geo_table(current, lab, old, geo, near, g):
    d, yaw, trend, lat, y = np.moveaxis(geo, -1, 0)
    obs = lab[..., 0]
    p = lab[..., 3]
    ok = lab[..., 7]
    h = y == current[:, None]
    dist = np.stack(
        (abs(d - 5), abs(abs(yaw) - 13), abs(abs(yaw) - 4.5), abs(abs(trend) - 0.25)),
        -1,
    )
    ret = {}
    for i, j in sorted(
        set(
            zip(
                np.broadcast_to(current[:, None], y.shape)[~h].tolist(),
                y[~h].astype(int).tolist(),
            )
        )
    ):
        mask = (current[:, None] == i) & (y == j)
        assert mask.any() and i != j
        a = np.flatnonzero(mask.any(-1))
        k = f"{i}_to_{j}"
        diff = obs - old[..., 0]
        rows = dict(delta_S=diff * mask, mass=mask, F=ok * mask, near=near & mask)
        rec = summary(rows, g)

        def info(v):
            return np.quantile(v[mask], [0.25, 0.5, 0.75]).tolist()

        ret[k] = dict(
            keys=int(mask.sum()),
            scenes=len(a),
            logs=len(set(g[a])),
            raw_diff_S=float(100 * diff[mask].mean()),
            raw_S=float(100 * obs[mask].mean()),
            pass_rate=float(ok[mask].mean()),
            near=int(near[mask].sum()),
            full=rec,
            lateral_m=info(lat),
            progress=info(p),
            distance=info(d),
            yaw_deg=info(yaw),
            step_change=info(trend),
            median_abs_margin=np.median(dist[mask], 0).tolist(),
        )
    assert sum(k["keys"] for k in ret.values()) == int((~h).sum())
    return dict(
        pairs=ret,
        miss=int((~h).sum()),
        near_miss=int((near & ~h).sum()),
        passed_miss=int((ok.astype(bool) & ~h).sum()),
        total_keys=int(h.size),
    )


def subsets(a, b, sw, g):
    delta = gap(a, b, g, True)
    res = {}
    for label, m in [("switched", sw), ("same", ~sw)]:
        n = int(m.sum())
        out = dict(n=n, logs=len(set(g[m])))
        if n:
            out["conditional"] = summary({k: v[m] for k, v in delta.items()}, g[m])
            out["contribution"] = summary(
                {k: v * m.reshape(-1, *([1] * (v.ndim - 1))) for k, v in delta.items()},
                g,
            )
        res[label] = out
    return res


def main(root, out):
    out.mkdir(parents=True, exist_ok=True)
    record = []
    for i, proof in enumerate(json.loads((root / "direct-checks.json").read_bytes())):
        path = root / f"outcomes-{i}.npz"
        assert sha(path) == proof["outcome"]
        with np.load(path) as a:
            names = a["names"].tolist()
            y, z, g, geo, border = [a[k] for k in ("y", "z", "logs", "geo", "border")]
        n = len(g)
        assert len(np.unique(g)) == proof["logs"] and n == proof["frames"]
        v = {k: measures(y[:, j], z[:, j], z[:, 0]) for j, k in enumerate(names)}
        dest = out / str(n)
        dest.mkdir(exist_ok=True)
        overall = {name: summary(a, g) for name, a in v.items()}
        write(dest / "levels.json", overall)
        for tag in BASE:
            j = names.index(tag)
            diff = {}
            for k, a in v.items():
                if k == tag:
                    continue
                q = names.index(k)
                d = gap(a, v[tag], g)
                b = dict(difference=d, gate=decision(d))
                if k not in ("A", "B", "IL") and tag != "B":

                    def outcome(c):
                        r = v[c]
                        return r["S"], r["F"].astype(bool), r["H"].astype(bool)

                    tab = paired(outcome(tag), outcome(k), g)
                    for key, other in [
                        ("delta_S", "S"),
                        ("delta_pass_hit", "FH"),
                        ("delta_hit_R", "FHS"),
                    ]:
                        np.testing.assert_allclose(tab[key], d[other], atol=1e-6)
                    b["cross"] = tab
                    b["swapped"] = subsets(a, v[tag], z[:, q] != z[:, j], g)
                diff[k] = b
            write(dest / ("vs-" + tag + ".json"), diff)
        for j, k in enumerate(names):
            if k in ("B", "A", "IL"):
                continue
            extra = geo_table(z[:, j], y[:, j], y[:, 0], geo[:, j], border[:, j], g)
            extra["strata"] = {
                label: within(v[k], z[:, ref], g)
                for label, ref in (("native", 0), ("current", j))
            }
            if k != "D0":
                t = np.bincount(
                    (z[:, 0] * 8 + z[:, j]).astype(int), minlength=64
                ).reshape(8, 8)
                extra["transitions"] = t.tolist()
                extra["changed"] = int(n - t.trace())
                extra["switch_summary"] = summary({"changed": (z[:, 0] != z[:, j])}, g)
            write(dest / ("class-" + k + ".json"), extra)
        d = {
            n: gap(v["H3"], v[n], g)
            for n in ("FullFP", "D0", "H2", "H4", "D0freq", "B")
        }
        record.append(
            dict(frames=n, primary=n == 992, comparisons=d, gate=decision(d["FullFP"]))
        )
        print(n, record[-1]["gate"]["achieved"])
    write(out / "primary.json", record)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("out", type=Path)
    main(**vars(ap.parse_args()))
