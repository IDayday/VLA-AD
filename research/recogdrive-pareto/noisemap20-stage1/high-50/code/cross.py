"""Decompose the two existing D0 reports using the observed routes and cached controls only."""
from pathlib import Path
import argparse, os, json
import numpy as np
from primary import raw, delta, intervals, save, read, path, root
from comparison import filtered, reference, g, qroot, parts


def table(data, turn):
    a, b = data
    for name in ["row", "fold", "turn"]:
        np.testing.assert_array_equal(a[name], b[name])
    use = (a["fold"] == 2) & (a["turn"] == turn)
    ids = a["row"][use]
    n = len(ids)
    assert n == (256, 64)[turn]
    w = reference[ids]
    h = filtered[ids]
    assert np.all((h & ~w) == 0)
    m = w.sum(1)
    assert min(m) >= 1
    group = g[ids]
    z = [d["pi"][use].argmax(-1) for d in data]
    rows = np.arange(n)

    def bylog(v, where=None):
        if where is None:
            where = np.ones(n, dtype=bool)
        assert v.shape == (n,)
        return {
            int(j): float(v[where & (group == j)].mean())
            for j in np.unique(group[where])
        }

    def compare(values):
        x, y = values
        return dict(
            full=intervals(x), high=intervals(y), high_minus_full=intervals(delta(y, x))
        )

    info = {}
    for i, which in enumerate(["full", "high"]):
        info[which] = dict(
            counts=np.bincount(z[i], minlength=8).tolist(),
            in_full=int(w[rows, z[i]].sum()),
            in_high=int(h[rows, z[i]].sum()),
            hit_full=bylog(w[rows, z[i]]),
            hit_high=bylog(h[rows, z[i]]),
        )
    for d in info.values():
        for k in ("hit_full", "hit_high"):
            d[k] = intervals({k: d[k]})[k]
    same = z[0] == z[1]
    route_counts = np.bincount(8 * z[0] + z[1], minlength=64).reshape(8, 8)
    assert route_counts.trace() == same.sum()
    cross = {}
    extra = []
    for model, d in zip(["full", "high"], data):
        y = d["y"][use]
        f = d["F"][use]
        s = d["score"][use]
        assert y.shape == f.shape == (n, 145)
        A = s[:, :16].reshape(n, 2, 8, 7)
        F = f[:, :16].reshape(n, 2, 8)
        Y = y[:, :16].reshape(n, 2, 8)
        for idx, req in enumerate(["full", "high"]):
            chosen = A[rows, :, z[idx]]
            ok = F[rows, :, z[idx]]
            match = Y[rows, :, z[idx]] == z[idx][:, None]
            pdms = chosen[..., 0]
            C = parts(chosen.reshape(-1, 7), ok.ravel())
            v = {
                k: a.reshape(n, 2).mean(1)
                for k, a in C.items()
                if k
                in (
                    "PDMS",
                    "progress",
                    "F",
                    "NC",
                    "DAC",
                    "TTC",
                    "gate_loss",
                    "progress_loss",
                    "ttc_loss",
                    "comfort_loss",
                )
            }
            v.update(
                R=(pdms * ok).mean(1),
                good80=((pdms >= 0.8) & ok).mean(1),
                good90=((pdms >= 0.9) & ok).mean(1),
                hit=(match & ok).mean(1),
            )
            cross[(model, req)] = v
        ctrl = {}
        den = np.maximum(m * (m - 1), 1)
        for threshold in [0, 80, 90]:
            correct = (
                (Y == np.arange(8))
                & F
                & w[:, None, :]
                & (A[..., 0] >= threshold / 100.0)
            )
            hit = correct.sum(-1)
            stable = correct.all(1).sum(-1)
            ctrl[f"both{threshold}"] = bylog((hit * (hit - 1)).mean(1) / den, m >= 2)
            ctrl[f"stable{threshold}"] = bylog(stable * (stable - 1) / den, m >= 2)
            ctrl[f"single{threshold}"] = bylog(hit.mean(1) / m)
            ctrl[f"solo{threshold}"] = bylog(
                f[:, 16] & (s[:, 16, 0] >= threshold / 100.0)
            )
            pool = (
                np.eye(8, dtype=bool)[y[:, 17:81]]
                & f[:, 17:81, None]
                & (s[:, 17:81, 0] >= threshold / 100.0)[..., None]
            )
            cls = pool.any(1)
            for k, x in dict(
                classes=cls.sum(-1),
                witness=(cls & w).sum(-1) / m,
                outside=(cls & ~w).sum(-1),
                none=~cls.any(-1),
                candidate=pool.any(-1).mean(-1),
            ).items():
                ctrl[f"pool_{k}{threshold}"] = bylog(x)
        ctrl["matched_R"] = bylog(
            (A[..., 0] * F * (Y == np.arange(8)) * w[:, None]).sum((1, 2)) / (2 * m)
        )
        ctrl["solo_R"] = bylog(f[:, 16] * s[:, 16, 0])
        extra.append(ctrl)
    named = {}
    for (model, req), v in cross.items():
        named["model_" + model + "_route_" + req] = intervals(
            {k: bylog(col) for k, col in v.items()}
        )
    G1, G2, R1, R2, total = {}, {}, {}, {}, {}
    generator, route, same_piece, switch_piece = {}, {}, {}, {}
    for k in cross[("full", "full")]:
        ff, fh, hf, hh = [
            cross[(a, b)][k]
            for a, b in [
                ("full", "full"),
                ("full", "high"),
                ("high", "full"),
                ("high", "high"),
            ]
        ]
        assert np.array_equal(ff[same], fh[same]) and np.array_equal(hf[same], hh[same])
        conditioned = ((hf - ff) + (hh - fh)) / 2
        switching = ((fh - ff) + (hh - hf)) / 2
        np.testing.assert_allclose(conditioned + switching, hh - ff, atol=1.0e-12)
        generator[k] = bylog(conditioned)
        route[k] = bylog(switching)
        G1[k] = bylog(hf - ff)
        G2[k] = bylog(hh - fh)
        R1[k] = bylog(fh - ff)
        R2[k] = bylog(hh - hf)
        total[k] = bylog(hh - ff)
        same_piece[k] = bylog(same * (hh - ff))
        switch_piece[k] = bylog((~same) * (hh - ff))
    named.update(
        {
            k: intervals(v)
            for k, v in dict(
                generator=generator,
                route=route,
                total=total,
                given_full=G1,
                given_high=G2,
                on_full=R1,
                on_high=R2,
                same_choice=same_piece,
                changed_choice=switch_piece,
            ).items()
        }
    )
    return dict(
        frames=n,
        logs=len(set(group)),
        choices=info,
        counts=route_counts.tolist(),
        same=int(same.sum()),
        shared_noise=named,
        quality=compare(extra),
    )


def run(e):
    full = path("D0", 19, e)
    high = qroot / f"curves/{e}/D0-19"
    d = raw(full), raw(high)
    x = {k: table(d, j) for j, k in enumerate(["natural", "turn"])}
    ref = read(qroot / f"matched/{e}/summary.json")
    for name, v in x.items():
        for group_ in ("full", "high", "high_minus_full"):
            for k, col in [
                ("both0", "both_correct"),
                ("stable0", "stable_pair"),
                ("pool_classes0", "0-64-classes"),
                ("pool_candidate0", "0-64-F"),
                ("pool_witness0", "0-64-witness"),
                ("single0", "tracked_F_hit"),
                ("solo0", "F"),
            ]:
                np.testing.assert_allclose(
                    v["quality"][group_][k]["estimate"],
                    ref[name][group_][col]["estimate"],
                    atol=1.0e-10,
                )
    return x


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("epoch", type=int)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    result = run(args.epoch)
    save(args.out, "decomposition", result)
    x = result["natural"]
    print(
        args.epoch,
        "same",
        x["same"],
        "control PDMS",
        [
            x["shared_noise"][k]["PDMS"]["estimate"]
            for k in ("generator", "route", "total")
        ],
    )
