"""A2. Post hoc geometric sensitivity of conditional choices to the lead vehicle clock."""
import os, sys, gzip, json, multiprocessing as mp, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(os.environ["BANK_ROOT"]) / "interact19"))
import reserve19 as r
import shapely as sh
from lanes19 import compress


def swept(track, shift):
    t = np.arange(41)
    u = t + shift * np.sin(np.pi * t / 40) ** 2
    v = np.column_stack(
        [
            np.interp(u, t, np.unwrap(y) if j == 2 else y)
            for j, y in enumerate(track[:, 1:].T)
        ]
    )
    a = v[:, 2, None]
    x = v[:, 3, None] * np.array([0.5, 0.5, -0.5, -0.5])
    y = v[:, 4, None] * np.array([0.5, -0.5, -0.5, 0.5])
    xy = (
        np.stack([x * np.cos(a) - y * np.sin(a), y * np.cos(a) + x * np.sin(a)], 2)
        + v[:, None, :2]
    )
    return sh.convex_hull(sh.multipoints(np.concatenate([xy[:-1], xy[1:]], axis=1)))


def one(z):
    ls = z["labels"]
    metrics = {}
    if ls:
        x = r.scene(z["row"])
        assert x.r["token"] == z["token"]
        p = np.array([l["plan"] for l in ls], "f")
        q = np.concatenate([r.sim(x.c, p)[:, :, :3], r.plan_dynamics(x, p)[:, :, :3]])
        body = r.body_sweeps(x.c, q)
        tr = r.tracks(x)[z["actor"]]
        for j in [-4, 0, 4]:
            gap = sh.distance(body, swept(tr, j)[None]).min(1).reshape(2, -1).min(0)
            for i, l in enumerate(ls):
                l[str(j)] = bool(gap[i] >= 0.1)
        for i, l in enumerate(ls):
            assert l["lead"] == z["actor"]
            l["entry"] = 0
    for k in ["all", "score", "physical", "evidence"]:
        if k == "evidence":
            chosen = []
            for key in ["follow", "paced", "conflict", "other"]:

                def label(l):
                    if l["action"] == "follow":
                        return "follow"
                    if l["counterfactual"]:
                        return (
                            "paced"
                            if z["cruise"] and l["ahead_of_cruise_m"] <= 0.5
                            else "conflict"
                        )
                    return "other"

                part = [l for l in ls if label(l) == key]
                if part:
                    chosen.extend(compress(part, "score")[:1])
            chosen = (chosen + [l for l in compress(ls, "score") if l not in chosen])[
                :8
            ]
        else:
            chosen = compress(ls, k)

        def pair(a):
            stay = any(l["action"] == "follow" for l in a)
            changes = [l for l in a if l["action"] != "follow" and l["counterfactual"]]
            return [
                int(stay and bool(changes)),
                int(
                    stay
                    and z["cruise"]
                    and any(l["ahead_of_cruise_m"] <= 0.5 for l in changes)
                ),
            ]

        m = pair(chosen)
        if k == "all":
            assert m == [int(z["all"][key]) for key in ("choice", "paced")]
        metrics[k] = m + sum(
            [
                pair([l for l in chosen if all(l[str(j)] for j in group)])
                for group in [[0], [-4], [4], [-4, 0, 4]]
            ],
            [],
        )
    return z["moving"], metrics


if __name__ == "__main__":
    from common19 import csvwrite, W

    start = time.monotonic()
    r.load19()
    stats = []
    with mp.get_context("fork").Pool(4, initializer=r.init) as pool:
        for tag in ["checkpaced", "replication"]:
            records = [
                json.loads(gzip.decompress(f.read_bytes()))
                for f in sorted(
                    (Path(os.environ["BANK_ROOT"]) / "interact19" / tag).glob(
                        "*.json.gz"
                    )
                )
            ]
            res = pool.map(one, [z for z in records if z["active"]])
            for k in ["all", "score", "physical", "evidence"]:
                for level in ["any", "moving", "slow"]:
                    v = [
                        z[k]
                        for moving, z in res
                        if level == "any" or moving == (level == "moving")
                    ]
                    names = [
                        y + "_" + x
                        for y in ["original", "nominal", "lag", "early", "robust"]
                        for x in ["choice", "paced"]
                    ]
                    stats.append(
                        dict(
                            fold=tag,
                            rule=k,
                            layer=level,
                            n=len(v),
                            **dict(zip(names, np.sum(v, 0)))
                        )
                    )
    csvwrite(W / "exports/traffic.csv", stats)
    print(len(stats), time.monotonic() - start)
