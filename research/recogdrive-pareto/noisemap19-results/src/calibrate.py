"""Calibrate only on the inner logs. Thresholds are frozen before outer evaluation."""

from design import *


def summary(tag, part):
    directory = out3 / tag / part
    extra = part == "extra"
    r = rows(extra)
    ix = (
        np.arange(len(r))
        if extra
        else split()[{"check": "train"}.get(part, part)][
            : dict(tiny=8, mini=64).get(tag)
        ]
    )
    rr = [r[i] for i in ix]
    a = {k: v[ix] for k, v in cache(extra).items()}
    settings = get(directory / "settings.json")
    files = sorted(directory.glob("*.npz"))
    seeds = 1 if tag in ("tiny", "mini") else 3
    reps = 2 if seeds == 1 else 4
    assert len(files) == (4 if tag == "tiny" else 16)
    data = join([dict(np.load(f)) for f in files], rr)
    assert data["err"].max() < 0.001 and np.array_equal(data["v"], a["v"])
    code = data["feat"][:, :, 20:]
    diff = np.linalg.norm(code[:, ::2] - code[:, 1::2], axis=-1) > 0
    pairs = a["valid"].reshape(-1, 2, 2).all(-1) & diff
    sem = (
        pairs
        & a["known"].reshape(-1, 2, 2).all(-1)
        & (a["m"][:, ::2] != a["m"][:, 1::2])
    )
    assert pairs.any() and sem.any()
    n = len(rr)

    def view(k):
        x = data[k]
        return x.reshape(n, reps, -1, 4, *x.shape[2:]).swapaxes(1, 2)

    p, y, l, xy = [view(k) for k in ("p", "score", "lane", "xy")]
    z = data["stats"].reshape(n, reps, -1, 4, 12).swapaxes(1, 2)
    assert p.shape[1] == 1 + (len(settings) - 1) * seeds
    ci = bootstrap(rr)
    result = {
        "logs": len(logs(rr)[0]),
        "frames": n,
        "valid": a["valid"].sum(),
        "known": a["known"].sum(),
        "pairs_by_bank": pairs.sum(0),
        "semantic_pairs_by_bank": sem.sum(0),
        "equal_requests": (~diff).sum(0),
        "n_settings": len(settings),
        "max_err": data["err"].max(),
        "repeats": reps,
        "seeds": seeds,
        "points": [],
        "effects": {},
    }
    j = 0
    book = {}
    for label, g in settings:
        sl = slice(j, j + (1 if label == "base" else seeds))
        j = sl.stop
        q = p[:, sl]
        s = y[:, sl]
        f = ok(s)
        d = ade(q, a["t"][:, None, None])
        l0 = l[:, sl]
        u = mode(xy[:, sl], a["v"][:, None, None, None], l0)
        sem_hit = (u == a["m"][:, None, None]) & (u >= 0)
        r, margin = response(q, a["t"])
        assert np.max(abs(r)) <= 1.0001
        pairmean = lambda x: x.reshape(n, -1, reps, 2, 2).mean(-1)
        avg = lambda x, mask=pairs: float(x.mean((1, 2))[mask].mean())
        s1 = lambda x: x.mean(2).transpose(0, 2, 1)[pairs].mean(0)
        v = dict(
            R=r,
            margin=margin,
            F=pairmean(f),
            PDMS=pairmean(s[..., 0] * 100),
            EP=pairmean(s[..., 3]),
            ADE=pairmean(d),
            H=pairmean((d <= 0.5) & f),
            raw=pairmean(d <= 0.5),
            unknown=pairmean(l0 < 0),
            shift=pairmean(ade(q, p[:, :1])),
        )
        for key, i in zip(["NC", "DAC", "TTC", "comfort", "DDC"], [1, 2, 4, 5, 6]):
            v["fail_" + key] = pairmean(s[..., i] < 0.999999)
        vsem = dict(
            proxy=pairmean(sem_hit),
            S=pairmean(sem_hit & f),
            dual=(sem_hit & f).reshape(n, -1, reps, 2, 2).all(-1),
        )
        row = dict(
            label=label,
            gain=g,
            **{k: avg(x) for k, x in v.items()},
            **{k: avg(x, sem) for k, x in vsem.items()},
        )
        row.update(
            per_seed={k: s1(v[k]) for k in ["R", "F", "PDMS", "ADE", "H"]},
            near_pass_table=np.bincount(
                (2 * (d <= 0.5) + f).transpose(0, 3, 1, 2)[pairs.repeat(2, 1)].ravel(),
                minlength=4,
            ),
            rms=np.sqrt(z[:, sl].mean((0, 1, 2, 3))[:6]),
            saturation=z[:, sl].mean((0, 1, 2, 3))[6:],
        )
        # Full-target legacy denominators in addition to the matched-pair estimand.
        row["legacy"] = dict(
            ADE=avg(d, a["valid"]),
            F=avg(f, a["valid"]),
            PDMS=avg(s[..., 0] * 100, a["valid"]),
            hit=avg((d <= 0.5) & f, a["valid"]),
            S=avg(sem_hit & f, a["known"]),
        )
        result["points"].append(row)
        book[label, g] = {k: x.mean((1, 2)) for k, x in {**v, **vsem}.items()}
        if label == "base":
            assert abs(row["R"]) < 1e-5
    if part in ("test", "extra"):
        for key, c in get(out3 / "frozen_plus.json")["comparisons"].items():
            if not c:
                continue
            a0, b0 = book[tuple(c["a"])], book[tuple(c["b"])]
            effect = {
                k: ci(
                    (a0[k] - b0[k])
                    * (
                        1 if k in ("R", "margin", "ADE", "shift", "PDMS", "EP") else 100
                    ),
                    sem if k in vsem else pairs,
                )
                for k in a0
            }
            result["effects"][key] = effect
        for label in ["shared", "explicit", "init", "step4"]:
            for b in ("random", "full"):
                left = book[label + "_valid", 1.0]
                right = book[label + "_" + b, 1.0]
                result["effects"][label + "_vs_" + b] = {
                    k: ci((left[k] - right[k]) * (100 if k == "F" else 1), pairs)
                    for k in ["F", "R", "PDMS", "ADE"]
                }
    put(directory / "result.json", result)
    print(tag, part, result["pairs_by_bank"], result["semantic_pairs_by_bank"])
    for x in result["points"]:
        if x["gain"] in (0, 1) and (
            x["label"].endswith("valid") or x["label"] == "base"
        ):
            print(
                x["label"],
                *[round(x[k], 5) for k in ("R", "F", "PDMS", "proxy", "S", "ADE")],
            )
    return result


def freeze(res):
    pts = res["points"]

    def choose(channel, metric):
        left = [x for x in pts if x["label"] == "explicit_valid"]
        right = [x for x in pts if x["label"] == channel + "_valid"]
        upper = min(max(x[metric] for x in q) for q in (left, right))
        lower = pts[0][metric] if metric == "proxy" else 0.0
        for i in reversed(range(1, int(upper * 20 + 1.0e-8) + 1)):
            target = i / 20
            if target <= lower:
                continue
            x, y = (
                [t for t in q if abs(t[metric] - target) <= 0.02] for q in (left, right)
            )
            if not x or not y:
                continue
            a, b = (min(s, key=lambda t: t["gain"]) for s in (x, y))
            return dict(
                a=[a["label"], a["gain"]],
                b=[b["label"], b["gain"]],
                metric=metric,
                target=target,
                actual=[a[metric], b[metric]],
            )
        return None

    table = {
        c + "_" + metric: choose(c, metric)
        for c in ["shared", "step4", "init"]
        for metric in ["R", "proxy"]
    }
    # Exploratory close matches from calibration R only, locked before reading test.
    for label, ga, gb in [
        ("close_low", 0.09375, 0.3125),
        ("close_high", 0.1875, 0.8125),
    ]:
        table[label] = dict(
            a=["explicit_valid", ga], b=["shared_valid", gb], metric="R"
        )
    grid = [
        [x["label"], x["gain"]]
        for x in pts
        if x["gain"] in (0, 0.125, 0.25, 0.5, 0.75, 1.0)
    ]
    for x in table.values():
        if x:
            for k in "ab":
                if x[k] not in grid:
                    grid.append(x[k])
    put(out3 / "frozen_plus.json", dict(settings=grid, comparisons=table))
    print(table)


if __name__ == "__main__":
    import sys

    tag, part = sys.argv[1:3]
    a = summary(tag, part)
    if tag == "study" and part == "cal":
        freeze(a)
