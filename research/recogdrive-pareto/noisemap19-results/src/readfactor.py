"""Fixed denominator, within-target averages, paired log resampling."""

from data19 import *

names = ["inverse", "fixed", "matched", "redraw"]
arms = ["D0", "DS", "N0", "NS"]


def splits(a):
    v = a["valid"]
    d = a["direct"]
    r = a["recovered"]
    return dict(
        all=v,
        saved=v & ~d & r,
        old=v & d & r,
        direct_only=v & d & ~r,
        neither=v & ~d & ~r,
    )


def fields(a, p, y, xy, l):
    t = a["t"][:, :, None]
    dist = ade(p, t)
    f = ok(y)
    known = l >= 0
    label = mode(xy, a["v"][:, None, None], l)
    S = (label == a["m"][:, :, None]) & f & known
    H = f & (dist <= 0.5)
    return dict(
        H=H,
        S=S,
        joint=H & S,
        S_only=S & ~H,
        F=f,
        ADE=dist,
        tracked=ade(xy, a["xy"][:, :, None]),
        H25=f & (dist <= 0.25),
        H100=f & (dist <= 1),
        unknown=~known,
        lane=(l == a["l"][:, :, None]) & f & known,
        travel=np.abs(features(xy, 0)[0] - features(a["xy"], 0)[0][:, :, None]),
        PDMS=y[..., 0] * 100,
    )


semantic = ["S", "joint", "S_only", "lane"]


def measure(f, sel, known):
    out = dict(n=sel.sum(), known=(sel & known).sum())
    for key, x in f.items():
        mask = sel & known if key in semantic else sel
        a = x[mask]
        out[key] = float(a.mean()) if a.size else None
        if key in ("H", "S", "F", "joint"):
            out[key + "_counts"] = [
                a.sum(),
                a.size,
                a.any(1).sum(),
                (a.mean(1) >= 0.75).sum(),
                len(a),
            ]
    return out


def pull(x, source, arm):
    block = [0, 76, 332, 408][arm]
    i = block + source * (4 if arm % 2 == 0 else 64)
    n = 4 if arm % 2 == 0 and source < 3 else 64
    a = x[:, i : i + n].reshape(len(x), 4, -1, *x.shape[2:])
    return a if n == 64 else a.repeat(16, axis=2)


def summarize(tag):
    path = root / "P2/P2.1" / tag
    extra = tag == "extra"
    rr = rows(extra)
    a = cache(extra)
    with_files = sorted(path.glob("*.npz"))
    assert len(with_files) == 16
    data = join([dict(np.load(f)) for f in with_files], rr)
    assert data["delta"].max() < 0.001
    par = [get(f) for f in path.glob("parity*.json")]
    assert len(par) == 16
    costs = [get(f) for f in path.glob("cost*.json")]
    out = dict(
        frames=len(rr),
        logs=len(logs(rr)[0]),
        scored=sum(t["plans"] for t in costs),
        fallback=sum(t["slow"] for t in costs),
        rank_max_s=max(t["seconds"] for t in costs),
        max_anchor=data["delta"].max(),
        direction_norm=data["directions"].mean(0),
        step_raw_floor_clip_energy=data["step"].mean(0),
        max_err={k: np.max([p[k] for p in par]) for k in par[0]},
        sampler_train_flip_H_F=np.array([p["training_flip_h_f"] for p in par])
        .reshape(-1, 2)
        .sum(0),
        statistics={},
        effects={},
    )
    ci = bootstrap(rr)
    groups = splits(a)
    for j, src in enumerate(names):
        series = {}
        for b, arm in enumerate(arms):
            f = fields(a, *[pull(data[k], j, b) for k in ("p", "score", "xy", "lane")])
            if j == b == 0:
                assert (f["H"] == a["recovered"][:, :, None]).all()
            out["statistics"][src + "/" + arm] = {
                n: measure(f, v, a["known"]) for n, v in groups.items()
            }
            series[arm] = {k: x.mean(-1) for k, x in f.items()}
        if j == 0:
            inv = series
        for k in ("H", "S", "F", "ADE", "PDMS"):
            mask = a["saved"] & (a["known"] if k == "S" else True)
            d, s, n, u = [series[b][k] for b in arms]
            vs = {
                "N0-D0": n - d,
                "DS-D0": s - d,
                "NS-N0": u - n,
                "NS-DS": u - s,
                "interaction": u - n - s + d,
            }
            if j:
                vs.update(
                    {
                        "inverse-" + src + "-" + arm: inv[arm][k] - series[arm][k]
                        for arm in arms
                    }
                )
            for label, v in vs.items():
                key = src + "/" + k + "/" + label
                v = v * (100 if k in ("H", "S", "F") else 1)
                out["effects"][key] = dict(
                    target=ci(v, mask),
                    frame=ci((v * mask).sum(1) / mask.sum(1).clip(1), mask.any(1)),
                )
    put(path / "result.json", out)
    for arm in arms:
        x = out["statistics"]["inverse/" + arm]["saved"]
        print(
            tag,
            arm,
            [x[k] for k in ("H_counts", "S_counts", "F", "ADE", "tracked", "PDMS")],
        )
    print(
        out["effects"]["fixed/S/inverse-fixed-NS"],
        out["max_err"],
        out["sampler_train_flip_H_F"],
    )


if __name__ == "__main__":
    for tag in ["extra", "full"]:
        summarize(tag)
