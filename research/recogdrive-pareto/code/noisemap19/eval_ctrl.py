import numpy as np, json, csv, gzip, sys


def control(D, O, pair, c, tgt, ade, by, ok, mode, phase="ctrl1"):
    from analysis19 import resample

    d = {}
    mat = {}
    ctrl = {}
    allrows = []
    for s in "AB":
        q = []
        for i in range(16):
            with np.load(D / phase / s / f"{i:02d}.npz") as z:
                r = dict(z)
            f = D / "verify" / phase / s / f"{i:02d}.npz"
            if f.is_file():
                with np.load(f) as z:
                    assert z["idx"].tolist() == [pair[j]["idx"] for j in r["idx"]]
                    assert np.max(
                        abs(z["score"] - r["score"])
                    ) < 1.0e-6 and np.array_equal(z["lane"], r["lane"])
                    for k in ("score", "lane", "xy"):
                        r[k] = z[k]
            q.append(r)
        x = {k: np.concatenate([r[k] for r in q]) for k in q[0]}
        ids = x["idx"]
        assert len(set(ids)) == len(ids) == 485 and x["token"].tolist() == [
            pair[i]["token"] for i in ids
        ]
        if s == "A":
            first = ids.copy()
        else:
            assert np.array_equal(ids, first)
        l, ci = resample([pair[i] for i in ids])
        valid = c["A"]["valid"][ids]
        ref = c["A"]["mode"][ids]
        known = valid & (ref >= 0)
        t = tgt[ids]
        d[s] = x
        m = mode(x["xy"], x["v"][:, None], x["lane"])
        for name, indices in [(s, range(1, 13)), ("base", [0] * 12)]:

            def z(a):
                return a.reshape(len(ids), 4, 13, *a.shape[2:])[:, :, indices].reshape(
                    len(ids), 4, 3, 4, *a.shape[2:]
                )

            p = z(x["p"])
            y = z(x["score"])
            beh = z(m)
            accept = ok(y)
            err = ade(p, t[:, None, None])
            h = err <= 0.5
            swap = ade(np.take(p, [1, 0, 3, 2], axis=3), t[:, None, None])
            semantic = (beh == ref[:, None, None]) & accept

            def mean(a):
                return a.mean((1, 2))

            measures = dict(
                ade=mean(err),
                swap=mean(swap),
                margin=mean(swap - err),
                hit=mean(h & accept),
                raw=mean(h),
                passes=mean(accept),
                score=100 * mean(y[..., 0]),
                semantic=mean(semantic),
                both=mean(semantic & h),
            )
            mat[name] = measures

            def calc(v):
                return {
                    k: by(a, v & (known if k in ("semantic", "both") else valid))
                    for k, a in measures.items()
                }

            ctrl[name] = dict(
                all=calc(True),
                nav=calc(np.arange(4) < 2),
                sta=calc(np.arange(4) >= 2),
                per_seed=[by((h & accept)[:, :, j].mean(1), valid) for j in range(3)],
            )
    ctrl["baseline_maxdiff"] = float(
        np.max(abs(d["A"]["p"][:, ::13] - d["B"]["p"][:, ::13]))
    )
    assert ctrl["baseline_maxdiff"] < 0.001
    ctrl.update(logs=l, n=len(ids), eligible=int(valid.sum()), known=int(known.sum()))
    for a, b in [("base", "A"), ("base", "B"), ("A", "B")]:
        ctrl[b + "-" + a] = {
            k: ci(v - mat[a][k], known if k in ("semantic", "both") else valid)
            for k, v in mat[b].items()
        }
    (O / (phase + ".json")).write_text(json.dumps(ctrl, indent=2))
    with gzip.open(O / (phase + ".csv.gz"), "wt") as f:
        w = csv.writer(f)
        w.writerow(["token", "log", "arm", "target", "eligible", "known", *mat["A"]])
        for i, j in enumerate(ids):
            for a in mat:
                for k in range(4):
                    w.writerow(
                        [
                            pair[j]["token"],
                            pair[j]["log"],
                            a,
                            k,
                            int(valid[i, k]),
                            int(known[i, k]),
                            *[v[i, k] for v in mat[a].values()],
                        ]
                    )
    print(phase, ctrl["n"], ctrl["logs"], ctrl["eligible"], ctrl["known"], flush=True)
    for name in ("base", "A", "B"):
        print(name, ctrl[name]["all"], ctrl[name]["per_seed"], flush=True)


if __name__ == "__main__":
    from analysis19 import D, O, arrays, pair, coverage, tgt, ade, by, ok, mode

    control(
        D,
        O,
        pair,
        dict(A=coverage(arrays("base1", "A", pair))),
        tgt,
        ade,
        by,
        ok,
        mode,
        *sys.argv[1:],
    )
