"""Keep original E4 unchanged. Recalculate metrics from private outputs after log split."""

from design import *


def main():
    rr = rows()
    a = cache()
    idx = split()["test"]
    v = a["valid"][idx]
    known = a["known"][idx]
    ref = a["m"][idx]
    t = a["t"][idx]
    assert v.sum() == 1761 and known.sum() == 1635
    out = {}
    for phase in ["ctrl1", "ctrl2"]:
        pub = get(kit.parent / "code/noisemap19" / (phase + ".json"))
        for arm, label in zip(
            "AB", ["init", "explicit"] if phase == "ctrl1" else ["step4", "shared"]
        ):
            buf = []
            for i in range(16):
                p = old / phase / arm / f"{i:02d}.npz"
                with np.load(p) as z:
                    d = dict(z)
                with np.load(old / "verify" / phase / arm / p.name) as z:
                    assert np.max(
                        abs(d["score"] - z["score"])
                    ) < 1e-6 and np.array_equal(d["lane"], z["lane"])
                    assert z["idx"].tolist() == [rr[j]["idx"] for j in d["idx"]]
                    d.update(z)
                buf.append(d)
            x = join(buf, [rr[j] for j in idx])
            for key in ("base", label):
                fields = []
                for k in ("p", "score", "lane", "xy"):
                    y = x[k].reshape(len(v), 4, 13, *x[k].shape[2:])
                    fields.append(
                        y[
                            :, :, [0] * 12 if key == "base" else list(range(1, 13))
                        ].reshape(len(v), 4, 3, 4, *y.shape[3:])
                    )
                p, y, l, xy = fields
                good = ok(y)
                d = ade(p, t[:, None, None])
                hit = d <= 0.5
                modehit = (
                    mode(xy, x["v"][:, None, None, None], l) == ref[:, None, None]
                ) & good
                vals = dict(
                    ade=d,
                    hit=hit & good,
                    passes=good,
                    raw=hit,
                    semantic=modehit,
                    score=100 * y[..., 0],
                )
                got = {
                    k: float(z.mean((1, 2))[known if k == "semantic" else v].mean())
                    for k, z in vals.items()
                }
                assert all(
                    abs(value - pub["base" if key == "base" else arm]["all"][k])
                    < 1.0e-5
                    for k, value in got.items()
                )
                out[key] = got
                if key == "explicit":
                    q = np.bincount((2 * hit + good).transpose(0, 3, 1, 2)[v].ravel())
                    assert q.tolist() == [4314, 14382, 288, 2148]
                    out["far_fail_pass_near_fail_pass"] = q
    put(out3 / "old.json", out)


if __name__ == "__main__":
    main()
