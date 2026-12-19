"""Stricter post hoc check for E0 and D. Require the entire timing label and gain to survive both perturbations."""
from protocol import *
from roadset import physical, raw, replay, init, sh, mp
from retime import retime


def check(i):
    z = bundle("hold", i)
    orders = np.r_[0:48, 76:80]
    p = np.stack([retime(q, [-0.15, 0.15]) for q in z["p"][orders]]).reshape(-1, 8, 3)
    u, c = physical(raw(rr[i]), p)
    s = u["score"].reshape(-1, 2, 7)
    np.testing.assert_allclose(s[:48], z["ps"], atol=1e-6)
    lab, _ = classify(z)
    g = sh.line_locate_point(c.centerline.linestring, sh.points(u["x"][..., :2]))
    l, _ = classify(dict(progress=g - g[:, :1], v=z["v"]))
    l = l.reshape(-1, 2)
    mask = (
        (u["path"] & u["F"]).reshape(-1, 2).all(1)
        & z["F"][orders]
        & z["same"][orders]
        & (l == lab[orders, None]).all(1)
    )
    labels = lab[orders]
    score = z["score"][orders, 0]
    floor = np.minimum(score, s[:, :, 0].min(1))

    def win(prefix, end, end_all, extra=0.02):
        ids = np.arange(52)
        prev = mask & (ids < prefix)
        known = np.isin(labels, labels[prev])
        new = mask & ~known & np.isin(ids, end)
        if not (prev.any() and new.any()):
            return False
        return floor[new].max() >= max(
            0.90, score[known & mask & np.isin(ids, end_all)].max() + extra
        )

    return [win(16, e, np.arange(48)) for e in (np.r_[16:32], np.r_[32:48])] + [
        win(12, e, np.r_[0:16, 48:52]) for e in (np.r_[12:16], np.r_[48:52])
    ]


if __name__ == "__main__":
    rr = read("hold")
    init()
    with mp.get_context("fork").Pool(48, initializer=replay.init) as pool:
        x = np.stack(pool.map(check, range(len(rr)))).astype(int)
    csvwrite(
        out / "robust.csv",
        [
            dict(pool=k, hits=v.sum(), **stats(rr, v))
            for k, v in zip(
                ["B", "C", "A4", "D4", "C-B", "D4-A4"],
                [*x.T, x[:, 1] - x[:, 0], x[:, 3] - x[:, 2]],
            )
        ],
    )
    print(x.sum(0))
