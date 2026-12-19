from roadset import *
from blocks19 import co, last
from retime import dist

rr = co["pilot"] + co["cal"] + co["eval"][:64]
folder = W / "checked"
folder.mkdir(exist_ok=True)


def one(i):
    r = rr[i]
    with np.load(last / "solved" / f"{r['idx']}.npz") as v:
        y = v["goal"][[0, -1]]
        assert v["success"][:, [0, -1]].any(0).all()
    with np.load(last / "roads" / f"{r['idx']}.npz") as v:
        j, j2 = meta[str(r["idx"])]["ends"]
        ref = [v[k][j] for k in ("event", "order")]
        assert np.allclose(y, v["y"][[j, j2]]) and y[1] - y[0] >= 3
    with np.load(last / "context.npz") as v:
        speed = v["x"][i, 0]
    buf = raw(r)
    for name in ["C2", "IL"]:
        with np.load(W / "survey" / f"{name}{i//2:02}.npz") as a:
            sel = slice(16 * (i % 2), 16 * (i % 2 + 1))
            p = np.concatenate(
                (a["plan"][:, sel].reshape(-1, 8, 3), a["deploy"][i % 2])
            )
            score = a["scores"][:, sel].reshape(-1, 7)
            adv = a["adv"][:, sel]
            pre = a["adv_before"][:, sel]
        z, c = physical(buf, p)
        delta = abs(z["score"][:128] - score)
        events = ev.label(c, z["x"])
        same = z["path"] & (events["event"] == ref[0]) & (events["order"] == ref[1])
        np.savez(
            folder / f"{name}{i:03}.npz",
            y=z["y"],
            same=same,
            path=z["path"],
            goal=y,
            old=dist(p),
            speed=speed,
            official=z["score"],
            native=score,
            adv=adv,
            pre=pre,
            error=delta.max(0),
        )


if __name__ == "__main__":
    init()
    meta = get(last / "roadmeta.json")
    with mp.get_context("fork").Pool(40, initializer=replay.init) as ex:
        ex.map(one, range(len(rr)))
