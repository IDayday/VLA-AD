"""Check logged trajectories, proposed holds and gentle braking on the log replay."""

from core import *

sys.path.insert(0, str(BASE / "gridstart18/snapshot/gridpilot18"))
import replay as rp


def setup():
    global refs
    refs = json.loads(raw(BASE / "gridstart18/snapshot/meta/train103.json"))
    assert mem("tokens").tolist() == [r["token"] for r in refs]
    rp.init()


def scene(i):
    x = rp.Replay(dict(refs[i], i=i, prev=None), refs, None, None)
    x.human = np.ones(8)
    return x


def gentle(x):
    v = x.speed
    t = np.arange(1.0, 9.0) * 0.5
    return np.array(
        [
            np.column_stack([v * u * (1 - np.exp(-t / u)) + a * (t / 4) ** 2 * (2 - t / 4), t * 0, t * 0])
            for u in [0.2, 0.4, 0.6, 1.0]
            for a in [0, 0.1, 0.26, 0.35, 0.5, 0.8, 1, 1.5, 2, 3]
        ],
        "f",
    )


if __name__ == "__main__":
    setup()
    a = np.load(W / "gaps.npy")
    for i in a[a[:, 9] == 0, 0].astype(int):
        t = time.time()
        x = scene(i)
        p = gentle(x)
        z, y, _ = x.batch(p)
        m, k, c = rp.screen(x, p, z, y)
        print(
            "speed",
            x.speed,
            "count",
            len(p),
            "time",
            time.time() - t,
            "valid",
            np.unique(m, return_counts=True),
            "span",
            np.ptp(p[m == 0, -1, 0]) if (m == 0).any() else 0,
        )
        print(
            np.unique(y, axis=0)[:3],
            np.round(
                np.c_[
                    p[:10, -1, 0],
                    z[:10, -1, 0] - x.o[0],
                    z[:10, -1, 1] - x.o[1],
                    m[:10],
                    k[:10, 0],
                    c[:10, 0],
                ],
                3,
            ),
        )
