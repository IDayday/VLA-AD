"""Independent base draws for query and final deployment. Also raw-noise control."""

from cross_ic import *
from common19 import W, load as collect, get
from drive import Run
from retime import dist

co = get(W / "acohort.json")
rr = co["pilot"] + co["cal"] + co["eval"]


class Extra(Run):
    def __init__(self, m, data, out, tag):
        super().__init__(m, data, out, tag)
        train = co["fit"]
        a = collect(W / "a_base", co["all"], "p")
        p = dist(a["p"][32 : 32 + len(train)])
        z = random(train, 41004, (16, 6, 8, 3), "cpu").numpy()[:, :, 0]
        self.dirs = []
        for s in range(3):
            ids = np.random.default_rng(5591 + s).integers(len(train), size=len(train))
            v = (
                (p[ids] - p[ids].mean(1, keepdims=True))[..., None, None] * z[ids]
            ).mean((0, 1))
            self.dirs.append(v / np.linalg.norm(v))

    def __call__(self, ids, pair, h, state, ctx, first):
        a = random(pair, 42300, (3, 68, 6, 8, 3), dev)
        b = random(pair, 41004, (16, 6, 8, 3), dev)
        c = b[:, :4, None, None].expand(-1, -1, 3, 9, -1, -1, -1).clone()
        c[:, :, :, :, 0] += torch.as_tensor(
            np.array(self.dirs)[:, None]
            * np.linspace(-1, 1, 9)[None, :, None, None]
            * np.sqrt(0.1),
            dtype=torch.float32,
            device=dev,
        )
        with k.share(self.m):
            p, lat = self.decode(
                ctx, torch.cat([a.flatten(1, 2), c.flatten(1, 3)], dim=1)
            )
        return dict(p=p.cpu().numpy(), latency=lat)


if __name__ == "__main__":
    device.rows = lambda extra: rr
    device.cache = lambda extra: {}
    assert world in (1, 16)
    driver(Extra, W / ("fresh16" if world == 16 else "fresh"))
