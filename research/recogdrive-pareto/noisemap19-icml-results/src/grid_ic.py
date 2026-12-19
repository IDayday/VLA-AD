"""Restore old heads. 16 positive gains, paired and independent. Reuse archived zero."""

from split_ic import X, old
import data19

data19.root = old
from adapt import *


class Grid:
    def __init__(self, m, data, out, opt):
        self.m, self.data = m, data
        keys = config("study")
        mods = nn.ModuleList([head(s) for c, l, s in keys])
        path = out3 / "study/frozen.pt"
        assert sha(path) == get(path.parent / "fit.json")["head_sha256"]
        mods.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        self.heads = [
            a.to(dev).eval().requires_grad_(False)
            for a, (c, l, s) in zip(mods, keys)
            if (c, l) == ("explicit", "valid")
        ]
        assert len(self.heads) == 3
        self.r = route(["explicit"] * 192)
        self.graph = Graph(
            lambda a, b, c, d, z, e, u, r: (decode(m, (a, b, c, d), z, e, u, r),)
        )
        self.which = opt

    def __call__(self, ids, pair, h, state, ctx, first):
        feat = code(torch.tensor(self.data["t"][ids], device=dev), state)
        raw = torch.stack([a(feat) for a in self.heads], 1)
        u = 2 * torch.tanh(raw * 0.5).reshape(2, 1, 3, 4, 8, 3)
        q = []
        cost = []
        with k.share(self.m):
            for rep in range(4):
                z, e = draws(pair, 51 + rep)
                for mode in range(3 if self.which != "cal" else 1):
                    if mode == 1:
                        zz = random(pair, 33100 + rep, (192, 8, 3), dev)
                        ee = random(pair, 33200 + rep, (192, 5, 8, 3), dev)
                    else:
                        zz = z.expand(-1, 192, -1, -1)
                        ee = e.expand(-1, 192, -1, -1, -1)
                    gains = (
                        torch.arange(1, 17, device=dev) - (0.5 if mode == 2 else 0.0)
                    ) / 16
                    a = (u * gains[None, :, None, None, None, None]).flatten(1, 3)
                    torch.cuda.synchronize()
                    t = time.perf_counter()
                    q.append(self.graph(*ctx, zz, ee, a, self.r)[0])
                    torch.cuda.synchronize()
                    cost.append(time.perf_counter() - t)
        return dict(
            p=torch.cat(q, 1).cpu().numpy(),
            feat=feat.cpu().numpy(),
            latency=np.tile(cost, (2, 1)),
        )


if __name__ == "__main__":
    tag = sys.argv[1]
    part = tag if tag not in ["tiny", "check"] else "test"
    ix = None if part == "extra" else split()[part][: dict(tiny=2, check=32).get(tag)]
    driver(Grid, X / "grid" / tag, part == "extra", selection=ix, options=part)
