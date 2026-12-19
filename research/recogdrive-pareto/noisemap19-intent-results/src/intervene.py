from antithetic import *
from common19 import W, X, put
import torch


def extra(op, pair, ctx, record, first):
    tag = op.tag
    if tag in spec:
        a = np.stack([draws(r["idx"], tag) for r in pair])
        p, lat = op.decode(
            ctx, torch.tensor(a.reshape(2, -1, 6, 8, 3), device=ctx[0].device)
        )
        return dict(p=p.cpu().numpy(), latency=lat, raw=a[:, :, :, :, 0])
    from heads19 import runheads

    return runheads(op, pair, ctx, record, first)
