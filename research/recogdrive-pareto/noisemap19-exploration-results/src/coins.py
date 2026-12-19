"""Optimizer diagnostic only, actor and AdamW moments from one matched rolling checkpoint."""
from engine19 import *
from protocol import read
from device import gen, replay
import lzma
from itertools import product

folder = W / "coins"
folder.mkdir(exist_ok=True)
m = create()
ckpt = Path(os.environ["BANK_ROOT"]) / "outputs/goal93/C2/resume.pt"
a = c.retry(lambda: torch.load(ckpt, map_location="cpu", weights_only=True))
assert a["step"] == 20982 and a["arm"] == "C2"
miss, extra = m.load_state_dict(a["actor"], strict=False)
assert not extra and all(k.startswith("old_policy.") for k in miss)
ps = parts(m)["out"]
base = [p.detach().clone() for p in ps]
op = a["optimizer"]
spec = op["param_groups"][0]
keys = [
    i
    for i, p in zip(spec["params"], [p for p in m.parameters() if p.requires_grad])
    if any(p is q for q in ps)
]
assert len(keys) == 2
trial = rank // 2
rr = read("train")[4 * trial : 4 * trial + 2]
b = data(m, rr)
grad = []
sign = []
for j in range(2):
    t = tape(rr, f"integrate-{j}")
    sign.append(np.sign(np.stack(t[:6])[..., 0].mean()))
    g = []
    for s in [1, -1]:
        z = episode(m, b, [s * v if i < 6 else v for i, v in enumerate(t)])
        g.append(flatten(torch.autograd.grad(z["loss"], ps), ps).clone())
        del z
    grad.append(g)
versions = [base]
deltas = []
for warm in [False, True]:
    for j, k0 in product(range(2), repeat=2):
        g = 0.5 * (grad[0][j] + grad[1][k0])
        opt = torch.optim.AdamW(
            ps,
            lr=spec["lr"],
            betas=spec["betas"],
            eps=spec["eps"],
            weight_decay=spec["weight_decay"],
            foreach=False,
        )
        if warm:
            st = dict(
                state={j: op["state"][i] for j, i in enumerate(keys)},
                param_groups=[dict(spec, params=[0, 1])],
            )
            import copy

            opt.load_state_dict(copy.deepcopy(st))
        for p, f, y in zip(ps, base, g.split([p.numel() for p in ps])):
            p.data.copy_(f)
            p.grad = y.reshape_as(p).clone()
        nn.utils.clip_grad_norm_(ps, 1.0, error_if_nonfinite=True, foreach=False)
        opt.step()
        versions.append([p.detach().clone() for p in ps])
        deltas.append(
            npy(torch.cat([(p - f).detach().flatten() for p, f in zip(ps, base)]))
        )
del a, op
replay.init()
m.eval()
scores = []
with torch.no_grad(), k.simple(m), k.share(m):
    for ix in range((rank % 2) * 2, 64, 4):
        rows = read("dev")[ix : ix + 2]
        b = data(m, rows)
        t = torch.tensor(
            np.stack(tape(rows, "integral-validation", False, 4), 1), device=dev
        ).reshape(2, 4, 6, 8, 3)
        ctx = k.context(m, b[0], b[1])
        plans = []
        for v in versions:
            for p, f in zip(ps, v):
                p.copy_(f)
            plans.append(npy(gen(m, ctx, t[:, :, 0], t[:, :, 1:])))
        for r, p in zip(rows, np.stack(plans, 1)):
            buf = lzma.decompress(c.retry(c.metric(r).read_bytes))
            scores.append(
                replay.sim(buf, p.reshape(-1, 8, 3), False)[0].reshape(9, 4, 7)
            )
save(folder / f"{rank:02}.npz", dict(scores=scores, steps=deltas, sign=sign))
