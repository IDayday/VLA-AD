from engine19 import *
from device import gen, replay
from probe import draw_tilt
import lzma

pick = get(W / "lock.json")["selected"]
assert pick == "all"
assert world == 16
dst = W / "updates"
dst.mkdir(exist_ok=True)
m = create()
head = parts(m)["out"]
frozen = [p.detach().clone() for p in head]
v = dict(np.load(W / "heads.npz"))
assert (
    len(
        set(group(x) for x in samples["cal"][:64])
        & set(group(r) for rr, dd in blocks() for r in rr + dd)
    )
    == 0
)
seed = rank // 2
i = seed + 16
j = 4 * i
rr = blocks()[i][0]
batch = data(m, rr)
u, w, ind, d = [v[n][j] for n in ["A", pick, "C", "D"]]
grads = dict(noop=None, A=u, B=w, iid=(u + ind) / 2, more=(u + d) / 2, pair=(u + w) / 2)
for axis, alpha in [
    ("positive", 0.25),
    ("negative", 0.25),
    ("random", 0.25),
    ("positive", 0.5),
    ("positive", 0.0),
]:
    vals = []
    for rep in [1, 2]:
        a = tape(rr, f"pair-{i}-{rep}A")
        x = np.stack(a[:6])
        h = np.sign(x[..., 0].mean())
        assert h == v["sign"][j + rep]
        if axis == "negative":
            h = -h
        if axis == "random":
            h *= np.random.default_rng(key(i, rep, "random")).choice([-1, 1])
        q = draw_tilt(
            x[None], -x[None], [h], alpha, np.random.default_rng(key(i, rep, "tilt"))
        )[0]
        z = episode(m, batch, list(q) + a[6:])
        g = npy(gradients(m, z)["total"]["out"])
        assert np.allclose(
            g, v["A" if np.array_equal(x, q) else pick][j + rep], atol=2e-6
        )
        vals.append(g)
        del z
    grads[axis + str(alpha)] = np.mean(vals, axis=0)
updates = []
sizes = []
for name, g in grads.items():
    for p, f in zip(head, frozen):
        p.data.copy_(f)
        p.grad = None
    if g is not None:
        opt = torch.optim.AdamW(
            head, lr=1e-4, weight_decay=1e-4, betas=(0.9, 0.95), foreach=False
        )
        for p, t in zip(
            head,
            torch.as_tensor(g, device=dev, dtype=torch.float32).split(
                [p.numel() for p in head]
            ),
        ):
            p.grad = t.view_as(p)
        nn.utils.clip_grad_norm_(head, 1.0, error_if_nonfinite=True, foreach=False)
        opt.step()
    updates.append([p.detach().clone() for p in head])
    sizes.append(
        float(sum(((p - f) ** 2).sum() for p, f in zip(updates[-1], frozen)).sqrt())
    )
replay.init()
m.eval()
scores = []
with torch.no_grad(), k.simple(m), k.share(m):
    for ix in range(2 * (rank % 2), 64, 4):
        rows = samples["cal"][ix : ix + 2]
        b = data(m, rows)
        ctx = k.context(m, b[0], b[1])
        t = torch.tensor(
            np.stack(tape(rows, "step-eval", False, 16), 1), device=dev
        ).reshape(2, 16, 6, 8, 3)
        plans = []
        for ps in updates:
            for p, f in zip(head, ps):
                p.copy_(f)
            plans.append(npy(gen(m, ctx, t[:, :, 0], t[:, :, 1:])))
        for r, p in zip(rows, np.stack(plans, 1)):
            buf = lzma.decompress(c.retry(c.metric(r).read_bytes))
            scores.append(
                replay.sim(buf, p.reshape(-1, 8, 3), False)[0].reshape(
                    len(grads), 16, 7
                )
            )
save(dst / f"{rank:02}.npz", dict(scores=scores, names=list(grads), sizes=sizes))
