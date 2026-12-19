"""Actual C2 loss per permutation. Replay all original random inputs, re-score, never reuse advantages."""
from engine19 import *
from protocol import rich, old
from cache_audit import modes
from signals import coefficients

m = create()
ps = parts(m)["out"]
assert (
    not m.use_gspo_ratio
    and m.use_trajectory_level_objective
    and m.trajectory_logprob_reduce == "discounted_mean"
)
src = np.load(W / "perms.npz")
idx, lab, man = [src[k] for k in ["p", "lab", "manip"]]
folder = W / "credit"
folder.mkdir(exist_ok=True)


def local(sel, j):
    q = [
        np.stack([bank[c, order] for c, order in enumerate(sel)]).reshape(32, 8, 3)
        for bank in tapes
    ]
    z = episode(m, b, q + original[j][6:])

    def order(array):
        return np.stack([x[o] for x, o in zip(array, sel)])

    dx = float(abs(npy(z["plan"]).reshape(2, 16, 8, 3) - order(plans)).max())
    dy = float(abs(npy(z["scores"]).reshape(2, 16, 7) - order(scores)).max())
    assert dx < 2e-4 and dy < 1e-5, (dx, dy)
    a = z["adv"].view(2, 16)
    l = order(lab[2 * i : 2 * i + 2])
    coeff = coefficients(npy(a).astype(float), l)
    score = (
        (z["lp"].clamp(-5, 2).mean((2, 3)) * (z["discount"] / z["discount"].sum()))
        .sum(1)
        .view(2, 16)
    )
    losses = {k: -(a.new_tensor(v) * score).mean() for k, v in coeff.items()}
    torch.testing.assert_close(
        sum(losses.values()), z["policy_loss"], atol=2e-6, rtol=2e-5
    )
    losses.update(
        BC=0.05 * z["bc_loss"],
        KL=0.02 * z["reference_kl_loss"],
        policy=z["policy_loss"],
        total=z["loss"],
    )
    g = np.stack(
        [
            npy(flatten(torch.autograd.grad(v, ps, retain_graph=True), ps))
            for v in losses.values()
        ]
    )
    err = float(np.linalg.norm(g[:6].sum(0) - g[-2]))
    assert err < 2e-6 + 0.001 * np.linalg.norm(g[-2])
    assert np.linalg.norm(g[:8].sum(0) - g[-1]) < 2e-6 + 0.001 * np.linalg.norm(g[-1])
    r = npy(z["scores"])[:, 0].reshape(2, 16)
    h = (l == "S").any(1) & (l == "L").any(1)
    va = np.stack(
        [h, (l == "FAIL").mean(1), r.max(1) - r.min(1), r.mean(1), npy(a).std(1)], 1
    )
    return g, npy(a), va, [dx, dy, err]


for i in range(rank, 64, world):
    dest = folder / f"{i:02}.npz"
    if dest.exists():
        continue
    rr = rich[2 * i : 2 * i + 2]
    b = data(m, rr)
    original = [tape(rr, f"S1-training-{j}") for j in range(4, 8)]
    tapes = [
        np.concatenate([t[k].reshape(2, 16, 8, 3) for t in original], 1)
        for k in range(6)
    ]
    with np.load(old / "survey" / f"C2{i:02}.npz") as olddata:
        plans, scores = [
            olddata[k][4:]
            .reshape(4, 2, 16, -1)
            .transpose(1, 0, 2, 3)
            .reshape(2, 64, *shape)
            for k, shape in [("plan", (8, 3)), ("scores", (7,))]
        ]
    order = idx[2 * i : 2 * i + 2, 0]
    trials = []
    count = 0
    for focus in [0, 1]:
        methods = []
        for h in range(len(modes)):
            if h == 0 and focus == 1:
                methods.append(trials[0][0])
                continue
            if h > 0 and not man[2 * i + focus]:
                methods.append(methods[0])
                continue
            sel = order.copy()
            sel[focus] = idx[2 * i + focus, h]
            assert (np.sort(sel.reshape(2, 64), 1) == np.arange(64)).all()
            records = [local(sel[:, j], j) for j in range(4)]
            count += 4
            gs, a, r, e = [np.stack(q) for q in zip(*records)]
            methods.append((gs.mean(0), a, r, e))
        trials.append(methods)
    result = {
        k: np.stack([[v[h] for v in row] for row in trials])
        for h, k in enumerate(["g", "adv", "stats", "errors"])
    }
    save(dest, dict(**result, count=count))
    print(rank, i, count, flush=True)
