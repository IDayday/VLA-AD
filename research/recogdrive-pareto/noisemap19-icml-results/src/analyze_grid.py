from checkgrid import *
from mechanisms import grid_types, certified_upper
from private_pairs import joint_report
from itertools import permutations
import sys, time


def fields(t):
    p = d.dist(t)
    return np.stack([p[..., 3], p[..., 7], t[..., -1, 1]], -1)


def tally(v):
    names, n = np.unique(v, return_counts=True)
    return {k: int(c) for k, c in zip(names, n)}


def table(tag):
    rr, a, z, feat, e = collect(tag)
    req = fields(a["t"])
    tol = np.array([0.75, 1.5, 0.75])
    n = len(rr)
    code = feat[..., 20:]
    unequal = np.linalg.norm(code[:, ::2] - code[:, 1::2], axis=-1) > 0
    eligible = a["valid"].reshape(n, 2, 2).all(-1) & unequal
    clip = (abs(code) >= 6).any(-1)
    main = (eligible & ~clip.reshape(n, 2, 2).any(-1)).repeat(2, 1)
    oldsem = (
        eligible
        & a["known"].reshape(n, 2, 2).all(-1)
        & (a["m"][:, ::2] != a["m"][:, 1::2])
    ).repeat(2, 1)
    logs = d.logs(rr)[1]
    ci = d.bootstrap(rr)
    out = dict(
        data=tag,
        frames=n,
        groups=len(set(logs)),
        aligned=e,
        pairs=int(main.sum() // 2),
        preclip=int(eligible.sum()),
        clipped=int(clip.sum()),
        legacy_pairs=int(oldsem.sum() // 2),
        streams={},
    )
    dist = abs(req[:, :, None] - req[:, None, :])
    diff = (
        (a["m"][:, :, None] != a["m"][:, None, :])
        & a["known"][:, :, None]
        & a["known"][:, None, :]
    )
    pair = (
        a["valid"][:, :, None]
        & a["valid"][:, None, :]
        & np.triu(np.ones((4, 4), bool), 1)
    )
    for k, m in [
        ("exact", (code[:, :, None] == code[:, None, :]).all(-1)),
        ("within", (dist <= tol).all(-1)),
        ("overlap", (dist <= 2 * tol).all(-1)),
    ]:
        out[k] = [
            int((m & pair).sum()),
            int((m & pair & diff).sum()),
            int((m & pair & (~a["known"][:, :, None] | ~a["known"][:, None, :])).sum()),
        ]
    out["multi"] = int(
        (
            main & ((dist <= tol).all(-1) & a["valid"][:, None, :]).sum(-1).__ge__(2)
        ).sum()
    )

    # axes N, repeat, gain, seed, request -> N, request, seed, repeat, gain
    def layout(a):
        return a.transpose(0, 4, 3, 1, 2)

    label = d.mode(z["xy"][0], a["v"][:, None, None, None, None], z["lane"][0])
    raw = layout((label >= 0) & (label == a["m"][:, None, None, None, :]))
    known = layout(label >= 0)
    p = z["p"][0]
    score = z["score"][0]
    err = abs(fields(p) - req[:, None, None, None]) / tol
    marg = layout(1 - err.max(-1))
    f = layout(d.ok(score))
    actual = marg >= 0
    joint = f & actual
    legacy = joint_report(
        raw[oldsem].reshape(-1, 17),
        f[oldsem].reshape(-1, 17),
        known[oldsem].reshape(-1, 17),
        list(np.arange(17) / 16),
        np.repeat(logs[:, None].repeat(4, 1)[oldsem], 12),
    )
    kk = known[oldsem].reshape(-1, 17)
    ff = f[oldsem].reshape(-1, 17)
    aa = raw[oldsem].reshape(-1, 17)
    legacy["upper_unknown_success"] = int((((aa | ~kk) & ff).any(-1)).sum())
    legacy["upper_all_unknown"] = int(((aa & ff) | ~kk).any(-1).sum())
    out["legacy"] = legacy
    out["five_fail"] = np.stack(
        [layout(score[..., j] < 0.999999)[main].sum((0, 1, 2)) for j in (1, 2, 4, 5, 6)]
    )
    out["ep"] = layout(score[..., 3])[main].mean((0, 1, 2))
    out["sens"] = {
        str(q): ((marg[main] >= 1 - q) & f[main]).sum((0, 1, 2))
        for q in (0.5, 1.0, 2.0)
    }
    out["field_vs_old_075"] = np.bincount(
        (2 * actual[oldsem, ..., 12] + raw[oldsem, ..., 12])[
            known[oldsem, ..., 12]
        ].ravel(),
        minlength=4,
    )
    out["margin_quantiles"] = np.quantile(marg[main], [0.05, 0.5, 0.95], axis=(0, 1, 2))
    # One-step legal selector uses only request plus current observation summary.
    phi = np.concatenate([feat, feat**2, np.ones((n, 4, 1))], -1).astype(float)
    if tag == "cal":
        x = phi[main]
        y = joint[main].mean((1, 2))
        mat = np.linalg.solve(x.T @ x + 5 * np.eye(x.shape[1]), x.T @ y)
        np.savez(X / "selector.npz", w=mat, g=int(y.mean(0).argmax()))
    par = np.load(X / "selector.npz")
    g = int(par["g"])
    pick = (phi @ par["w"]).argmax(-1)
    J = joint.mean((2, 3))
    chosen = np.take_along_axis(J, pick[..., None], -1)[..., 0]
    contrast = chosen - J[..., g]
    switched = np.take_along_axis(
        joint,
        np.broadcast_to(pick[:, :, None, None, None], joint.shape[:-1] + (1,)),
        axis=-1,
    )[..., 0]
    const = joint[..., g]
    out["selector"] = dict(
        constant=g / 16,
        constant_J=J[..., g][main].mean(),
        pred_J=chosen[main].mean(),
        by_seed=(switched[main].astype(float) - const[main]).mean((0, 2)),
        delta=ci(contrast, main),
        damage=[int((const & ~switched)[main].sum()), int(const[main].sum())],
        rescued=int((~const & switched)[main].sum()),
        rejection=0,
    )
    out["log_sums"] = [
        [int(main[logs == j].sum()), float(contrast[logs == j][main[logs == j]].sum())]
        for j in np.unique(logs)
    ]
    for mode in range(len(z["p"])):
        if mode == 2:
            break
        name = ["common", "independent"][mode]
        if mode == 0:
            A, F = actual, f
        else:
            A = layout(
                (abs(fields(z["p"][1]) - req[:, None, None, None]) <= tol).all(-1)
            )
            F = layout(d.ok(z["score"][1]))
        j = A & F
        table0 = joint_report(
            A[main].reshape(-1, 17),
            F[main].reshape(-1, 17),
            np.ones_like(A[main].reshape(-1, 17)),
            list(np.arange(17) / 16),
            np.repeat(logs[:, None].repeat(4, 1)[main], 12),
        )
        both = j.reshape(n, 2, 2, 3, 4, 17)[main[:, ::2]]
        perm = np.stack(
            [
                (both[:, 0] & both[:, 1][:, :, order]).sum((0, 1, 2))
                for order in permutations(range(4))
            ]
        )
        table0.update(
            F=F[main].sum((0, 1, 2)),
            dual_common=perm[0],
            dual_mean=perm.mean(0),
            dual_min=perm.min(0),
            dual_max=perm.max(0),
            nonmonotonic=int((np.diff(j[main].astype(int), axis=-1) < 0).any(-1).sum()),
        )
        out["streams"][name] = table0
        if mode == 0 and tag != "cal":
            am = layout(
                (abs(fields(z["p"][2]) - req[:, None, None, None]) <= tol).all(-1)
            )
            fm = layout(d.ok(z["score"][2]))
            details = dict(
                base=int(j[main].any(-1).sum()),
                extra=int(((am & fm)[main].any(-1) & ~j[main].any(-1)).sum()),
            )
            heuristic = (marg[main, ..., :-1] + marg[main, ..., 1:]) * 0.5
            rank = heuristic.argsort(-1)[..., -4:]
            details["targeted_four"] = int(
                (
                    np.take_along_axis((am & fm)[main], rank, -1).any(-1)
                    & ~j[main].any(-1)
                ).sum()
            )
            rng = np.random.default_rng(3988)
            rand = rng.random(heuristic.shape).argsort(-1)[..., :4]
            details["random_four"] = int(
                (
                    np.take_along_axis((am & fm)[main], rand, -1).any(-1)
                    & ~j[main].any(-1)
                ).sum()
            )
            out["midpoints"] = details
    np.savez(X / f"field_{tag}.npz", A=actual, F=f, margin=marg, eligible=main)
    dump(X / f"grid_{tag}.json", out)
    print(tag, n, out["pairs"], out["selector"], out.get("midpoints"))


if __name__ == "__main__":
    for part in sys.argv[1:]:
        table(part)
