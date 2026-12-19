"""Compare two sets of 17 gains with the same call budget, including zero."""

from analyze_grid import *


def run(tag):
    rr, a, b, feat, err = collect(tag)
    n = len(rr)
    data = load(X / "schedule" / tag, rr, ("score", "p", "lane"))
    x = np.load(X / f"field_{tag}.npz")
    mask = x["eligible"]
    aa = x["A"]
    ff = x["F"]
    j = aa & ff

    def gather(k):
        v = data[k]
        return np.concatenate(
            [b[k][0][:, :, :1], v.reshape(n, 4, 16, 3, 4, *v.shape[2:])], 2
        )

    diag = [0, 1, 6, 11, 16]
    ix = [0, 4, 8, 12, 16]
    p = gather("p")
    s = gather("score")
    delta = float(abs(p[:, :, diag] - b["p"][0][:, :, ix]).max())
    assert delta < 0.001
    assert np.array_equal(d.ok(s[:, :, diag]), d.ok(b["score"][0][:, :, ix]))
    layout = lambda v: v.transpose(0, 4, 3, 1, 2)
    target = fields(a["t"])
    A = layout(
        (abs(fields(p) - target[:, None, None, None]) <= [0.75, 1.5, 0.75]).all(-1)
    )
    F = layout(d.ok(s))
    J = A & F
    v = j.any(-1)
    u = J.any(-1)
    conflict = aa.any(-1) & ~v
    count = lambda y: int(y[mask].sum())
    phi = np.concatenate([feat, feat**2, np.ones((n, 4, 1))], -1).astype(float)
    if tag == "cal":
        obs = phi[mask]
        mean = J[mask].mean((1, 2))
        mat = np.linalg.solve(obs.T @ obs + 5 * np.eye(obs.shape[1]), obs.T @ mean)
        np.savez(X / "schedulesel.npz", w=mat, g=int(mean.mean(0).argmax()))

    def predict(q, params):
        coeff = np.load(params)
        pick = (phi @ coeff["w"]).argmax(-1)
        return np.take_along_axis(
            q,
            np.broadcast_to(pick[:, :, None, None, None], q.shape[:-1] + (1,)),
            axis=-1,
        )[..., 0]

    a0 = predict(j, X / "selector.npz")
    a1 = predict(J, X / "schedulesel.npz")
    ix = int(np.load(X / "schedulesel.npz")["g"])
    choice = J[..., ix]
    ci = d.bootstrap(rr)

    def pair(a, b):
        gain = a.astype(float) - b
        return dict(
            left=count(a),
            right=count(b),
            lift=ci(gain.mean((2, 3)), mask),
            lost=count(~a & b),
            won=count(a & ~b),
            seeds=gain[mask].mean((0, 2)),
        )

    out = dict(
        tag=tag,
        n=count(u | ~u),
        max_delta=delta,
        grid_index=ix,
        constant=pair(choice, j[..., 15]),
        visible=pair(a1, a0),
        hindsight=pair(u, v),
        raw_only=[count(conflict), count(u & conflict)],
        never=[count(~aa.any(-1)), count(u & ~aa.any(-1))],
        gains=[(0, 0)] + [(i / 4, k / 4) for i in range(1, 5) for k in range(1, 5)],
        counts=J[mask].sum((0, 1, 2)),
        F=F[mask].sum((0, 1, 2)),
        A=A[mask].sum((0, 1, 2)),
        ep=layout(s[..., 3])[mask].mean((0, 1, 2)),
    )
    dump(X / f"schedule_{tag}.json", out)
    print(tag, ix, out["visible"], out["hindsight"], out["raw_only"])


if __name__ == "__main__":
    for tag in sys.argv[1:]:
        run(tag)
