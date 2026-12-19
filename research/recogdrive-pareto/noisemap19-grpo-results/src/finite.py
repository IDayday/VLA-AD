from engine19 import *

m = create()
dst = W / "finite"
dst.mkdir(exist_ok=True)
for i in range(rank, 32, world):
    path = dst / f"{i}.npz"
    if path.exists():
        continue
    rr = blocks()[i][0]
    b = data(m, rr)
    t = tape(rr, "finite")
    u = t[0][:, :, 0].sum(1) / np.sqrt(8)
    records = []
    with torch.no_grad():
        for d in [0, None, 0.025, -0.025, 0.05, -0.05, 0.1, -0.1]:
            a = t[0].copy()
            a[:, :, 0] += ((-2 * u if d is None else np.full(len(u), d)) / np.sqrt(8))[
                :, None
            ]
            z = episode(m, b, [a, *t[1:]])
            y = npy(z["scores"])[:, 0].reshape(2, 16)
            v = y - y.mean(1, keepdims=True)
            r = npy(z["adv_before"])
            q = (r - r.mean()) / max(r.std(), 1e-6)
            assert np.allclose(np.clip(q, -5, 5), npy(z["adv"]), atol=2e-5)
            records.append(
                np.stack(
                    [
                        y.ravel(),
                        v.ravel(),
                        (v / v.std(1, keepdims=True).clip(1e-6)).ravel(),
                        q,
                        npy(z["adv"]),
                        npy(z["before"][:, -1].abs().gt(1).flatten(1).any(1)),
                        npy(z["scores"])[:, 1],
                    ],
                    1,
                )
            )
    save(path, dict(u=u, r=np.stack(records)))
