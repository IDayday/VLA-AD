"""Identical raw tapes for sampler factorial. Native DDIM, with no planner edits."""
from engine19 import *
from protocol import read
from retime import retime, dist
from device import gen

m = create()


def draw(t, floor=0.04, clip=5.0):
    m.min_sampling_denoising_std = floor
    m.randn_clip_value = clip
    log = []
    with supply(t, log):
        _, x = m.sample_chain(*args, deterministic=False, allow_target_tokens=False)
    assert len(log) == 6
    return npy(x).reshape(2, -1, 8, 3)


def structured(p, v):
    target = np.maximum(0, 4 * v + np.linspace(-6, 6, len(p)))
    return np.stack(
        [retime(q, [d])[0] for q, d in zip(p, np.clip(target - dist(p), -5.0, 5.0))]
    )


def timing(f):
    torch.cuda.synchronize()
    st = time.perf_counter()
    p = f()
    torch.cuda.synchronize()
    return p, time.perf_counter() - st


with torch.no_grad():
    for n in sys.argv[1:]:
        split = n.removesuffix("_2")
        rep = 2 if split != n else 1
        folder = W / "generated" / n
        folder.mkdir(parents=True, exist_ok=True)
        rows = read(split)
        for i in range(rank, len(rows) // 2, world):
            path = folder / f"{i:04}.npz"
            if path.exists():
                continue
            rr = rows[2 * i : 2 * i + 2]
            h, a, _ = data(m, rr)
            args = [
                v.repeat_interleave(16, 0) for v in [h, a.his_traj, a.status_feature]
            ]
            inputs = npy(
                torch.cat(
                    [
                        a.status_feature.reshape(2, 8),
                        a.his_traj.reshape(2, 12),
                        h.mean(1).reshape(2, 24, 64).mean(-1),
                    ],
                    1,
                )
            )
            stamp = lambda x: tape(rr, "ex" + str(rep) + x, False)
            t = stamp("A")
            A, ta = timing(lambda: draw(t))
            B, tb = timing(lambda: draw(stamp("B")))
            raw, tc = timing(lambda: draw(stamp("C")))
            C, tr = timing(
                lambda: np.stack([structured(p, v) for p, v in zip(raw, inputs[:, 4])])
            )
            bank = [A, B, C, raw]
            extra = [ta, tb, tc, tr]
            if rep == 1:
                d = [v.copy() for v in t]
                d[5].reshape(2, 16, 8, 3)[:, 12:, :, 0] += (
                    np.array([-2, -1, 1, 2])[:, None] * (np.arange(1, 9) / 8) ** 2
                )
                proposal, td = timing(lambda: draw(d))
                assert np.max(abs(proposal[:, :12] - A[:, :12])) < 1e-5
                bank.append(proposal)
                extra.append(td)
                for f, l in [(0.04, 1.0), (0.0001, 5.0), (0.0001, 1.0)]:
                    p, seconds = timing(lambda: draw(t, f, l))
                    bank.append(p)
                    extra.append(seconds)
                m.randn_clip_value = 5.0
                m.min_sampling_denoising_std = 0.04
                with k.simple(m), k.share(m):
                    ctx = k.context(m, h, a)

                    def deploy(raw):
                        y = torch.tensor(np.stack(raw, 1), device=dev).view(
                            2, 16, 6, 8, 3
                        )
                        return npy(gen(m, ctx, y[:, :, 0], y[:, :, 1:]))

                    gap = abs(deploy(t) - bank[-1]).max()
                    assert gap < 0.001, gap
                    p, sec = timing(lambda: deploy(stamp("eval")))
                    bank.append(p)
                    extra.append(sec)
                if rank == 0 and i == 0:
                    print(n, "native deviation", gap, flush=True)
            else:
                gap = 0
            save(
                path,
                dict(
                    p=np.stack(bank, 1),
                    x=inputs,
                    cost=extra,
                    check=gap,
                    idx=[r["idx"] for r in rr],
                ),
            )
