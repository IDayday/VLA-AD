"""All routes zero-control, capture, removal and identical simulator checks."""

from adapt import *


def main():
    path = out3 / "g0"
    path.mkdir(exist_ok=True, parents=True)
    dest = path / f"{rank:02d}.json"
    if dest.exists():
        return
    m = load()
    rr = rows()[rank:32:16]
    replay.init()
    with torch.no_grad(), k.simple(m), cf.ThreadPoolExecutor(2) as io:
        ids, pair, h, state, ctx = next(batches(m, rr, [[0, 1]], io))
        z, e = draws(rr, 51)
        rule = route(["init", "step4", "shared", "explicit"] * 4)
        zero = z.new_zeros(2, 16, 8, 3)
        n = len(m.action_encoder._forward_pre_hooks)
        with k.share(m):
            p = decode(m, ctx, z, e, zero, rule)
            ref = gen(m, ctx, z.expand_as(zero), e.expand(-1, 16, -1, -1, -1))
            delta = (p - ref).abs().max().item()
            assert delta < 0.001 and len(m.action_encoder._forward_pre_hooks) == n
            assert torch.equal(p, decode(m, ctx, z, e, zero, rule))
        err = []
        for b, r in enumerate(rr):
            s = score(r, torch.cat([p[b], ref[b]]).cpu().numpy())["score"]
            assert np.array_equal(ok(s[:16]), ok(s[16:]))
            err.append(float(np.max(np.abs(s[:16] - s[16:]))))
        assert max(err) < 1e-6
        put(dest, dict(n=len(rr), plans=32, point=delta, score=max(err), flips=0))


if __name__ == "__main__":
    main()
