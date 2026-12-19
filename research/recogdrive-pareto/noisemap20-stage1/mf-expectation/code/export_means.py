"""Generate each independent request with a candidate dimension of one and score every outcome."""
import time
import argparse
from pathlib import Path
import numpy as np
import torch

from held_policy import BASE, BANK, SEEDS, ARMS, sha, write_json, load_json, split_check
from repeated import base, latents, get_h, KEYS
import frozen
import route
import noise_policy
import repeated
from service import Replay


@torch.inference_mode()
def export(model, folder, fold, seed, arm, workers):
    when = time.monotonic()
    name = f"{seed}-{arm}" if seed else "standard"
    dst = folder / name
    dst.mkdir(exist_ok=True, parents=True)
    file = dst / (fold + ".npz")
    note = file.with_suffix(".json")
    sources = {
        q.name: sha(q)
        for q in [
            Path(__file__),
            Path(noise_policy.__file__),
            Path(repeated.__file__),
            Path(frozen.__file__),
            BASE / (fold + ".npz"),
        ]
    }
    h = get_h(BASE / "joint", seed, arm)
    if note.exists():
        info = load_json(note)
        assert info["sources"] == sources and info["file"] == sha(file)
        with np.load(file, allow_pickle=False) as old:
            np.testing.assert_array_equal(old["h"], h)
        return
    assert not file.exists()
    ts = frozen.tokens(fold)
    ctx = frozen.load(fold)
    x, b = route.prepare(ctx)
    n = len(ts)
    eta = base(ts)
    eps = latents(x, eta, h)
    if not seed:
        assert (eps == eta[:, :, None]).all()
    z = np.tile(np.arange(8, dtype="i1"), len(KEYS))[:, None]
    k = len(z)
    assert n == len(x) and k == 256
    pi = np.empty((n, k, 8, 3), dtype="f")
    solo = []
    with Replay(fold, workers) as replay:
        for i in range(n):
            feats = {
                key: v[i : i + 1].expand(k, *v.shape[1:]).contiguous()
                for key, v in ctx.items()
            }
            e = eps[i].reshape(k, 1, 8, 3)
            pi[i] = frozen.generate(model, feats, z, e)[:, 0]
            if i % 32 == 0 or i == n - 1:
                j = (37 * i + 19) % k
                reference = frozen.generate(
                    model,
                    {key: v[i : i + 1] for key, v in ctx.items()},
                    z[j : j + 1],
                    e[j : j + 1],
                )
                err = float(abs(reference[0, 0] - pi[i, j]).max())
                assert err < 0.001
                solo.append(err)
        assert np.isfinite(pi).all()
        print(
            name,
            fold,
            "generated",
            n * k,
            round(time.monotonic() - when, 2),
            flush=True,
        )
        common = replay.ready()
        nums = []
        checks = []
        for start in range(0, n, workers * 3):
            ix = np.arange(start, min(start + workers * 3, n))
            m, c = replay(ix, pi[ix])
            nums.append(m)
            checks.append(c)
        m = np.concatenate(nums)
        c = np.concatenate(checks)
        assert np.isfinite(m).all()
        ix = np.arange(0, n, 19)
        j = (43 * ix + 11) % k
        s, d = replay(ix, pi[ix, j, None])
        scalar = float(np.abs(m[ix, j] - s[:, 0]).max())
        np.testing.assert_allclose(m[ix, j], s[:, 0], rtol=1e-6, atol=1e-6)
        np.testing.assert_array_equal(m[ix, j, 7:], s[:, 0, 7:])
    frozen.write(
        file,
        dict(
            x=x,
            b=b,
            h=h,
            eps=eps,
            eta=eta,
            z=z,
            check=c,
            scalar=d,
            plan=pi.reshape(n, len(KEYS), 8, 8, 3),
            score=m.reshape(n, len(KEYS), 8, 9),
        ),
    )
    info = dict(
        file=sha(file),
        sources=sources,
        variant=name,
        fold=fold,
        keys=KEYS,
        frames=n,
        calls=int(n * k),
        single_max=max(solo),
        single_qa=len(solo),
        score_single_max=scalar,
        score_qa=len(d),
        checks=c[:, :4].sum(0).astype(int).tolist(),
        extra_checks=d[:, :4].sum(0).astype(int).tolist(),
        replay=common,
        wall=time.monotonic() - when,
    )
    write_json(note, info)
    print(name, fold, "done", round(info["wall"], 2), info["checks"], flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("folder", type=Path)
    a.add_argument("--seed", type=int, choices=SEEDS)
    a.add_argument("--arm", choices=ARMS)
    a.add_argument("--workers", type=int, default=16)
    args = a.parse_args()
    assert not args.arm or args.seed
    torch.manual_seed(452813)
    split_check()
    model = frozen.load_model()
    for arm in ARMS if args.seed and not args.arm else [args.arm]:
        for f in ["cal", "eval"]:
            export(model, args.folder, f, args.seed, arm, args.workers)
