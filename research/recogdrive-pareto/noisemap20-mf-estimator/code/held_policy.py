"""Fixed held-out latent actions. Keeps observations, sampled latents and scores separate."""
import json, hashlib, os
from pathlib import Path
import numpy as np
from route import SEEDS, ARMS, CHECKS, distribution

BASE = Path(os.environ["O"])
BANK = Path(os.environ["BANK"])
KEYS = (802041, 802042, 802043)
ROUTES = ("top1", "soft")


def sha(f):
    h = hashlib.sha256()
    with f.open("rb") as src:
        for s in iter(lambda: src.read(1024 * 1024), b""):
            h.update(s)
    return h.hexdigest()


def write_json(f, v):
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(v, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    tmp.replace(f)


def load_json(f):
    return json.loads(f.read_text())


def rng(token, key):
    h = hashlib.sha256(f"mf-route-online-v1/{token}/{key}".encode()).digest()
    return np.random.default_rng(int.from_bytes(h[:16], "little"))


def actions(tokens, prob):
    # Input [scenes,seeds,steps,arms,class]. No query outcomes available.
    assert prob.shape == (len(tokens), len(SEEDS), len(CHECKS), len(ARMS), 8)
    assert np.all(np.isfinite(prob)) and prob.min() > 0
    np.testing.assert_allclose(prob.sum(-1), 1.0, rtol=1e-12)
    eps = np.asarray(
        [
            [rng(t, key).standard_normal((8, 3), dtype=np.float32) for key in KEYS[:2]]
            for t in tokens
        ]
    )
    u = np.array([rng(t, KEYS[2]).random() for t in tokens])
    cdf = prob.cumsum(-1)
    cdf[..., -1] = 1.0
    sample = (u[:, None, None, None, None] >= cdf).sum(-1)
    z = np.stack([prob.argmax(-1), sample], axis=-1).astype(np.int8)
    assert z.min() >= 0 and z.max() < 8 and np.all(z[:, :, 0] == z[:, 0:1, 0, 0:1])
    return z, u, eps


def weights(run, seeds=SEEDS, checks=CHECKS):
    spec = load_json(run / "config.json")
    assert tuple(spec["seeds"]) == SEEDS and tuple(spec["arms"]) == ARMS
    assert tuple(spec["checkpoints"]) == CHECKS and spec["steps"] == 1600
    stacks = []
    for seed in seeds:
        w = []
        for step in checks:
            if step == 0:
                w.append(np.zeros((len(ARMS), 17, 8)))
                continue
            f = run / str(seed) / f"b{step-24:04d}-{step:04d}.npz"
            m = load_json(f.with_suffix(".json"))
            assert m["file"] == sha(f) and m["last"] == step and m["seed"] == seed
            with np.load(f, allow_pickle=False) as inp:
                assert inp["step"][-1] == step
                w.append(inp["after"][-1])
        stacks.append(np.stack(w))
    return np.stack(stacks)


def get_prob(w, x, b):
    p = distribution(w.reshape(-1, 17, 8), x, b)
    return p.swapaxes(0, 1).reshape(len(x), *w.shape[:-2], 8)


def split_check():
    covered = set()
    groups = set()
    out = {}
    for name, m, n in [("train", 81, 570), ("cal", 23, 167), ("eval", 41, 263)]:
        ids = (BANK / (name + ".txt")).read_text().splitlines()
        with np.load(
            BANK / (name + ("-91" if name == "train" else "-137") + ".npz")
        ) as r:
            assert r["token"].tolist() == ids and r["source"].item() == "ManeuverFlow"
            labs = set(r["log"])
        assert not covered.intersection(ids) and not groups.intersection(labs)
        assert len(ids) == len(set(ids)) == n and len(labs) == m
        covered.update(ids)
        groups.update(labs)
        out[name] = dict(frames=n, logs=m)
    return out


def test():
    print(split_check())
    sim = np.random.default_rng(663)
    p = sim.dirichlet(np.ones(8), size=(200, 3, 6, 4))
    p[:, :, 0] = p[:, 0:1, 0, 0:1]
    ts = list(map(str, range(len(p))))
    z, u, e = actions(ts, p)
    for i, j, t, m in np.ndindex(p.shape[:-1]):
        assert z[i, j, t, m, 1] == np.searchsorted(
            np.cumsum(p[i, j, t, m]), u[i], side="right"
        )
    assert not np.array_equal(e[:, 0], e[:, 1])
    for a, b in zip((z, u, e), actions(ts[::-1], p[::-1])):
        assert np.array_equal(a, b[::-1])
    print("actions ok", z.shape, e.shape)


if __name__ == "__main__":
    test()
