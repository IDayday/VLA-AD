"""Estimate single-draw conditional means, independent keys, no candidate choice from real outcomes."""
import numpy as np
from pathlib import Path
from held_policy import rng, sha, load_json, SEEDS, ARMS

KEYS = tuple(range(805001, 805033))


def base(tokens):
    # Within a frame and repeat, share the standard variates over the interventions.
    return np.asarray(
        [
            [rng(t, k).standard_normal((8, 3), dtype=np.float32) for k in KEYS]
            for t in tokens
        ]
    )


def get_h(root, seed, arm, step=1600):
    import noise_policy as g

    if not seed:
        assert not arm
        return g.init()[1][0]
    assert seed in SEEDS and arm in ARMS
    file = Path(root) / str(seed) / f"b{step-24:04d}-{step:04d}.npz"
    doc = load_json(file.with_suffix(".json"))
    assert doc["seed"] == seed and doc["last"] == step and doc["file"] == sha(file)
    with np.load(file, allow_pickle=False) as data:
        assert data["step"][-1] == step
        return data["after_h"][-1, ARMS.index(arm)]


def latents(x, eta, h):
    import noise_policy as g

    assert h.shape == (8, 17, 48)
    assert eta.shape == (len(x), len(KEYS), 8, 3)
    mu, log_s = g.natural(h[None], x)
    assert g.conditional_kl(mu, log_s).max() <= g.MAX_KL + 1.0e-10
    eps = mu[0, :, None] + eta.reshape(len(x), len(KEYS), 1, 24) * np.exp(
        log_s[0, :, None]
    )
    return eps.reshape(len(x), len(KEYS), 8, 8, 3).astype("f")
