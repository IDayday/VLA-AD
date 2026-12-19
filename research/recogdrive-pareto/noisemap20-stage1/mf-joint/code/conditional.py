"""Load the scheduled joint checkpoints and generate paired, pre-transform latents."""
import numpy as np
from held_policy import SEEDS, ARMS, CHECKS, sha, load_json
import noise_policy


def tensors(run):
    h = np.zeros((len(SEEDS), len(CHECKS), len(ARMS), 8, 17, 48))
    for i, seed in enumerate(SEEDS):
        for j, step in enumerate(CHECKS[1:], 1):
            file = run / str(seed) / f"b{step-24:04d}-{step:04d}.npz"
            info = load_json(file.with_suffix(".json"))
            assert (
                info["seed"] == seed
                and info["last"] == step
                and info["file"] == sha(file)
            )
            with np.load(file, allow_pickle=False) as d:
                assert d["step"][-1] == step
                h[i, j] = d["after_h"][-1]
    assert np.isfinite(h).all()
    return h


def noise(x, h, z, eta):
    n = len(x)
    assert z.shape == (n, 3, 6, 4, 2) and eta.shape == (n, 2, 8, 3)
    m, l = noise_policy.natural(h.reshape(-1, 8, 17, 48), x)

    def requested(v):
        data = v.swapaxes(0, 1).reshape(n, 3, 6, 4, 8, 24)
        return np.take_along_axis(data, z[..., None], axis=4)

    new = requested(m) + np.exp(requested(l)) * eta.reshape(n, 1, 1, 1, 2, 24)
    out = new.reshape(*z.shape, 8, 3).astype("f")
    assert np.isfinite(out).all()
    assert (out[:, :, 0] == eta[:, None, None]).all()
    return out
