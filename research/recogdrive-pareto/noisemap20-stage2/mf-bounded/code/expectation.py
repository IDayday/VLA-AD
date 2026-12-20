"""Score a new router on the exact 32-key test bank. No latent selection by outcomes."""

import argparse
from pathlib import Path
import numpy as np
from stats import checked, distributions, reduce, dump
from held_policy import BASE, write_json


def main(root, dest):
    dest.mkdir(exist_ok=True, parents=True)
    for fold in ("cal", "eval"):
        d = checked(root, fold)
        write_json(dest / (fold + "-source.json"), d["meta"])
        with np.load(root / "standard" / (fold + ".npz"), allow_pickle=False) as f:
            v = f["score"]
        r = d["values"]["R"]
        assert np.array_equal(v[..., 0] * v[..., 7], r)
        d["values"].update(
            match90=(r >= 0.90) & (v[..., 8] == np.arange(8)),
            R90=r >= 0.90,
            R80=r >= 0.80,
            DAC=v[..., 2],
            TTC=v[..., 4],
        )
        p = distributions(BASE / "minscale", fold, d)
        q = distributions(BASE / "relative", fold, d)
        np.testing.assert_array_equal(p[:, :, 0], q[:, :, 0])
        for which in ["top1", "soft"]:
            x, k = reduce(d, p, which == "top1")
            y, keys_relative = reduce(d, q, which == "top1")
            diff = {t: x[t].astype(float) - y[t].astype(float) for t in x}
            for t in x:
                np.testing.assert_allclose(diff[t][:, :, 0], 0, atol=1.0e-12)
            dump(dest, fold + "-bounded-" + which, d["logs"], x, k)
            dump(dest, fold + "-delta-" + which, d["logs"], diff, k - keys_relative)
            for arm in (0, 1, 2, 3):
                np.testing.assert_allclose(
                    (k - keys_relative)[:, :, arm].mean(-1),
                    diff["R"][:, :, -1, arm],
                    atol=1.0e-10,
                )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("dest", type=Path)
    opt = ap.parse_args()
    main(opt.root, opt.dest)
