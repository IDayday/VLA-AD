"""Only frozen observation policies are loaded here. Scores are never consulted."""

import argparse
import os
import time
import json
import hashlib
from pathlib import Path
import numpy as np
import torch
import curve
from subset import subset, ROOT, stamp, NAV
from extract import checkpoint, device, write
from solo import load_readouts
from deploy_h import observed


@torch.inference_mode()
def prepare(out, epoch):
    torch.set_num_threads(1)
    device()
    t0 = time.monotonic()
    ids = subset()
    row = np.load(NAV / "tokens.npy")
    a, sha = checkpoint("full", epoch)
    if epoch == 50:
        heads = Path(os.environ["OUT_NEW"]) / "heads"
        members = [
            load_readouts(path, sha) for path in [ROOT / "route-value/50/full", heads]
        ]
        cut = json.loads((heads / "fit.json").read_bytes())["threshold"]["cutoff"]
    cache = []

    def capture(_, args):
        cache.append(args[0].detach())

    layer = a.action_head.route
    with (
        layer.register_forward_pre_hook(capture),
        layer[-1].register_forward_pre_hook(capture),
    ):
        features = []
        actions = []
        for i in ids:
            cache.clear()
            x = curve.read(i, str(row[i]))
            if epoch == 50:
                q, *_ = observed(a, x, members, cut)
                actions.append([q[0], q[1], q[4]])
                cache.clear()
            pi = curve.route(a, x).softmax(1)
            assert [tuple(z.shape) for z in cache] == [(1, 1560), (1, 192)]
            features.append(torch.cat([*cache, pi], 1).cpu().float().numpy()[0])
    values = np.stack(features)
    assert np.isfinite(values).all() and values.shape == (304, 1760)
    data = dict(ids=ids, x=values, sha=sha)
    if epoch == 50:
        z = np.array(actions)
        np.testing.assert_array_equal(z[:, 0], values[:, -8:].argmax(-1))
        data.update(z=z, names=["D0", "FullFP", "H3"])
    f = out / f"pre-{epoch}.npz"
    assert not f.exists()
    write(f, **data)
    report = dict(
        checkpoint=sha,
        frames=len(ids),
        inputs=stamp(ids),
        observation=stamp(values),
        file=hashlib.sha256(f.read_bytes()).hexdigest(),
        seconds=time.monotonic() - t0,
    )
    f.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print("locked", epoch, len(ids), round(report["seconds"], 2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("epoch", type=int, choices=(50, 100))
    prepare(**vars(p.parse_args()))
