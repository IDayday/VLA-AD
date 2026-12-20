"""Compute only pre-action features of the 620-frame supplementary panel."""

import time
from pathlib import Path
import argparse
import hashlib
import json
import os
import numpy as np
import torch
from extract import checkpoint, device, write, read, route, P1


@torch.inference_mode()
def run(out):
    device()
    start = time.monotonic()
    with np.load(P1 / "route-repeat/extra100/extra/D0/scored.npz") as f:
        ids = f["idx"]
        prior = f["pi"]
    assert len(ids) == len(set(ids)) == 620
    g = np.load(P1 / "design/group.npy")
    split = np.load(P1 / "design/split.npy")
    assert (
        np.all(split[ids] == 1)
        and len(set(g[ids])) == 31
        and not set(g[ids]) & set(g[split == 0])
    )
    tokens = np.load(Path(os.environ["NAV8"]) / "tokens.npy")
    a, sha = checkpoint("full", 100)
    layer = a.action_head.route
    cache = []

    def hook(_, args):
        cache.append(args[0].detach())

    handles = [x.register_forward_pre_hook(hook) for x in [layer, layer[-1]]]
    observations = []
    for j, i in enumerate(ids):
        cache.clear()
        pi = route(a, read(i, str(tokens[i]))).softmax(1)[0].cpu().numpy()
        assert [tuple(x.shape) for x in cache] == [(1, 1560), (1, 192)]
        observations.append(
            np.concatenate([torch.cat(cache, 1).cpu().float().numpy()[0], pi])
        )
        if (j + 1) % 100 == 0:
            print(j + 1, round(time.monotonic() - start, 2), flush=True)
    for h in handles:
        h.remove()
    mat = np.stack(observations)
    assert mat.shape == (620, 1760) and np.isfinite(mat).all()
    np.testing.assert_allclose(mat[:, -8:], prior, atol=2e-6, rtol=0)
    dst = out / "observations.npz"
    assert not dst.exists()
    write(dst, row=ids, x=mat, sha=sha)
    report = dict(
        n=len(ids),
        checkpoint=sha,
        max_delta=float(abs(mat[:, -8:] - prior).max()),
        wall=time.monotonic() - start,
        sha=hashlib.sha256(dst.read_bytes()).hexdigest(),
    )
    (out / "observations.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print("complete", report["max_delta"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    run(**vars(parser.parse_args()))
