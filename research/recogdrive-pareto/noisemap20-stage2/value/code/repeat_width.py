"""Pair a new genuine batch-one run and a new prior-width run against their own archives."""

from pathlib import Path
import os
import argparse
import numpy as np
import torch
from extract import checkpoint, sample, device, write
from curve import read, run, rng, route
from solo import solve


@torch.inference_mode()
def validate(dest, e, model, rank, world):
    device()
    torch.set_num_threads(1)
    d = dest / str(e) / model
    d.mkdir(exist_ok=True, parents=True)
    agent, h = checkpoint(model, e)
    tokens, _, held = sample()
    ids = held[np.load(Path(os.environ["NAV8"]) / "split.npy")[held] == 2]
    assert len(ids) == 320
    rows = ids[rank::world]
    out = d / f"solo-{rank}.npz"
    if out.exists():
        with np.load(out) as u:
            assert u["sha"] == h
            np.testing.assert_array_equal(rows, u["row"])
        return
    plans = []
    req = []
    for i in rows:
        key = str(tokens[i])
        x = read(i, key)
        top = int(route(agent, x).argmax(1).item())
        noise = torch.as_tensor(
            rng(key, 91, "solo").standard_normal((6, 1, 8, 3)),
            device="cuda",
            dtype=torch.float32,
        )
        single = solve(agent, x, noise, top)
        # The first 32 rows match the official control batch. Keep only the preselected solo.
        pooled, pi = run(agent, x, key, [91, 137], 15, not plans)
        assert pi.argmax() == top and pooled.shape == (47, 8, 3)
        plans.append(np.stack([single, pooled[16]]))
        req.append(top)
    write(out, sha=h, row=rows, plans=np.stack(plans), z=np.array(req))
    print(model, rank, len(rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dest", type=Path)
    p.add_argument("e", type=int)
    p.add_argument("model", choices=["full", "high"])
    p.add_argument("rank", type=int)
    p.add_argument("world", type=int)
    validate(**vars(p.parse_args()))
