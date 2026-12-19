"""Preserve D0 anchor batch width from inv2. No graph, no tolerance changes."""

import os, sys, runpy
from pathlib import Path

kit = Path(os.environ["K"])
sys.path.insert(0, str(kit))
import sampler_factorial as sf

generate = sf.generate


def padded(m, ctx, z, e, arm, call):
    if arm == "D0" and z.shape[1] == 4:
        import torch

        pred = generate(
            m,
            ctx,
            torch.cat((z, z[:, :1].expand(-1, 161, -1, -1)), dim=1),
            e,
            arm,
            call,
        )[:, :4]
        print(
            "D0 max |Q4-Q165|",
            float((pred - generate(m, ctx, z, e, arm, call)).abs().max()),
        )
        return pred
    return generate(m, ctx, z, e, arm, call)


sf.generate = padded
sys.path.insert(0, str(kit.parent / "code" / "noisemap19"))
import run, torch

original = run.gen


def ref(m, ctx, z, e=None):
    if e is None and z.shape[1] == 4:
        return original(
            m, ctx, torch.cat((z, z[:, :1].expand(-1, 161, -1, -1)), dim=1)
        )[:, :4]
    return original(m, ctx, z, e)


run.gen = ref
runpy.run_path(str(kit / "pilot.py"), run_name="__main__")
