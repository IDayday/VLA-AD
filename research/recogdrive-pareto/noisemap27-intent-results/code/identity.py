"""Frozen and archived D0 weights, forced forwards, and zero-residual bypass."""

import json
import os
from pathlib import Path

import curve
import extract
import numpy as np
import solo
import table
import torch
from execution27 import Adapter, adapted
from export_bridge import cohort
from records import Frames


@torch.inference_mode()
def main():
    extract.device()
    a, h = extract.checkpoint("full", 200)
    b, g = table.load("D0")
    proof = json.loads(
        (Path(os.environ["QROOT"]) / "matched/200/verified.json").read_bytes()
    )["full"]
    assert (h, g) == (proof["frozen"], proof["archive"])
    w, v = a.state_dict(), b.state_dict()
    assert set(w) == set(v) and len(w) == 562
    assert all(w[k].dtype == v[k].dtype and torch.equal(w[k], v[k]) for k in w)
    rows = cohort()[128:]
    tokens = np.load(Path(os.environ["NAV8"]) / "tokens.npy")
    frames = Frames(os.environ["FEATURE_LOCAL"], os.environ["NAV8"])
    adapter = Adapter().cuda().eval()
    n = 0
    for i in rows[::64]:
        t = str(tokens[i])
        x = curve.read(i, t)
        ft, e = [u[None].cuda() for u in frames(i)]
        assert torch.equal(ft.float(), x["last_hidden_state"])
        assert torch.equal(
            e,
            torch.cat(
                [
                    x["history_trajectory"].flatten(1),
                    x["status_feature"],
                    x["high_command_one_hot"],
                ],
                1,
            ),
        )
        eps = torch.tensor(
            curve.rng(t, 91, "control").standard_normal((6, 1, 8, 3)),
            device="cuda",
            dtype=torch.float,
        )
        for z in range(8):
            ref = solo.solve(a, x, eps.clone(), z)
            np.testing.assert_array_equal(ref, solo.solve(b, x, eps.clone(), z))
            with adapted(a, adapter, ft, e, torch.tensor([z], device="cuda")):
                np.testing.assert_array_equal(ref, solo.solve(a, x, eps.clone(), z))
            n += 1
    d = dict(
        frozen=h,
        archive=g,
        tensors=len(w),
        equal=True,
        forced_checks=n,
        zero_adapter_max_error=0,
    )
    print(d, flush=True)
    with (Path(os.environ["OUT"]) / "identity.json").open("x") as f:
        json.dump(d, f, indent=2)


if __name__ == "__main__":
    main()
