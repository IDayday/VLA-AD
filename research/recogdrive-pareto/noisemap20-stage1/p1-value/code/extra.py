"""Frozen observation-only readouts on the exact one.py deployment path and keys."""
import argparse, json, os
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import intent_model
import one
import solo
from swap_router import archive


def main(dest, epoch, name):
    tag = "high" if name.startswith("High") else "full"
    proof = json.loads(
        (
            Path(os.environ["QROOT"]) / "matched" / str(epoch) / "verified.json"
        ).read_text()
    )[tag]
    high = tag == "high"
    weight, sha = archive(
        Path(os.environ["QROOT" if high else "P1"]), "high" if high else "D0", 19, epoch
    )
    assert sha == proof["archive"]
    specs = [f"{name}:D0:{weight}"]
    dest.mkdir(exist_ok=True, parents=True)
    out = dest / "fresh.npz"
    if name == "High":
        one.generate(out, specs)
        return
    folder = Path(os.environ["P1"]) / "route-value" / str(epoch) / tag
    heads = solo.load_readouts(folder, proof["frozen"])
    calls = []

    def decision(model, x):
        # solo.decide keeps the original route function and reads only current observations.
        initial, choice, val = solo.decide(model, x, heads, name.endswith("FP"))
        calls.append((initial, choice))
        return torch.nn.functional.one_hot(
            torch.tensor([choice], device="cuda"), 8
        ).float()

    with patch.object(intent_model, "route", decision):
        one.generate(out, specs)
    assert len(calls) == 512
    with np.load(out, allow_pickle=False) as d:
        np.testing.assert_array_equal(np.asarray(calls)[:, 1], d["choices"][0])
        rows = d["parts"][:, 0]
    with np.load(folder / "predictions.npz", allow_pickle=False) as f:
        ix = np.argsort(f["row"])
        j = ix[np.searchsorted(f["row"][ix], rows)]
        np.testing.assert_array_equal(rows, f["row"][j])
        np.testing.assert_array_equal(np.asarray(calls)[:, 0], f["pi"][j].argmax(1))
        if name.endswith("FP"):
            from progress import choose

            expected = choose(f["pred"][:, j].mean(0), f["pi"][j])
        else:
            expected = f["choice"][j]
        np.testing.assert_array_equal(np.asarray(calls)[:, 1], expected)
    print(name, len(calls), "requests checked")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("dest", type=Path)
    a.add_argument("epoch", type=int)
    a.add_argument("name", choices=["High", "FullR", "FullFP", "HighR", "HighFP"])
    main(**vars(a.parse_args()))
