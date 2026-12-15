"""Count opportunities on the 2,048 scenes held out from local head fitting."""

import argparse
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "code"))
from r2_policy import A
from collect import read, save


def analyze(y, threshold):
    score, nc, dac, ep, ttc, comfort, ddc = y.transpose(2, 0, 1)
    ok = (nc == 1) & (dac == 1) & (ttc == 1) & (comfort == 1) & (ddc >= 0.95)
    pos = A > 0
    improved = (
        ok[:, 0, None]
        & ok[:, pos]
        & (ep[:, pos] - ep[:, 0, None] >= threshold)
        & (score[:, pos] - score[:, 0, None] > 0.003)
    )
    # A larger displacement along the same predicted path can violate a constraint.
    later_bad = np.maximum.accumulate((~ok[:, pos])[:, ::-1], axis=1)[:, ::-1]
    both = (improved & later_bad).any(1)
    return dict(
        EP_threshold=threshold,
        scenes=len(y),
        admissible=int(ok[:, 0].sum()),
        progress_opportunity=int(improved.any(1).sum()),
        opportunity_then_violation=int(both.sum()),
        any_larger_violation=int((ok[:, 0] & (~ok[:, pos]).any(1)).sum()),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    root = ap.parse_args().root
    rows = []
    names = {
        "C2_15000": "mix14/residual/C2_15000",
        "C2_19200": "mix14/residual/C2_19200",
        "N16": "unity14/runs/N16/paired",
        "Adaptive": "seek93/runs/Adaptive/paired",
        "A1B1": "factor15/runs/A1B1/paired",
    }
    train = read(root / "outputs/r2/train.json")
    assert len(train) == len(set(z["token"] for z in train)) == 10240
    assert not set(r["token"] for r in train) & set(
        r["token"] for r in read(root / "meta/test_s0.json")
    )
    assert (np.diff(A[A > 0]) > 0).all()
    for k, d in names.items():
        assert read(root / d / "train.json") == train
        with np.load(root / d / "training_data.npz") as data:
            y = data["score"][8192:]
            assert y.shape == (2048, 16, 7)
            for level in (0.01, 0.02, 0.05):
                rows.append(dict(model=k, **analyze(y, level)))
    save("motivation.csv", rows)
