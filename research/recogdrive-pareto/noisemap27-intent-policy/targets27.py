"""Build private matched target indices on Dense4096 training rows only.

For each arm gather tr.p[i, good, z] or tr.p[i, control, z]. Slot indices
address the archive only. Never feed them, the logged noise or scores to D0.
Use identical fresh training noise streams in both arms. Only targets.json
is suitable for publication.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

SEED = 2707


def pairs(y):
    if (y.ndim != 4 or y.shape[1:] != (3, 8, 9) or not len(y)
            or not np.isfinite(y).all() or not np.isin(y[..., 8], np.arange(8)).all()):
        raise ValueError("expected three draws x eight requests with executed class")
    s, nc, dac, ep, ttc, comfort, ddc, f, executed = np.moveaxis(y, -1, 0)
    passed = (y[..., [1, 2, 4, 5, 6]] >= .999999).all(-1)
    if not np.array_equal(f, passed):
        raise ValueError("inconsistent F")
    np.testing.assert_allclose(s, nc*dac*(5*ep + 5*ttc + 2*comfort)/12, atol=1e-6, rtol=0)
    w = passed & (executed == np.arange(8))
    best = np.where(w, s, -np.inf).max(1)
    worst = np.where(w, s, np.inf).min(1)
    two = w.sum(1) >= 2
    # Permit roundoff at a threshold, including float32(0.90) - float32(0.75).
    keep = two & (best >= .90) & (best - worst >= .15 - 1e-7)
    i, z = np.nonzero(keep)
    eligible = w[i, :, z]
    good = np.where(eligible, s[i, :, z], -np.inf).argmax(1)
    # Uniform among ALL W draws, including the good draw. Never force a loser.
    rank = np.random.default_rng(SEED).integers(eligible.sum(1))
    control = (eligible.cumsum(1) > rank[:, None]).argmax(1)
    idx = dict(i=i, z=z, good=good, control=control)
    a, b = s[i, good, z], s[i, control, z]
    report = dict(
        scope="Dense4096 training only. Unweighted archive support, not a policy comparison.",
        rule="W = F and simulated execution class equals request. Max W score >= .90 "
             "and max-min W score >= .15 (1e-7 tolerance). First max wins ties. "
             "Control uniform over all W draws including max.",
        seed=SEED, frames=len(y), cells=int(keep.size), cells_two_W=int(two.sum()),
        cells_two_W_with_W90=int((two & (best >= .90)).sum()),
        pairs=len(i), covered_frames=int(keep.any(1).sum()),
        frame_fraction=float(keep.any(1).mean()), cell_fraction=float(keep.mean()),
        by_request_0_to_7=keep.sum(0).tolist(),
        matched=None if not len(i) else dict(
            control_same_slot_fraction=float((good == control).mean()),
            control_equal_score_fraction=float((a == b).mean()),
            good_pdms=float(100*a.mean(dtype=float)), control_pdms=float(100*b.mean(dtype=float)),
            progress_gain=float((ep[i, good, z] - ep[i, control, z]).mean(dtype=float))))
    return idx, report


def export(out):
    if not out.is_absolute():
        raise ValueError("--out must be an absolute private directory")
    import fit26
    # data() verifies the training row digest, log split and extension receipts.
    tr, _, _, _, cfg = fit26.data("dense")
    if (tr.p.shape != (32768, 3, 8, 8, 3) or len(tr.y) != len(tr.p)
            or not np.isfinite(tr.p).all()):
        raise ValueError("wrong dense archive")
    idx, report = pairs(tr.y)
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (out/"targets.private.npz").open("xb") as f:
        os.fchmod(f.fileno(), 0o600)
        np.savez(f, **idx, rows_sha=cfg["rows"], generator_sha=cfg["sha"])
    with (out/"targets.json").open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    export(parser.parse_args().out)
