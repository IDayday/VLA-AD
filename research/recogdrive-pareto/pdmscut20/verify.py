"""Check anonymous release totals and demonstrate that lower scoring rare classes retain positive probability."""

from pathlib import Path
import json
import numpy as np
from weights import balanced, options, five


def synthetic():
    r = np.array([0, 0, 0, 1, 1, 2])
    y = np.array([2, 2, 0, 1, 2, 2])
    s = np.ones((6, 7))
    s[:, 0] = [1, 0.99, 0.84, 0.97, 0.94, 1]
    s[-1, 4] = 0
    motion = np.ones(6, bool)
    a, d, w = options(r, y, s, motion, 3)
    np.testing.assert_allclose(w, [0.45, 0.45, 0.1, 0.5, 0.5, 0])
    assert np.array_equal(w > 0, d > 0)
    assert np.allclose(np.bincount(r, weights=w), [1, 1, 0])
    assert a[2] == 0 and d[2] > 0
    assert np.array_equal(five(s), [True, True, True, True, True, False])


def check():
    root = Path(__file__).resolve().parent
    a = json.loads((root / "full.json").read_text())
    pilot = json.loads((root / "pilot.json").read_text())
    assert pilot["complete"] and pilot["all"]["frames"] == a["checks"]["first_frames"] == 4096
    assert a["truth"] == pilot["truth"]
    prof = a["profiles"]
    p = prof["mixture"]
    f = prof["gated_80"]
    assert p["plans"] == sum(a["classes"]) == sum(a["source"].values()) == sum(a["execution_classes"])
    assert p["frames"] == p["covered"] + a["no_candidate"] + a["below_floor_only"] == 103288
    assert p["covered"] == f["covered"] and p["multi"] == f["multi"] and p["map_multi"] == f["map_multi"]
    assert p["executed_coverage"] == f["executed_coverage"] and p["map_coverage"] == f["map_coverage"]
    assert prof["current"]["plans"] == a["checks"]["n_candidate"] == 6361295
    assert a["checks"]["test_overlap"] == 0 and a["checks"]["max_gt_diff"] < 1e-6
    assert max(a["checks"]["supplement_max_delta"]) < 1e-6
    for ref in [p, prof["primary"], prof["within"], prof["map_mixture"]]:
        assert ref["invalid_count"] == 0 and 80 - 1.0e-6 <= ref["balanced_mean"] <= 100.000001
        assert ref["multi"] <= ref["two_plans"] <= ref["covered"] <= ref["frames"]
    for field in ["plans", "frames", "multi", "covered", "two_plans", "map_multi"]:
        assert sum(a["splits"][split]["mixture"][field] for split in ["train", "val"]) == p[field]
    for name in ["train", "val", "navtrain_all"]:
        row = a["splits"][name]["mixture"]
        assert row["frames"] == a["truth"]["all" if name == "navtrain_all" else name]["count"]
    for k in ["mixture", "map_mixture"]:
        pred = (
            sum(
                a["splits"][part][k]["balanced_mean"] * a["splits"][part][k]["covered"]
                for part in ("train", "val")
            )
            / p["covered"]
        )
        assert abs(pred - prof[k]["balanced_mean"]) < 1.0e-6
    for key in ["covered", "plans", "map_multi", "multi"]:
        curve = [prof[k][key] for k in ["current", "80", "85", "90", "95"]]
        assert curve == sorted(curve, reverse=True)
    for x in a["truth"].values():
        assert 0 < x["f_count"] <= x["count"]
        assert x["quantile"] == sorted(x["quantile"])
    print("PASS totals, split, references, coverage, gates and weighted sampler")


if __name__ == "__main__":
    synthetic()
    check()
