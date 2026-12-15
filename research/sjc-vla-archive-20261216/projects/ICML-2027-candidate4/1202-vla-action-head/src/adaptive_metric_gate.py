"""Synthetic feasibility controls and a greedy-vs-independent-weight-LP calibration."""
import argparse
import json
from pathlib import Path

import numpy as np

from adaptive_metric import linear, solve
from adaptive_metric_data import box, edges
from adaptive_metric_math import DIMS, RANGES, closed_lower, grouped_minimum, original_upper


def weighted_score(points, target, weight):
    value = -np.sum((points - target) ** 2 * weight, axis=1)
    return (value - value.min()) / np.ptp(value)


def check():
    rng = np.random.default_rng(270820)
    lo, hi = box()
    groups = DIMS["group3"]
    p = np.zeros((4, 32))
    p[0, 0], p[1, 0], p[2, 1], p[3, 1] = .2, -.2, .3, -.3
    w = np.array([1.5, .5, 1.])
    z = np.zeros(32)
    utility = weighted_score(p, z, w[groups])
    left, right, _ = edges(p, utility)
    assert len(left) == 4
    adaptive, _ = solve(p, left, right, "group3", "half_double")
    fixed, _ = solve(p, left, right, "fixed", "fixed")
    known = original_upper(p, left, right, w, z, groups, RANGES["half_double"], lo, hi)
    chosen = np.array([0, 3])
    assert np.allclose((p[left] - p[right])[chosen].sum(0), 0)
    independent, _, _ = closed_lower(p, left[chosen], right[chosen], [.5, .5], DIMS["fixed"], RANGES["fixed"], lo, hi)
    analytic = (.3**2 - .2**2) / (2 * np.sqrt(.3**2 + .2**2))
    if known >= 0 or not adaptive["strictly_feasible"] or not fixed["certified"] or abs(independent - analytic) > 1e-12:
        raise ValueError("Failed the constructive rescaling counterexample")
    simple = {"known_w": w.tolist(), "known_strict_slack": known, "analytic_fixed_gap": float(analytic),
              "replayed_fixed_gap": independent, "fixed": fixed, "adaptive": adaptive}

    points = lo + (hi - lo) * rng.uniform(.15, .85, size=(64, 32))
    target = (lo + hi) / 2
    varied = {}
    for name, values, point, g, which_w, group_weight, winner in (
        ("known_fixed", weighted_score(points, target, np.ones(32)), target, "fixed", "fixed", [1.], False),
        ("known_group3", weighted_score(points, target, w[groups]), target, "group3", "half_double", w, False),
        ("known_diag32", weighted_score(points, target, np.tile([1.25, .75], 16)), target,
         "diag32", "half_double", np.tile([1.25, .75], 16), False),
        ("single_winner", np.r_[1., np.zeros(63)], points[0], "fixed", "fixed", [1.], True),
    ):
        a, b, skip = edges(points, values, winner=winner)
        raw = original_upper(points, a, b, group_weight, point, DIMS[g], RANGES[which_w], lo, hi)
        result, _ = solve(points, a, b, g, which_w)
        if not result["strictly_feasible"] or raw >= 0 or skip:
            raise ValueError(f"Known constructive fixture failed: {name}")
        varied[name] = {"edges": len(a), "known_strict_upper": raw, **result}

    greedy_vs_lp = []
    for dimension in ("group3", "diag32"):
        counts = np.bincount(DIMS[dimension])
        for label in ("half_double", "quarter_quad", "sixteenth_sixteen"):
            bounds = RANGES[label]
            for cost in (np.zeros(len(counts)), rng.standard_normal(len(counts)), np.arange(len(counts)) % 3 - 1):
                exact, witness = grouped_minimum(cost, counts, *bounds)
                numeric = linear(cost, A_eq=counts[None], b_eq=[32.], bounds=[bounds] * len(cost)).fun
                error = abs(exact - numeric)
                assert error < 1e-10 and np.isclose(counts @ witness, 32)
                greedy_vs_lp.append(error)
    return {"status": "PASS_CONSTRUCTIVE_DIAGONAL_METRIC_FIXTURES",
            "strict_group3_feasible_but_fixed_impossible": simple, "constructive_controls": varied,
            "greedy_weight_lp_probes": len(greedy_vs_lp), "weight_lp_max_abs_error": max(greedy_vs_lp)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = check()
    with args.out.open("x") as output:
        output.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k not in ("strict_group3_feasible_but_fixed_impossible", "constructive_controls")}), flush=True)


if __name__ == "__main__":
    main()
