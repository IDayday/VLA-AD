"""Collect the frozen bounded-B native results and its matched reference-selection control."""

from anchor_explore import TASK, read, unchanged
from bc_expand import bind
import human_anchor_alpha as grouping
import human_bounded_interpolation as study


def main():
    # Keep the actual evaluated forecasts and frozen experimental program byte-for-byte.
    study.grouping = grouping
    study.report()
    base = study.HOME / "accepted.json"
    evaluated = read(base)
    raw = evaluated["all_signed_native"]
    paths = {n: TASK / result["navhard"]["native"]["path"] for n, result in raw.items()}
    grouping.ENDPOINTS = (study.V2WIN,)
    grouping.MIDDLE = (*study.ARMS, study.FIXED)
    hard = grouping.paired_navhard(paths)
    comparison = {
        "v1": {a: evaluated["matched_NAVTEST44_NavHard34"]["v1"][a][study.V2WIN] for a in grouping.MIDDLE},
        "v2": {a: evaluated["matched_NAVTEST44_NavHard34"]["v2"][a][study.V2WIN] for a in grouping.MIDDLE},
        "navhard": {a: hard[a][study.V2WIN] for a in grouping.MIDDLE},
    }
    unchanged(study.HOME / "fair-score-only.json", {"official_study": bind(base),
              "reference_selection_compare_vs_same_six_heads_v2_argmax": comparison,
              "comparison_requires_same_candidate_geometry": True, "trained_reference_still_evaluated_in_control": True,
              "control": study.V2WIN, "control_selection_eligible": False, "NAVTEST_recordings": 44, "NavHard_recordings": 34})
    print({k: comparison[k][study.FIXED] for k in comparison}, flush=True)


if __name__ == "__main__":
    main()
