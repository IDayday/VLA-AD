"""Pair the deployed A/B Waymo commands and the corrected native G2 comparator."""

from pathlib import Path

from waymo_ab import FREEZE, HEADS, OUT, RUNTIME, TASK, bind, combine, extension, once, paired_intervals, read

A = "human-six-e10-a00"
B = "proposal-ensemble-se2-mean"
ROOT = TASK / "runtime/edge-target-explore/human-same-anchor-ab/selected-transfer"
B_ROOT = TASK / "runtime/edge-external/proposal-ensemble-exact-cpu/WOD"


def main():
    base = OUT / "dlc/accepted.json"
    features = OUT / "extensions/dlc/features-complete.json"
    paths = {A: HEADS / A / "dlc", B: B_ROOT / "heads" / B / "dlc"}
    result = {arm: extension(path, arm, base, features) for arm, path in paths.items()}
    expert_identity = B_ROOT / "expert-identity-corrected.json"
    expert = read(expert_identity)
    if (expert["same_current_B_official"] != bind(paths[B] / "accepted.json") or
            expert["whole_signed_input"] != bind(features)):
        raise ValueError("The corrected expert must evaluate the same true Waymo observation")
    canonical = read(base)
    if canonical["row_scores"] != bind(OUT / "dlc/row-scores.json"):
        raise ValueError("The original native expert scores changed")
    controls = read(OUT / "dlc/row-scores.json")["rfs"]
    frozen = read(FREEZE)
    labels = read(RUNTIME / "labels.json")
    files = {arm: bind(p / "accepted.json") for arm, p in paths.items()}
    scope = {}
    for cohort, size in (("paired", 479), ("complete_history_only", 478)):
        tokens = [key for key in frozen["targets"] if cohort == "paired" or key not in frozen["padding_targets"]]
        categories = {}
        for key in tokens:
            categories.setdefault(labels[key]["category"], []).append(key)
        if len(tokens) != size or len(categories) != 10:
            raise ValueError("Changed Waymo validation category populations")
        ratings = {arm: data[1] for arm, data in result.items()}
        ratings.update({"native_G2_shared_horizon": controls["expert"],
                        "native_G2_native_5s": controls["expert-native-5s"]})
        mean = {arm: combine(rows, categories)["rfs_overall"] for arm, rows in ratings.items()}
        for arm in (A, B):
            expected = result[arm][0]["results"][cohort]
            if expected["spotlight_rfs"] is not None or abs(mean[arm] - expected["rfs_overall"]) > 1e-10:
                raise ValueError("Cannot reproduce the official category aggregation")
        name_map = {"native_G2_shared_horizon": "native_G2_single_sample_shared_4_to_5",
                    "native_G2_native_5s": "native_G2_same_single_sample_native_5s"}
        for alias, name in name_map.items():
            if abs(expert["official_results"][cohort]["comparators"][name]["RFS"] - mean[alias]) > 1e-10:
                raise ValueError("Native expert labels do not match the corrected comparator identity")
        pairs = {}
        for left, right in ((B, A), (A, "native_G2_shared_horizon"), (B, "native_G2_shared_horizon"),
                            (A, "native_G2_native_5s"), (B, "native_G2_native_5s")):
            step = paired_intervals({"native-soft-mix": ratings[left], "original": ratings[right]},
                                    categories, True)["original"]
            if abs(step["main_minus_comparator"] - (mean[left] - mean[right])) > 1e-9:
                raise ValueError("Paired effect and official macro means disagree")
            pairs[left + " minus " + right] = {"RFS_difference": step["main_minus_comparator"], "ci95": step["ci95"]}
        scope[cohort] = {"rated_frames": len(tokens), "RFS": mean, "Spotlight": None, "paired": pairs}
    once(ROOT / "waymo-role-pairs.json", {"A_and_B_native": files, "expert_identity": bind(expert_identity),
         "same_g2_observations": bind(features), "subsets": scope, "selection_used_waymo": False,
         "score": "Official category-macro RFS on the matched 4-to-5-second Waymo evaluator",
         "bootstrap_units": "Original scene within each rating category"})
    print({k: (v["RFS"], v["paired"][B + " minus " + A]) for k, v in scope.items()}, flush=True)


if __name__ == "__main__":
    main()
