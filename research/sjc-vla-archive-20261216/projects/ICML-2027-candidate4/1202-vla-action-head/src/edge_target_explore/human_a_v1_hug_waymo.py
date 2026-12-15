"""Score the sole v1-qualified A on the exact official 479-frame Waymo population."""

import subprocess

from anchor_explore import unchanged
from human_a_v1_hug_dispatch import HOME, OLD_A, PROGRAM, TASK, nomination
from navhard_selector_actor import checked
from waymo_ab import FREEZE, HEADS, OUT, RUNTIME, bind, combine, extension, paired_intervals, read

HUMAN_BC = "anchor-bc-mean-pure-control"
GENUINE_G2 = "expert"
GENUINE_G2_LONG = "expert-native-5s"
EXPERT = TASK / "runtime/edge-external/proposal-ensemble-exact-cpu/WOD/expert-identity-corrected.json"


def main():
    _, frozen = nomination()
    authority = HOME / "provisional-hug-authority.json"
    name = frozen["full_nomination"]
    policy = checked(frozen["exact_policy"])
    checked(frozen["actor"])
    options = ["--weights", str(policy), "--program", str(PROGRAM), "--proof", str(authority),
               "--weight-sha", frozen["exact_policy"]["sha256"]]
    for phase, extra in (("freeze", options), ("infer", []), ("score", [])):
        subprocess.run(["bash", "src/edge_waymo/run_extension.sh", phase, name, *extra], cwd=TASK, check=True)

    base = OUT / "dlc/accepted.json"
    features = OUT / "extensions/dlc/features-complete.json"
    original_features = read(features)
    external_expert = read(EXPERT)
    locked = read(FREEZE)
    frames = locked["targets"]
    if (len(frames) != 479 or set(original_features["frames"]) != set(frames)
            or external_expert["whole_signed_input"] != bind(features)):
        raise ValueError("Exact current actor and native G2 must share the validated real Waymo observations")
    signature = read(HEADS / name / "freeze.json")
    if (signature["weights"]["sha256"] != frozen["exact_policy"]["sha256"] or signature["proof"] != bind(authority)
            or signature["program"]["sha256"] != frozen["actor"]["sha256"]):
        raise ValueError("Waymo did not run the native v1-nominated exact A actor")
    upstream = OUT / "dlc/row-scores.json"
    if read(base)["row_scores"] != bind(upstream):
        raise ValueError("The original official Waymo frame scores changed")
    controls = read(upstream)["rfs"]
    same_actor = {arm: extension(HEADS / arm / "dlc", arm, base, features) for arm in (name, OLD_A, HUMAN_BC)}
    ratings = {arm: result[1] for arm, result in same_actor.items()}
    ratings.update({k: controls[k] for k in (GENUINE_G2, GENUINE_G2_LONG)})
    names = {GENUINE_G2: "native_G2_single_sample_shared_4_to_5", GENUINE_G2_LONG: "native_G2_same_single_sample_native_5s"}
    labels = read(RUNTIME / "labels.json")
    scopes = {}
    for subset, size in (("paired", 479), ("complete_history_only", 478)):
        keys = [token for token in frames if subset == "paired" or token not in locked["padding_targets"]]
        categories = {}
        for token in keys:
            categories.setdefault(labels[token]["category"], []).append(token)
        if len(keys) != size or len(categories) != 10 or any(set(r) != set(frames) for r in ratings.values()):
            raise ValueError("The official Waymo roster, rated history subsets, or category membership changed")
        mean = {arm: combine(rating, categories)["rfs_overall"] for arm, rating in ratings.items()}
        for arm, (output, _) in same_actor.items():
            expected = output["results"][subset]
            if expected["spotlight_rfs"] is not None or abs(mean[arm] - expected["rfs_overall"]) > 1e-10:
                raise ValueError("The matched external comparison failed to reconstruct native RFS")
        for arm, expert_report_name in names.items():
            row = external_expert["official_results"][subset]["comparators"][expert_report_name]
            if abs(mean[arm] - row["RFS"]) > 1e-10:
                raise ValueError("The true native G2 comparator frame scores do not match its verified identity")
        paired = {}
        for arm in (OLD_A, HUMAN_BC, GENUINE_G2, GENUINE_G2_LONG):
            d = paired_intervals({"native-soft-mix": ratings[name], "original": ratings[arm]}, categories, True)["original"]
            if abs(d["main_minus_comparator"] - (mean[name] - mean[arm])) > 1e-9:
                raise ValueError("Waymo paired effects must match the original official category macro RFS")
            paired[arm] = {"new_A_minus_control": d["main_minus_comparator"], "ci95": d["ci95"]}
        scopes[subset] = {"rated_frames": size, "RFS": mean, "Spotlight": None, "paired": paired}

    unchanged(HOME / "waymo-accepted.json", {"actor": name, "same_exact_causal_Waymo_and_v1_actor": bind(authority),
              "paired_frozen_causal_G2_features": bind(features), "native": {arm: bind(HEADS / arm / "dlc/accepted.json") for arm in same_actor},
              "corrected_original_G2_identity": bind(EXPERT), "subsets": scopes, "selected_by_NAVTEST_v1_only": True,
              "scoring": "Official Waymo category macro RFS, same resampled 4 s plus 1 s completion; expert native 5 s also separately"})
    print(name, scopes, flush=True)


if __name__ == "__main__":
    main()
