"""Paired comparisons of source-frozen extension heads on the exact Waymo feature replay."""

from itertools import combinations

from common import FREEZE, OUT, RUNTIME, bind, once, read, sha
from score_validation import paired_intervals


ROOT = OUT / "extensions"
ARMS = ("six-components-guard", "paired-m00", "absolute-m00", "drivor-mean", "g2-drivor")


def compare():
    config = read(FREEZE)
    accepted = {}
    scores = {}
    paths = {}
    for arm in ARMS:
        folder = ROOT / "heads" / arm / "dlc"
        proof = folder / "accepted.json"
        data = read(proof)
        score = data["row_scores"]
        if (data["status"] != "WOD_EXTENSION_PAIRED_ACCEPTED" or data["arm"] != arm or
                bind(OUT / "dlc/accepted.json") != data["base_acceptance"] or sha(score["path"]) != score["sha256"]):
            raise ValueError(f"Unaccepted or mismatching Waymo score for {arm}")
        accepted[arm] = data
        paths[arm] = bind(proof)
        rows = read(score["path"])
        if set(rows["rfs"]) != set(config["targets"]) or set(rows["common_4s"]) != set(config["targets"]):
            raise ValueError(f"Different Waymo evaluation roster for {arm}")
        scores[arm] = rows
    labels = read(RUNTIME / "labels.json")
    results = {}
    for cohort in ("paired", "complete_history_only"):
        keys = [key for key in config["targets"] if cohort == "paired" or key not in config["padding_targets"]]
        groups = {}
        for key in keys:
            groups.setdefault(labels[key]["category"], []).append(key)
        effects = []
        for first, second in combinations(ARMS, 2):
            paired_rows = {"native-soft-mix": scores[first]["rfs"], "original": scores[second]["rfs"]}
            rfs = paired_intervals(paired_rows, groups, True)["original"]
            a = accepted[first]["results"][cohort]["common_4s"]
            b = accepted[second]["results"][cohort]["common_4s"]
            effects.append({"first": first, "second": second, "rfs_first_minus_second": rfs["main_minus_comparator"],
                            "rfs_ci95": rfs["ci95"], "ade_4s_first_minus_second_m": a["ade_4s_m"]-b["ade_4s_m"]})
        results[cohort] = {"frames": len(keys), "effects": effects,
                           "scores": {arm: accepted[arm]["results"][cohort] for arm in ARMS}}
    once(ROOT / "paired-heads.json", {"status": "WOD_EXACT_FEATURE_EXTENSIONS_PAIRED_ACCEPTED",
                                     "freeze_sha256": sha(FREEZE), "arms": paths, "cohorts": results})


if __name__ == "__main__":
    compare()
