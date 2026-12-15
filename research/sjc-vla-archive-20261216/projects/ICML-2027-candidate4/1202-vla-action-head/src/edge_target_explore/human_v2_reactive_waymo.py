"""Score only the two registered HUG actors on the existing real Waymo observations."""

import argparse
from pathlib import Path
import subprocess
import sys

from anchor_explore import TASK, read, unchanged
from bc_expand import bind
from human_v2_reactive import FULL, HARD, HOME, LOW, PLUGIN, model

EXPERT = TASK / "runtime/edge-external/proposal-ensemble-exact-cpu/WOD/expert-identity-corrected.json"
PURE_B = TASK / "runtime/edge-external/proposal-ensemble-exact-cpu/WOD/heads/proposal-ensemble-se2-mean/dlc/accepted.json"
TOKEN_MAP = TASK / "runtime/edge-waymo/extensions/dlc/features-complete.json"


def nominated(kind):
    if kind == "hard":
        proof = HOME / "hard-v2-accepted.json"
        p = read(proof)
        row = p["native_v2"]["v2-e40-a00"]
        if row["value"] < 92 or p["original_v1_and_NavHard"]["v2-e40-a00"]["NavHard"]["value"] < 45:
            raise ValueError("Hard comparator has no independent native start authorization")
        return HARD, proof
    result = HOME / "selection.json"
    admission = read(result)
    arm = admission["primary_436"]
    if arm not in (FULL, LOW):
        return None, result
    return arm, result


def waymo(kind):
    arm, proof = nominated(kind)
    accepted = HOME / ("WOD-" + kind + "-accepted.json")
    if arm is None:
        unchanged(accepted, {"role": kind, "nomination": bind(proof), "no_interpolated_actor_passed_both_native_gates": True})
        return
    _, weights = model(arm)
    authorization = HOME / ("WOD-" + kind + "-authority.json")
    unchanged(authorization, {"same_closed_loop_model": arm, "weights": bind(weights), "plugin": bind(PLUGIN),
                              "native_NAVSIM_handoff": bind(proof), "official_ratings_used_for_nomination": False})
    requested = ["--weights", str(weights), "--program", str(PLUGIN), "--proof", str(authorization),
                 "--weight-sha", bind(weights)["sha256"]]
    for operation, args in (("freeze", requested), ("infer", []), ("score", [])):
        subprocess.run(["bash", "src/edge_waymo/run_extension.sh", operation, arm, *args], check=True, cwd=TASK)
    folder = TASK / "runtime/edge-waymo/extensions/heads" / arm
    native = folder / "dlc/accepted.json"
    evidence = read(native)
    signed = read(folder / "freeze.json")
    reference = read(EXPERT)
    incumbent = read(PURE_B)
    observations = read(Path(evidence["predictions"]["path"]))["paired_feature_manifest"]
    if (observations["sha256"] != bind(TOKEN_MAP)["sha256"] or observations != reference["whole_signed_input"]
            or evidence["arm"] != arm or signed["weights"]["sha256"] != bind(weights)["sha256"]
            or signed["program"]["sha256"] != bind(PLUGIN)["sha256"]
            or signed["proof"]["sha256"] != bind(authorization)["sha256"]):
        raise ValueError("Official Waymo did not use the same model or true causal observation population")
    scopes = {}
    for cohort, num in (("paired", 479), ("complete_history_only", 478)):
        row = evidence["results"][cohort]
        expert = row["paired_deltas"]["expert"]
        official_expert = reference["official_results"][cohort]["comparators"]["native_G2_single_sample_shared_4_to_5"]["RFS"]
        if (row["count"] != num or row["spotlight_rfs"] is not None
                or abs(row["rfs_overall"] - official_expert - expert["extension_minus_comparator"]) > 1e-8):
            raise ValueError("The matched native expert must agree with corrected original G2 identity and horizon")
        scopes[cohort] = {"rated_observations": num, "RFS": row["rfs_overall"], "Spotlight": None,
                          "same_native_G2_horizon_RFS": official_expert, "minus_native_G2_with_shared_extension": expert,
                          "minus_native_G2_direct_5s": row["paired_deltas"]["expert-native-5s"],
                          "incumbent_B_RFS": incumbent["results"][cohort]["rfs_overall"]}
    unchanged(accepted, {"role": kind, "model": arm, "exact_HUG_qualification": bind(proof), "same_numeric_head": bind(weights),
              "native": bind(native), "frozen_WOD_actor_authority": bind(authorization), "same_causal_observations": bind(TOKEN_MAP), "mediation_control_before_any_B_replacement": True,
              "corrected_original_G2_identity": bind(EXPERT), "4s_to_5s_official_RFS": scopes})
    print(arm, scopes, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("hard", "interpolated"))
    waymo(parser.parse_args().role)
