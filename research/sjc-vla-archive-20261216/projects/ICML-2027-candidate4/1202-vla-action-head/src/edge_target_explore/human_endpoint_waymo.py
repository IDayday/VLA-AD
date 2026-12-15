"""Evaluate the unchanged endpoint B on Waymo after its own native HUG qualification."""

from pathlib import Path
import subprocess

from anchor_explore import read, unchanged
from bc_expand import bind
from human_a_v1_hug_dispatch import native_hug
from human_endpoint_hug import ACTOR, AUTHORITY, HOME, NAME, POLICY, TASK, prepare

EXPERT = TASK / "runtime/edge-external/proposal-ensemble-exact-cpu/WOD/expert-identity-corrected.json"


def run():
    policy = prepare()
    closed = native_hug(NAME)
    if closed["HD"] < .45:
        raise ValueError("No final Waymo endpoint role without the same actor's native HUG qualification")
    asked = ["--weights", str(POLICY), "--program", str(ACTOR), "--proof", str(AUTHORITY),
             "--weight-sha", policy["policy"]["sha256"]]
    for phase, options in (("freeze", asked), ("infer", []), ("score", [])):
        subprocess.run(["bash", "src/edge_waymo/run_extension.sh", phase, NAME, *options], cwd=TASK, check=True)
    root = TASK / "runtime/edge-waymo/extensions/heads" / NAME
    accepted = root / "dlc/accepted.json"
    doc = read(accepted)
    observed = read(Path(doc["predictions"]["path"]))["paired_feature_manifest"]
    reference = read(EXPERT)
    signed = read(root / "freeze.json")
    if (doc["arm"] != NAME or signed["program"]["sha256"] != policy["actor"]["sha256"]
            or signed["weights"]["sha256"] != policy["policy"]["sha256"] or observed != reference["whole_signed_input"]):
        raise ValueError("The official Waymo extension must match the same simulated role and real observations")
    scopes = {}
    for key, count in (("paired", 479), ("complete_history_only", 478)):
        item = doc["results"][key]
        comparator = reference["official_results"][key]["comparators"]["native_G2_single_sample_shared_4_to_5"]["RFS"]
        delta = item["paired_deltas"]["expert"]
        if (item["count"] != count or item["spotlight_rfs"] is not None
                or abs(delta["extension_minus_comparator"] - (item["rfs_overall"] - comparator)) > 1e-10):
            raise ValueError("The native G2 pair and official Waymo category population differ")
        scopes[key] = {"frames": count, "RFS": item["rfs_overall"], "native_same_horizon_G2": comparator, "paired_delta": delta}
    unchanged(HOME / "waymo-accepted.json", {"actual_B": NAME, "frozen_B": bind(AUTHORITY), "exact_HUG": closed,
              "official": bind(accepted), "same_Waymo_observation_signature": observed, "subsets": scopes})


if __name__ == "__main__":
    run()
