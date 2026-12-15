"""Close the exact pre-admitted v2-only human-BC actors on HUGSIM."""

import argparse
from pathlib import Path
import socket
from unittest.mock import patch

import anchor_hug
from anchor_explore import TASK, digest, read, unchanged
from bc_expand import bind
from human_v2_reactive import FULL, HARD, HOME, HUG_ROOT, LOCK, LOW, PLUGIN, model, proof

HARD_HOME = "dlc1y655hnd6ohva"
INTERPOLATED_HOME = "dlch36bkb1sl1c3u"


def nominate(kind):
    if kind == "hard":
        record = HOME / "hard-v2-accepted.json"
        actual = read(record)
        before = actual["original_v1_and_NavHard"]["v2-e40-a00"]
        new = actual["native_v2"]["v2-e40-a00"]
        ordinary = new["value"] >= 92 and before["NavHard"]["value"] >= 45
        if before["v1"]["commands"]["sha256"] != new["forecast_sha256"]:
            raise ValueError("The hard v2-only actor changed command forecasts")
        basis = {"same_original_Hard": before, "independent_full_v2": new, "native_qualification": bind(record)}
        if not ordinary:
            selected = read(HOME / "selection.json")
            if selected["primary_436"] not in (LOW, FULL) or selected["hard_control_436"] != HARD:
                raise ValueError("Hard readout neither independently qualifies nor is the fixed comparator for a qualifying interpolation")
            basis["sole_same_weight_control"] = bind(HOME / "selection.json")
        return HARD, basis
    selected = read(HOME / "selection.json")
    arm = selected["primary_436"]
    if arm not in (LOW, FULL) or not selected["exact_roles"][arm]["B_dual_eligible"]:
        raise ValueError("No separately qualified interpolated v2-only actor")
    return arm, {"isolated_nomination": bind(HOME / "selection.json"), "complete_native_results": selected["exact_roles"][arm]}


def run(kind, phase):
    arm, basis = nominate(kind)
    authority = HOME / ("HUG-" + kind + "-release.json")
    unchanged(authority, {"full_nomination": arm, "role": kind, "basis": basis, "pre_registration": bind(LOCK),
                         "hard_node": HARD_HOME, "interpolated_node": INTERPOLATED_HOME})
    proof(arm)
    if phase == "full":
        node = HARD_HOME if kind == "hard" else INTERPOLATED_HOME
        if not socket.gethostname().startswith(node + "-"):
            raise ValueError("Use the exact declared DLC with the active peer schedule")
        ready = read(HOME / (kind + "-ready.json"))
        root = HUG_ROOT / arm / "smoke" / "complete.json"
        if ready["same_actor_real_DSW_run"] != bind(root) or ready["closure_identity"] != bind(authority):
            raise ValueError("The actual one-card online actor acceptance changed")
    with (patch.object(anchor_hug, "ROOT", HOME), patch.object(anchor_hug, "model", model),
          patch.object(anchor_hug, "ACTOR", PLUGIN), patch.object(anchor_hug, "SELECTION", authority)):
        anchor_hug.launch(arm, phase)
    if phase == "smoke":
        result = HUG_ROOT / arm / "smoke" / "complete.json"
        done = read(result)
        if (done["scenes"], done["devices"], done["arm"], done["controller"]) != (1, 1, arm, "corrected_heading_v1"):
            raise ValueError("Wrong HUG native controller or primary actor on the DSW real short gate")
        unchanged(HOME / (kind + "-ready.json"), {"closure_identity": bind(authority),
                  "same_actor_real_DSW_run": bind(result), "real_actor_weights": bind(model(arm)[1]),
                  "passed": True, "weights_sha256": digest(model(arm)[1])})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("hard", "interpolated"))
    parser.add_argument("phase", choices=("smoke", "full"))
    args = parser.parse_args()
    run(args.kind, args.phase)
