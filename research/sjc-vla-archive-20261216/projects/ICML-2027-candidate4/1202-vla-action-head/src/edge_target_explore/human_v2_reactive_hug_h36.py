"""Run the previously signed hard v2 actor once on the newly authorized h36 slot."""

from pathlib import Path
import socket
from unittest.mock import patch

import anchor_hug
from anchor_explore import TASK, read, unchanged
from bc_expand import bind
from human_v2_reactive import HARD, HOME, HUG_ROOT, PLUGIN, model, proof
from human_v2_reactive_hug import INTERPOLATED_HOME, nominate

ARCHIVE = TASK / "records/edge-cluster/reactive-hard-hug-directed-h36"
ARCHIVED_TASK = ARCHIVE / "c4-e4-human-v2-reactive-transfer-hug-hard.json"


def main():
    if not socket.gethostname().startswith(INTERPOLATED_HOME + "-"):
        raise ValueError("This recovery is authorized only for h36")
    arm, _ = nominate("hard")
    if arm != HARD:
        raise ValueError("Unexpected hard actor after the slot change")
    authority = HOME / "HUG-hard-release.json"
    ready = read(HOME / "hard-ready.json")
    if (ready["closure_identity"] != bind(authority)
            or ready["same_actor_real_DSW_run"] != bind(HUG_ROOT / HARD / "smoke/complete.json")
            or ready["real_actor_weights"] != bind(model(HARD)[1])):
        raise ValueError("The verified real DSW closed loop or locked actor changed")
    proof(HARD)
    old = read(ARCHIVED_TASK)
    frozen = read(authority)
    if old["resources"]["gpus"] != 16 or frozen["full_nomination"] != HARD:
        raise ValueError("Change in the originally signed hard HUG request")
    unchanged(HOME / "hard-node-transfer.json", {"original_unclaimed_task": bind(ARCHIVED_TASK),
              "original_policy_and_scenario_authority": bind(authority), "actual_authorized_node": INTERPOLATED_HOME,
              "real_online_ready": bind(HOME / "hard-ready.json"), "unchanged_same_16_PPU_controller_seed_and_policy": True})
    with (patch.object(anchor_hug, "ROOT", HOME), patch.object(anchor_hug, "model", model),
          patch.object(anchor_hug, "ACTOR", PLUGIN), patch.object(anchor_hug, "SELECTION", authority)):
        anchor_hug.launch(HARD, "full")


if __name__ == "__main__":
    main()
