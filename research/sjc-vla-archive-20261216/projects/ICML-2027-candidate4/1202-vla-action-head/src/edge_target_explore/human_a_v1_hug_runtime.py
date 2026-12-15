"""Keep the nominated A numerics while loading its isolated simulator entry."""

import argparse
from pathlib import Path
import subprocess
from unittest.mock import patch

import human_a_v1_hug_dispatch as replay
from anchor_explore import read, unchanged
from bc_expand import bind
from human_a_v1_hug_actor import load_policy
from navhard_selector_actor import checked

ACTOR = Path(__file__).with_name("human_a_v1_hug_actor.py")
OVERLAY = replay.HOME / "simulator-actor-overlay.json"


def freeze_live_entry():
    _, proof = replay.nomination()
    replay.parity(proof)
    arm = proof["full_nomination"]
    weights = checked(proof["exact_policy"])
    live = {"kind": "custom", "method": arm, "weights": str(weights), "weights_sha256": proof["exact_policy"]["sha256"],
            "plugin": str(ACTOR), "plugin_sha256": proof["actor"]["sha256"]}
    unchanged(OVERLAY, {"models": {arm: live}})
    qualification = replay.HOME / "v1-accepted.json"
    initial = read(qualification)
    unchanged(replay.HOME / "v1-live-binding.json", {"qualified_v1": bind(qualification), "historical_original_entry": initial["HUG_entry"],
              "readout_weights_unchanged": proof["exact_policy"], "actual_simulator_actor": proof["actor"],
              "live_entry": bind(OVERLAY), "same_causal_NAVTEST_fixture_bitwise": bind(replay.HOME / "hug-proofs" / (arm + ".json")),
              "complete_v1_pred": proof["v1_reference_pose_file"], "only_actor_import_isolation_changed": True})
    return proof


def emit_waymo(proof):
    name = proof["full_nomination"]
    weights = checked(proof["exact_policy"])
    authorization = replay.HOME / "provisional-hug-authority.json"
    options = ["--weights", str(weights), "--program", str(ACTOR), "--proof", str(authorization),
               "--weight-sha", proof["exact_policy"]["sha256"]]
    root = replay.TASK
    for phase, more in (("freeze", options), ("infer", []), ("score", [])):
        subprocess.run(["bash", "src/edge_waymo/run_extension.sh", phase, name, *more], cwd=root, check=True)
    subprocess.run(["bash", "src/edge_target_explore/human_a_v1_hug_waymo_runtime.sh"], cwd=root, check=True)


def main(action):
    with (patch.object(replay, "PROGRAM", ACTOR), patch.object(replay, "load_policy", load_policy),
          patch.object(replay.anchor_hug.hug, "FROZEN", OVERLAY)):
        proof = freeze_live_entry()
        if action in ("full", "smoke"):
            replay.launch(action)
        elif action == "report":
            replay.pair_complete()
        elif action == "waymo":
            emit_waymo(proof)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("ready", "smoke", "full", "report", "waymo"))
    main(parser.parse_args().action)
