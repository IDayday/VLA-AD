"""Prepare the sole qualified bounded B and keep its full HUG gate conditional."""

import argparse
import socket
from unittest.mock import patch

import numpy as np
import torch

import anchor_hug
from anchor_explore import TASK, digest, read, unchanged
from bc_expand import bind
from human_bounded_actor import load_policy
from human_bounded_interpolation import ACTOR, ARMS, HOME, LOCK, PACKAGE

ORIGINAL_HARD = TASK / "runtime/edge-evening/hugsim/corrected_heading_v1/human-v2-e40-a00/full/complete.json"
HUG = TASK / "runtime/edge-evening/hugsim/corrected_heading_v1"


def model(name):
    return name, HOME / "policies" / (name + ".json")


def qualified_actor():
    score = HOME / "accepted.json"
    result = read(score)
    selected = result["first_HUG_only_if_hard_below_0_45"]
    if selected not in ARMS:
        return None
    stage = result["all_signed_native"][selected]
    if stage["v2"]["value"] < 92 or stage["navhard"]["value"] < 45:
        raise ValueError("Additional B did not pass both native thresholds as one actual actor")
    if stage["v1"]["forecast_sha256"] != stage["v2"]["forecast_sha256"]:
        raise ValueError("Exact actor does not share the same physical NAVTEST prediction across protocols")
    name, weights = model(selected)
    entry = TASK / "runtime/edge-evening/policies" / name / "hug-entry.json"
    unchanged(entry, {"kind": "custom", "method": name, "weights": str(weights), "weights_sha256": digest(weights),
                      "plugin": str(ACTOR), "plugin_sha256": digest(ACTOR)})
    signature = HOME / "hug-engineering-admission.json"
    unchanged(signature, {"full_nomination": selected, "analysis": bind(score), "numeric_actor": bind(weights),
                          "online_plugin": bind(ACTOR), "HUG_entry": bind(entry), "same_v1_v2_waypoints": stage["v2"]["forecast_sha256"],
                          "registered": bind(LOCK), "engineering_only_until_hard_full_score": True})
    return selected, signature


def admission():
    hard = read(ORIGINAL_HARD)
    if (hard["scenes"], hard["reconstructions"], hard["controller"], hard["devices"]) != (436, 81, "corrected_heading_v1", 16):
        raise ValueError("Only the true completed 436-scenario hard B can allow a second full run")
    if hard["scores"]["hdscore"] >= .45:
        return None
    active = qualified_actor()
    if active is None:
        return None
    actor, engineering = active
    signature = HOME / "hug-admission.json"
    unchanged(signature, {"full_nomination": actor, "engineering_admission": bind(engineering),
                          "hard_full_HUG": bind(ORIGINAL_HARD), "one_conditional_native_full_run": True})
    return actor, signature


def launch(stage, node=None):
    seed = qualified_actor()
    if seed is None:
        print("No independently qualified bounded actor", flush=True)
        return
    selected, engineering = seed
    a = read(engineering)
    p = HOME / "TEST" / (selected + ".json")
    if digest(p) != a["same_v1_v2_waypoints"]:
        raise ValueError("The actual official full prediction changed")
    torch.set_num_threads(1)
    actor = load_policy(model(selected)[1])
    original = read(p)
    fixture = PACKAGE.parent / "edge-g2-94-92/example-features.npz"
    with np.load(fixture, allow_pickle=False) as f:
        x, q, h = [torch.from_numpy(f[k]) for k in ("z", "query", "aux")]
        for i, token in enumerate(f["tokens"].tolist()):
            emitted = actor(x[i:i+1], q[i:i+1], h[i:i+1]).numpy()[0]
            if not np.array_equal(emitted.view(np.uint32), np.asarray(original[token], np.float32).view(np.uint32)):
                raise ValueError("The online actor cannot reproduce the exact data sent to both NAVTEST protocols")
    unchanged(HOME / "hug-proofs" / (selected + ".json"), {"checkpoint": a["numeric_actor"]["sha256"],
              "actor": digest(ACTOR), "tested_observations": 8, "bitwise": True, "from": bind(engineering)})
    authority = engineering
    if stage == "full":
        closed = admission()
        if closed is None:
            print("Conditional full HUGSIM gate did not activate", flush=True)
            return
        chosen, authority = closed
        if chosen != selected or not node or not socket.gethostname().startswith(node + "-"):
            raise ValueError("The exact selected actor must use its explicitly authorized physical node")
        accepted = HUG / selected / "smoke" / "complete.json"
        ready = read(HOME / "hug-ready.json")
        if ready["same_actual_DSW_model"] != bind(accepted) or ready["exact_role"] != bind(engineering):
            raise ValueError("No same-actor verified one-card engineering closure")
    with (patch.object(anchor_hug, "ROOT", HOME), patch.object(anchor_hug, "model", model),
          patch.object(anchor_hug, "ACTOR", ACTOR), patch.object(anchor_hug, "SELECTION", authority)):
        anchor_hug.launch(selected, stage)
    if stage == "smoke":
        accepted = HUG / selected / "smoke" / "complete.json"
        r = read(accepted)
        if (r["scenes"], r["devices"], r["controller"]) != (1, 1, "corrected_heading_v1"):
            raise ValueError("Unexpected actual DSW engineering control")
        unchanged(HOME / "hug-ready.json", {"same_actual_DSW_model": bind(accepted), "exact_role": bind(engineering)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("engineer", "admit", "smoke", "full"))
    parser.add_argument("--node", choices=("dlc1y655hnd6ohva", "dlch36bkb1sl1c3u"))
    args = parser.parse_args()
    if args.action in ("engineer", "admit"):
        {"engineer": qualified_actor, "admit": admission}[args.action]()
    else:
        launch(args.action, args.node)
