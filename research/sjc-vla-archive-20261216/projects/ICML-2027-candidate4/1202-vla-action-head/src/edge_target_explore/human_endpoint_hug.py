"""Prepare the single endpoint-preserving B for its conditional native HUGSIM turn."""

import argparse
from pathlib import Path
import socket
from unittest.mock import patch

import numpy as np
import torch

import anchor_hug
from anchor_explore import read, unchanged
from bc_expand import bind
from human_a_v1_hug_dispatch import BOUNDED, BOUNDED_B, HARD_B, INCUMBENT_B, closure_gate, native_hug, pair_native
from human_endpoint_actor import load_policy
from human_endpoint_control import ACTOR, HOME, LOCK, NAME, PACKAGE, TASK
from navhard_selector_actor import checked

AUTHORITY = HOME / "HUG-fixed-endpoint-authority.json"
POLICY = HOME / "policy.json"
NATIVE = HOME / "accepted.json"
REGISTER = HOME / "HUG-engineering.json"
PROOF = HOME / "hug-proofs" / (NAME + ".json")
HUG = TASK / "runtime/edge-evening/hugsim/corrected_heading_v1"
NODES = ("dlc1y655hnd6ohva", "dlch36bkb1sl1c3u")


def prepare():
    data = read(NATIVE)
    one = data["fully_observed_native_metrics"][NAME]
    if not data["B_native_dual_eligible"] or one["v2"]["value"] < 92 or one["navhard"]["value"] < 45:
        raise ValueError("The endpoint control must cross both ePDMS gates with the very same causal actor")
    if one["v1"]["actual_commands"] != one["v2"]["actual_commands"]:
        raise ValueError("These NAVSIM native protocols did not use matching real commands")
    if not data["official_linked_B_hard_vs_endpoint"]["all_normalized_weights_bitwise_equal"]:
        raise ValueError("The complete 450-frame endpoint weight identity was not verified")
    unchanged(AUTHORITY, {"full_nomination": NAME, "frozen_endpoint": bind(LOCK), "actor": bind(ACTOR),
              "policy": bind(POLICY), "both_NATIVE_ePDMS": bind(NATIVE), "issued_NAVTEST": one["v2"]["actual_commands"],
              "only_after_hard_and_bounded_fail_native_closure": True})
    p = TASK / "runtime/edge-evening/policies" / NAME / "hug-entry.json"
    unchanged(p, {"kind": "custom", "method": NAME, "weights": str(POLICY), "weights_sha256": bind(POLICY)["sha256"],
              "plugin": str(ACTOR), "plugin_sha256": bind(ACTOR)["sha256"]})
    return read(AUTHORITY)


def release_condition():
    dispatch = BOUNDED / "HUG-conditional-dispatch.json"
    outcome = read(dispatch)
    if outcome["action"] == "run_one_complete_436":
        after = BOUNDED / "HUG-bounded-complete.json"
        previous = read(after)
        if previous["actual_same_actor"] != BOUNDED_B or previous["native"] != native_hug(BOUNDED_B)["native"]:
            raise ValueError("Use the same exact preceding bounded B and its complete physical receipt")
    elif outcome["action"] != "not_run_by_preregistration_hard_met_HD":
        raise ValueError("The earlier HUG experiment still has an unresolved disposition")
    gate = closure_gate()
    if gate["action"] != "eligible_for_one_A_HUG":
        return {"run": False, "reason": gate["action"], "closed_roles": gate}
    return {"run": True, "reason": "neither earlier dual-qualified B has met HUG and no released model has met NavSafe",
            "closed_roles": gate}


def verify_single(policy):
    tensor_path = PACKAGE.parent / "edge-g2-94-92/example-features.npz"
    torch.set_num_threads(1)
    head = load_policy(checked(policy["policy"]))
    forecast = policy["issued_NAVTEST"]
    poses = read(checked({"path": forecast["file"], "sha256": forecast["sha256"]}))
    with np.load(tensor_path, allow_pickle=False) as d:
        z, q, h = (torch.from_numpy(d[field]) for field in ("z", "query", "aux"))
        for i, key in enumerate(d["tokens"].tolist()):
            r = head(z[i:i + 1], q[i:i + 1], h[i:i + 1]).numpy()[0]
            if not np.array_equal(r.view(np.uint32), np.asarray(poses[key], np.float32).view(np.uint32)):
                raise ValueError("Runtime endpoint B must reproduce the issued native NAVSIM path bitwise")
    unchanged(PROOF, {"checkpoint": policy["policy"]["sha256"], "actor": policy["actor"]["sha256"],
              "signed_fixture": bind(tensor_path), "real_observations_bitwise": len(z)})


def model(name):
    if name != NAME:
        raise ValueError("Only the fixed endpoint B was registered")
    return name, POLICY


def run(stage, node):
    policy = prepare()
    verify_single(policy)
    if stage == "full":
        if node not in NODES or not socket.gethostname().startswith(node + "-"):
            raise ValueError("The service must run on the explicitly bound 16-PPU node")
        gate = release_condition()
        unchanged(HOME / "HUG-conditional-dispatch.json", {**gate, "authorized_node": node, "actor": bind(AUTHORITY)})
        if not gate["run"]:
            print(gate, flush=True)
            return
        if read(REGISTER)["native"] != bind(HUG / NAME / "smoke/complete.json"):
            raise ValueError("A real same-actor single-card end-to-end test is required")
    with (patch.object(anchor_hug, "ROOT", HOME), patch.object(anchor_hug, "model", model),
          patch.object(anchor_hug, "ACTOR", ACTOR), patch.object(anchor_hug, "SELECTION", AUTHORITY)):
        anchor_hug.launch(NAME, stage)
    if stage == "smoke":
        complete = HUG / NAME / "smoke/complete.json"
        d = read(complete)
        if (d["devices"], d["scenes"], d["controller"]) != (1, 1, "corrected_heading_v1"):
            raise ValueError("The endpoint actor must be the same real rollout and ego controller")
        unchanged(REGISTER, {"native": bind(complete), "exact_same_trajectory_Frozen": bind(AUTHORITY)})


def report():
    dispatch = read(HOME / "HUG-conditional-dispatch.json")
    if not dispatch["run"]:
        return
    policy = prepare()
    candidate = {"exact_policy": policy["policy"], "actor": policy["actor"]}
    compare = [HARD_B, INCUMBENT_B, "expert", "anchor-bc-mean-pure-control"]
    if (HUG / BOUNDED_B / "full/complete.json").is_file():
        compare.insert(1, BOUNDED_B)
    summary = pair_native(NAME, candidate, compare)
    unchanged(HOME / "HUG-endpoint-accepted.json", {"exact_three_native_protocol_actor": bind(AUTHORITY), **summary})
    print(NAME, summary["actual_full_HUG"]["scores"]["hdscore"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("prepare", "gate", "smoke", "full", "report"))
    parser.add_argument("--node", choices=NODES)
    cli = parser.parse_args()
    if cli.step in ("full", "smoke"):
        run(cli.step, cli.node)
    elif cli.step == "gate":
        print(release_condition(), flush=True)
    else:
        {"prepare": prepare, "report": report}[cli.step]()
