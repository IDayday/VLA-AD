"""Admit only the v1-qualified fixed-endpoint A after the earlier real HUG outcome."""

import argparse
import fcntl
import socket
import subprocess
from unittest.mock import patch

import numpy as np
import torch

import anchor_hug
from anchor_explore import read, unchanged
from bc_expand import bind
from human_a_v1_hug_dispatch import BOUNDED_B, ENDPOINT_B, INCUMBENT_B, NAVSAFE, OLD_A, closure_gate, native_hug, native_navsafe, pair_native
from human_endpoint_actor import load_policy
from human_final_shared_release import NARROW_A, PULLBACK_A, a_window_record
from human_v1_endpoint_transfer import ACTOR, CANDIDATE, HOME, PACKAGE, POLICY, TASK
from navhard_selector_actor import checked

HUG = TASK / "runtime/edge-evening/hugsim/corrected_heading_v1"
NARROW = TASK / "runtime/edge-external/human-a-narrow-margin"
AUTHORITY = HOME / "HUG-input-authority.json"
OVERLAY = HOME / "endpoint-A-simulator-overlay.json"
PROOF = HOME / "hug-proofs" / (CANDIDATE + ".json")
WOD = HOME / "waymo-accepted.json"
SMOKE = HOME / "HUG-real-DSW-ready.json"


def gate():
    baseline = read(HOME / "v1-accepted.json")
    if baseline["frozen_only_possible_HUG"] != CANDIDATE or baseline["scores"][CANDIDATE]["value"] < 94.:
        return {"action": "stop_A_endpoint_below_94"}
    exact = closure_gate()
    checked_a = set(exact["actual_qualified_B_HUG"])
    if exact["action"] != "eligible_for_one_A_HUG":
        return {"action": "stop_earlier_qualified_closed_loop_achieved", "earlier": exact}
    if not {BOUNDED_B, ENDPOINT_B} <= checked_a:
        return {"action": "wait_B_closed_loop", "earlier": exact}
    old_narrow = HUG / NARROW_A / "full/complete.json"
    if not old_narrow.is_file():
        if (NARROW / "full-skipped.json").is_file():
            return {"action": "stop_prior_narrow_not_run", "reason": bind(NARROW / "full-skipped.json")}
        return {"action": "wait_real_narrow_HUG_436", "earlier": exact}
    prior = native_hug(NARROW_A)
    a25 = native_hug(PULLBACK_A)
    hard_navsafe = NAVSAFE / "human-hard-b/matched-with-b/complete.json"
    if hard_navsafe.is_file():
        description = native_navsafe(hard_navsafe, "human-v2-e40-a00")
        if description["DS"] >= 70.:
            return {"action": "stop_hard_B_reached_NavSafe", "earlier": exact, "hard_B": description}
    if prior["HD"] >= .45 or a25["HD"] >= .45:
        return {"action": "stop_earlier_real_A_met_HUG", "narrow_same_A": prior, "quarter_same_A": a25}
    return {"action": "admit_one_endpoint_A", "earlier": exact, "narrow_same_A": prior, "quarter_same_A": a25}


def maintain():
    identity = {"full_nomination": CANDIDATE, "exact_policy": bind(POLICY), "actor": bind(ACTOR)}
    arm, weights, actor, v1, _ = a_window_record()
    if (arm, weights, actor) != (CANDIDATE, identity["exact_policy"], identity["actor"]):
        raise ValueError("Live closure A does not match its independently scored v1 policy")
    immutable = {**identity, "NAVTEST_v1": v1, "source": bind(HOME / "v1-accepted.json")}
    unchanged(AUTHORITY, immutable)
    unchanged(OVERLAY, {"models": {CANDIDATE: {"kind": "custom", "method": CANDIDATE, "weights": str(POLICY),
              "weights_sha256": weights["sha256"], "plugin": str(ACTOR), "plugin_sha256": actor["sha256"]}}})
    features = PACKAGE.parent / "edge-g2-94-92/example-features.npz"
    samples = read(checked(v1["forecast"]))
    torch.set_num_threads(1)
    policy = load_policy(POLICY)
    with np.load(features, allow_pickle=False) as f:
        z, q, aux = (torch.from_numpy(f[key]) for key in ("z", "query", "aux"))
        for i, t in enumerate(f["tokens"].tolist()):
            physical = policy(z[i:i + 1], q[i:i + 1], aux[i:i + 1]).numpy()[0]
            if not np.array_equal(physical.view(np.uint32), np.asarray(samples[t], np.float32).view(np.uint32)):
                raise ValueError("The actual online endpoint A does not match its issued native v1 commands")
    unchanged(PROOF, {"checkpoint": weights["sha256"], "actor": actor["sha256"], "real_N_matches_bitwise": len(z),
              "fixture": bind(features), "exact_qualification": bind(AUTHORITY)})
    return immutable


def waymo():
    decision = gate()
    if decision["action"] != "admit_one_endpoint_A":
        raise ValueError("A endpoint must wait for real earlier HUG: " + decision["action"])
    exact = maintain()
    opt = ["--weights", str(POLICY), "--program", str(ACTOR), "--proof", str(AUTHORITY), "--weight-sha", exact["exact_policy"]["sha256"]]
    for phase, extra in (("freeze", opt), ("infer", []), ("score", [])):
        subprocess.run(["bash", "src/edge_waymo/run_extension.sh", phase, CANDIDATE, *extra], cwd=TASK, check=True)
    root = TASK / "runtime/edge-waymo/extensions/heads" / CANDIDATE
    native = root / "dlc/accepted.json"
    data = read(native)
    actual = read(root / "freeze.json")
    if (data["arm"] != CANDIDATE or actual["program"]["sha256"] != exact["actor"]["sha256"]
            or actual["weights"]["sha256"] != exact["exact_policy"]["sha256"]):
        raise ValueError("The actual fixed time-window actor changed before Waymo")
    scored = {k: data["results"][k] for k in ("paired", "complete_history_only")}
    if tuple(v["count"] for v in scored.values()) != (479, 478) or any(v["spotlight_rfs"] is not None for v in scored.values()):
        raise ValueError("Use the real official 479/478 rated frames")
    unchanged(WOD, {"native": bind(native), "same_actual_v1_A": bind(AUTHORITY), "official_4_to_5": scored,
              "HUG_condition_at_Waymo": decision})


def launch(stage, node):
    exact = maintain()
    decision = gate()
    if decision["action"] != "admit_one_endpoint_A":
        if stage == "full" and decision["action"].startswith("stop"):
            unchanged(HOME / "HUG-skipped.json", decision)
            return
        raise ValueError("Cannot start an additional full HUG without the actual prior closed loop: " + decision["action"])
    if stage == "full":
        if not node or socket.gethostname() != node + "-master-0":
            raise ValueError("This single full simulation must use its explicitly admitted 16-PPU job")
        proof = read(SMOKE)
        if (proof["same_actor"] != bind(AUTHORITY) or proof["real_native"] != bind(HUG / CANDIDATE / "smoke/complete.json")
                or read(WOD)["same_actual_v1_A"] != bind(AUTHORITY)):
            raise ValueError("The same actor must honestly pass both real DSW and Waymo before the native rollout")
        unchanged(HOME / "HUG-conditional-dispatch.json", {**decision, "actual_role": bind(AUTHORITY), "physical_job": node})
    with (patch.object(anchor_hug, "ROOT", HOME), patch.object(anchor_hug, "model", lambda name: (name, checked(exact["exact_policy"]))),
          patch.object(anchor_hug, "ACTOR", ACTOR), patch.object(anchor_hug, "SELECTION", AUTHORITY),
          patch.object(anchor_hug.hug, "FROZEN", OVERLAY)):
        anchor_hug.launch(CANDIDATE, stage)
    if stage == "smoke":
        result = HUG / CANDIDATE / "smoke/complete.json"
        native = read(result)
        if (native["devices"], native["scenes"], native["controller"]) != (1, 1, "corrected_heading_v1"):
            raise ValueError("The actual single-case PPU closure did not use the correct protocol")
        unchanged(SMOKE, {"same_actor": bind(AUTHORITY), "real_native": bind(result), "full_command_condition": decision})


def report():
    if (HOME / "HUG-skipped.json").is_file():
        return
    actual = read(AUTHORITY)
    paired = pair_native(CANDIDATE, actual, (OLD_A, PULLBACK_A, NARROW_A, INCUMBENT_B, "expert", "anchor-bc-mean-pure-control"))
    unchanged(HOME / "HUG-accepted.json", {"actor_bound": bind(AUTHORITY), **paired})
    print(CANDIDATE, paired["actual_full_HUG"]["scores"]["hdscore"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "gate", "waymo", "smoke", "full", "report"))
    parser.add_argument("--node")
    opt = parser.parse_args()
    if opt.mode in ("smoke", "full"):
        with (HOME / "one-endpoint-A-actual-execution.lock").open("a") as token:
            fcntl.flock(token, fcntl.LOCK_EX | fcntl.LOCK_NB)
            launch(opt.mode, opt.node)
    elif opt.mode == "gate":
        print(gate(), flush=True)
    else:
        {"prepare": maintain, "waymo": waymo, "report": report}[opt.mode]()
