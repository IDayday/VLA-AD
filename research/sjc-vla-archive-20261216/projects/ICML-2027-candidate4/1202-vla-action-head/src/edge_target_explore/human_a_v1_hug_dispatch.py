"""Run at most one additional A HUGSIM replay after the paired formal closure checks."""

import argparse
from pathlib import Path
import socket
import subprocess
from unittest.mock import patch

import numpy as np
import torch

import anchor_hug
from anchor_explore import read, unchanged
from bc_expand import bind
from hug_pairs import METRICS
from hug_transfer_decomposition import IDENTITY, summarize
from human_a_v1_hug_only import HOME, PACKAGE, PROGRAM, TASK, checkpoint, float_bits, load_policy
from human_v2_reactive_hug_pair import HUG_ROOT, obtain
from navhard_selector_actor import checked

OLD_A = "human-six-e10-a00"
INCUMBENT_B = "proposal-ensemble-se2-mean"
BOUNDED_B = "human-v2-e40-r25"
HARD_B = "human-v2-e40-a00"
ENDPOINT_B = "human-v2-e40-endpoint-fixed"
HARD = TASK / "runtime/edge-target-explore/human-v2-reactive-transfer"
BOUNDED = TASK / "runtime/edge-target-explore/human-b-bounded-interpolation"
ENDPOINT = TASK / "runtime/edge-target-explore/human-b-endpoint-control"
NAVSAFE = TASK / "runtime/edge-external/navsafe"
NODE = "dlc1y655hnd6ohva"


def native_hug(name):
    path = HUG_ROOT / name / "full/complete.json"
    data = read(path)
    if (data["arm"], data["controller"], data["scenes"], data["reconstructions"], data["devices"]) != (
            name, "corrected_heading_v1", 436, 81, 16):
        raise ValueError("A dispatch requires the actual complete corrected-heading native HUG result")
    return {"HD": data["scores"]["hdscore"], "native": bind(path)}


def native_navsafe(path, arm):
    data = read(path)
    score = data.get("aggregate", {}).get(arm) if "aggregate" in data else data
    if data["scenes"] != 280 or data["main"] != arm or score["scored"] != 280:
        raise ValueError("Only a complete native 280-episode A or B acceptance can skip new A HUG")
    return {"DS": score["DS"], "native": bind(path)}


def closure_gate():
    hard_offer = HARD / "selection.json"
    original = read(hard_offer)["exact_roles"][HARD_B]
    bounds_path = BOUNDED / "accepted.json"
    limits = read(bounds_path)
    derived = limits["all_signed_native"][BOUNDED_B]
    if not original["B_dual_eligible"] or (original["v2"] < 92 or original["NavHard"] < 45):
        raise ValueError("HUG hard B no longer matches its exact native ePDMS qualification")
    if (limits["first_HUG_only_if_hard_below_0_45"] != BOUNDED_B or derived["v2"]["value"] < 92
            or derived["navhard"]["value"] < 45):
        raise ValueError("HUG bounded B no longer matches its exact native ePDMS qualification")
    hug = {HARD_B: native_hug(HARD_B)}
    route = BOUNDED / "HUG-conditional-dispatch.json"
    fixed = read(route)
    if fixed["actual_hard_HD"] != hug[HARD_B]["HD"] or fixed["eligible_actor"] != BOUNDED_B:
        raise ValueError("The existing conditional B order changed")
    if fixed["action"] == "run_one_complete_436":
        if (HUG_ROOT / BOUNDED_B / "full/complete.json").is_file():
            hug[BOUNDED_B] = native_hug(BOUNDED_B)
            final_binding = BOUNDED / "HUG-bounded-complete.json"
            if final_binding.is_file():
                completed = read(final_binding)
                if completed["actual_same_actor"] != BOUNDED_B or completed["native"] != hug[BOUNDED_B]["native"]:
                    raise ValueError("Conditional B did not produce its own expected formal HUG")
    elif fixed["action"] != "not_run_by_preregistration_hard_met_HD" or hug[HARD_B]["HD"] < .45:
        raise ValueError("The sole bounded B job neither completed nor met its explicit skip condition")
    native_b = {HARD_B: bind(hard_offer), BOUNDED_B: bind(bounds_path)}
    if (HUG_ROOT / ENDPOINT_B / "full/complete.json").is_file():
        endpoint = ENDPOINT / "accepted.json"
        native = read(endpoint)["fully_observed_native_metrics"][ENDPOINT_B]
        if native["v2"]["value"] < 92 or native["navhard"]["value"] < 45:
            raise ValueError("Endpoint B is missing its exact native eligibility")
        native_b[ENDPOINT_B] = bind(endpoint)
        hug[ENDPOINT_B] = native_hug(ENDPOINT_B)
    already = next((name for name, datum in hug.items() if datum["HD"] >= .45), None)
    signatures = {"native_B_NAV": native_b, "actual_qualified_B_HUG": hug, "B_conditional_history": bind(route)}
    if already:
        return {"action": "skip_native_qualified_B_reached_HUG", "actor": already, **signatures}
    final_navsafe = {OLD_A: NAVSAFE / "human-final-a/matched-full/complete.json",
                     INCUMBENT_B: NAVSAFE / "ensemble-final-b/matched-full-with-single/complete.json"}
    navsafe = {arm: native_navsafe(path, arm) for arm, path in final_navsafe.items() if path.is_file()}
    already = next((name for name, datum in navsafe.items() if datum["DS"] >= 70), None)
    return {"action": "skip_frozen_role_reached_NavSafe" if already else "eligible_for_one_A_HUG",
            "actor": already, "actual_frozen_A_B_NavSafe": navsafe, **signatures}


def nomination():
    config = HOME / "v1-accepted.json"
    score = read(config)
    name = score["name"]
    if not name or score["NAVTEST_v1"][name]["value"] < 94:
        raise ValueError("A HUG requires one unchanged full native v1-qualified actor")
    actor = score["full_nomination"]
    proof = {"full_nomination": actor, "v1_admission": bind(config), "exact_policy": score["candidate_checkpoint"],
             "actor": bind(PROGRAM), "v1_reference_pose_file": score["forecasts"][name]}
    unchanged(HOME / "provisional-hug-authority.json", proof)
    return name, proof


def model(actor):
    name, proof = nomination()
    if actor != proof["full_nomination"]:
        raise ValueError("Unexpected A HUG actor")
    return actor, checked(proof["exact_policy"])


def parity(proof):
    torch.set_num_threads(1)
    predict = load_policy(checked(proof["exact_policy"]))
    target = read(checked(proof["v1_reference_pose_file"]))
    fixture = PACKAGE.parent / "edge-g2-94-92/example-features.npz"
    with np.load(fixture, allow_pickle=False) as data:
        z, q, h = (torch.from_numpy(data[key]) for key in ("z", "query", "aux"))
        for i, token in enumerate(data["tokens"].tolist()):
            output = predict(z[i:i+1], q[i:i+1], h[i:i+1]).numpy()[0]
            if not np.array_equal(float_bits(output), float_bits(target[token])):
                raise ValueError("On the real feature fixture, online A is different from native v1 issued poses")
    p = HOME / "hug-proofs" / (proof["full_nomination"] + ".json")
    unchanged(p, {"checkpoint": proof["exact_policy"]["sha256"], "actor": proof["actor"]["sha256"],
                  "real_frames": len(z), "same_output_bitwise": True, "source": bind(fixture)})


def launch(stage):
    _, proof = nomination()
    arm = proof["full_nomination"]
    parity(proof)
    authority = HOME / "provisional-hug-authority.json"
    if stage == "full":
        if not socket.gethostname().startswith(NODE + "-"):
            raise ValueError("A HUG must run on the independent 1y slot after its NavSafe segment")
        gate = closure_gate()
        unchanged(HOME / "HUG-conditional-dispatch.json", {**gate, "v1_nomination": bind(authority), "node": NODE})
        if gate["action"] != "eligible_for_one_A_HUG":
            print(gate, flush=True)
            return
        ready = read(HOME / "true-dsw-ready.json")
        native = HUG_ROOT / arm / "smoke/complete.json"
        if ready["native_engineering"] != bind(native) or ready["provisional_authority"] != bind(authority):
            raise ValueError("Real one-card engineering must use the exact A and control protocol")
    with (patch.object(anchor_hug, "ROOT", HOME), patch.object(anchor_hug, "model", model),
          patch.object(anchor_hug, "ACTOR", PROGRAM), patch.object(anchor_hug, "SELECTION", authority)):
        anchor_hug.launch(arm, stage)
    if stage == "smoke":
        official = HUG_ROOT / arm / "smoke/complete.json"
        row = read(official)
        if (row["scenes"], row["devices"], row["controller"]) != (1, 1, "corrected_heading_v1"):
            raise ValueError("True DSW should contain one native real rollout")
        unchanged(HOME / "true-dsw-ready.json", {"native_engineering": bind(official),
                  "provisional_authority": bind(authority)})


def pair_native(arm, proof, references):
    raw, evidence = obtain(HUG_ROOT, arm)
    head = evidence["online_head"]
    if (head["weights_sha256"] != proof["exact_policy"]["sha256"] or head["plugin_sha256"] != proof["actor"]["sha256"]):
        raise ValueError("The real formal HUG and qualification use different actors")
    checked(proof["exact_policy"])
    checked(proof["actor"])
    keys = sorted(raw)
    frozen = [tuple(raw[key][field] for field in IDENTITY) for key in keys]
    groups = np.array([row[-1] for row in frozen])
    datasets = np.array([group.partition("/")[0] for group in groups])
    partitions = {label: datasets == label for label in np.unique(datasets)}
    partitions["all"] = np.ones(len(keys), dtype=bool)
    observed = np.array([[raw[key]["metrics"][metric] for metric in METRICS] for key in keys])
    pairs = {}
    for other in references:
        base, signature = obtain(HUG_ROOT, other)
        if set(base) != set(keys) or frozen != [tuple(base[key][field] for field in IDENTITY) for key in keys]:
            raise ValueError("Closed-loop paired cases do not share true initial inputs and control settings")
        target = np.array([[base[key]["metrics"][metric] for metric in METRICS] for key in keys])
        delta = observed[:, 0] - target[:, 0]
        route = (observed[:, 1] - target[:, 1]) * (observed[:, -1] + target[:, -1]) / 2
        quality = (observed[:, -1] - target[:, -1]) * (observed[:, 1] + target[:, 1]) / 2
        if not np.allclose(delta, route + quality, atol=4e-7, rtol=0):
            raise ValueError("HUG HD contribution identity did not close")
        rows = np.column_stack((delta, quality, route))
        pairs[other] = {"native": signature, "strata": {label: summarize(rows[keep], groups[keep], np.random.default_rng(271160))
                        for label, keep in partitions.items()},
                        "same_ordered_16_UUIDs": evidence["ordered_16_devices"] == signature["ordered_16_devices"]}
    return {"actual_full_HUG": evidence, "same_scenes_seeds_initial_camera_and_state": True,
            "scenes": len(keys), "reconstructions": len(set(groups)), "pairs": pairs}


def pair_complete():
    _, proof = nomination()
    outcome = pair_native(proof["full_nomination"], proof, (OLD_A, INCUMBENT_B, "expert", "anchor-bc-mean-pure-control"))
    unchanged(HOME / "HUG-accepted.json", {"A_v1_authority": bind(HOME / "provisional-hug-authority.json"), **outcome})


def pair_bounded():
    from human_bounded_interpolation import ACTOR, ARMS

    dispatch = BOUNDED / "HUG-conditional-dispatch.json"
    native_pair_summary = BOUNDED / "HUG-bounded-paired.json"
    bounds = read(dispatch)
    if bounds["action"] == "not_run_by_preregistration_hard_met_HD":
        unchanged(native_pair_summary, {"not_run": True, "dispatch": bind(dispatch)})
        return
    full = BOUNDED / "HUG-bounded-complete.json"
    qual = BOUNDED / "accepted.json"
    stamp = read(full)
    bounded = read(qual)
    if (stamp["actual_same_actor"] != BOUNDED_B or stamp["native"] != native_hug(BOUNDED_B)["native"]
            or stamp["preregistered_liability"] != bind(dispatch) or BOUNDED_B not in ARMS
            or bounded["first_HUG_only_if_hard_below_0_45"] != BOUNDED_B):
        raise ValueError("HUG pair must use the exact prespecified eligible bounded B")
    weights = BOUNDED / "policies" / (BOUNDED_B + ".json")
    outcome = pair_native(BOUNDED_B, {"exact_policy": bind(weights), "actor": bind(ACTOR)},
                          (HARD_B, INCUMBENT_B, "expert", "anchor-bc-mean-pure-control"))
    unchanged(native_pair_summary, {"exact_B_native_eligibility": bind(qual), "bounded_same_actor": bind(full),
                                   "conditional_dispatch": bind(dispatch), **outcome})
    print(BOUNDED_B, outcome["actual_full_HUG"]["scores"]["hdscore"], flush=True)


def waymo():
    _, proof = nomination()
    arm = proof["full_nomination"]
    completed = HOME / "HUG-accepted.json"
    closed = read(completed)["actual_full_HUG"]
    if closed["online_head"]["weights_sha256"] != proof["exact_policy"]["sha256"]:
        raise ValueError("Waymo must use the same actor that entered v1 and full HUG")
    weight = checked(proof["exact_policy"])
    signed = HOME / "provisional-hug-authority.json"
    start = ["--weights", str(weight), "--program", str(PROGRAM), "--proof", str(signed),
             "--weight-sha", proof["exact_policy"]["sha256"]]
    for phase, args in (("freeze", start), ("infer", []), ("score", [])):
        subprocess.run(["bash", "src/edge_waymo/run_extension.sh", phase, arm, *args], cwd=TASK, check=True)
    accepted = TASK / "runtime/edge-waymo/extensions/heads" / arm / "dlc/accepted.json"
    actual = read(accepted)
    expert = TASK / "runtime/edge-external/proposal-ensemble-exact-cpu/WOD/expert-identity-corrected.json"
    control = read(expert)
    signed_frames = read(Path(actual["predictions"]["path"]))["paired_feature_manifest"]
    if signed_frames != control["whole_signed_input"]:
        raise ValueError("Waymo A and the original native G2 control must use identical evaluated frames")
    summary = {}
    for label, frames in (("paired", 479), ("complete_history_only", 478)):
        row = actual["results"][label]
        expected = control["official_results"][label]["comparators"]["native_G2_single_sample_shared_4_to_5"]["RFS"]
        difference = row["paired_deltas"]["expert"]
        if (row["count"] != frames or row["spotlight_rfs"] is not None
                or abs(row["rfs_overall"] - expected - difference["extension_minus_comparator"]) > 1e-8):
            raise ValueError("Use the official full validation frames and the exact shared 4-to-5-second expert control")
        summary[label] = {"frames": frames, "RFS": row["rfs_overall"], "Spotlight": None,
                          "native_G2_shared_horizon_RFS": expected, "A_minus_native_G2_shared_horizon": difference}
    unchanged(HOME / "waymo-accepted.json", {"actual_A": arm, "v1_and_HUG_exact_actor": bind(signed), "complete_HUG": bind(completed),
              "official_Waymo": bind(accepted), "corrected_native_G2_identity": bind(expert), "subsets": summary})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("gate", "smoke", "full", "report", "bounded-pair", "waymo"))
    action = parser.parse_args().action
    if action == "gate":
        print(closure_gate(), flush=True)
    elif action == "report":
        pair_complete()
    elif action == "bounded-pair":
        pair_bounded()
    elif action == "waymo":
        waymo()
    else:
        launch(action)
