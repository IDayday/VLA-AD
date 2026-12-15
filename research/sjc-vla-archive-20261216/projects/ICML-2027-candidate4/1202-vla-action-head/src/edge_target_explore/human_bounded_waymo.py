"""Official Waymo validation for the bounded candidate and common-forward A/B parity."""

from pathlib import Path
import subprocess

import numpy as np
import torch

from anchor_explore import TASK, digest, read, unchanged
from bc_expand import bind
from human_bounded_actor import BoundedForward, Readout
from human_bounded_hug import qualified_actor
from human_bounded_interpolation import ACTOR, HOME, LOCK, PACKAGE

EXPERT_IDENTITY = TASK / "runtime/edge-external/proposal-ensemble-exact-cpu/WOD/expert-identity-corrected.json"


def signed_read(receipt):
    path = Path(receipt["path"])
    if not path.is_absolute():
        path = TASK / path
    if digest(path) != receipt["sha256"]:
        raise ValueError("Changed signed Waymo or deployment artifact")
    return read(path)


def parity(native, program, firm):
    before = read(PACKAGE / "evidence.json")
    original = {"A": before["A"]["WOD"]["native"], "B": before["B"]["actual_reused_historical_native"]["WOD"]["receipt"]}
    signed = {k: signed_read(v)["predictions"] for k,v in original.items()}
    signed["bounded"] = native["predictions"]
    bank = {k: signed_read(v) for k,v in signed.items()}
    feature = bank["bounded"]["paired_feature_manifest"]
    obs = signed_read(feature)["frames"]
    if len(obs) != 479 or any(x["paired_feature_manifest"] != feature or set(x["trajectories"]) != set(obs) for x in bank.values()):
        raise ValueError("The same 479 physical observations were not scored under all three rules")
    frozen = read(LOCK)
    old = frozen["original_release_readouts"]
    rules = tuple(Readout(tuple(old[k]["score_columns"]),old[k]["epsilon"],old[k]["alpha"]) for k in original)
    with torch.inference_mode():
        torch.set_num_threads(1)
        model = BoundedForward(frozen["numeric_assets"])
        bound_distance = []
        for token, row in obs.items():
            p = Path(row["feature"]["path"])
            if digest(p) != row["feature"]["sha256"]:
                raise ValueError("Real G2 feature bytes changed")
            with np.load(p,allow_pickle=False) as f:
                inp = tuple(torch.from_numpy(f[k])[None] for k in ("z","query","aux"))
            stock, physical, _ = model.bank(*inp,fixed=rules,caps=(firm,))
            for role, value in zip(("A","B","bounded"),(*stock[1:],physical[firm]),strict=True):
                expected = np.asarray(bank[role]["trajectories"][token],dtype=np.float32)
                if not np.array_equal(value.numpy()[0].view(np.uint32),expected.view(np.uint32)):
                    raise ValueError("The shared function did not reproduce all frozen real Waymo A/B/candidate commands")
            bound_distance.append(float(np.linalg.norm(physical[firm].numpy()[0,:,:2]-stock[0].numpy()[0,:,:2],axis=-1).max()))
    return {"same_three_output_identities": signed, "same_features_manifest": feature, "all_each_bitwise": 479,
            "bounded_max_measured_motion_vs_hard_m": max(bound_distance), "same_online_actor": bind(program)}


def main():
    current = qualified_actor()
    if current is None:
        raise ValueError("No preordered bounded B passed the exact dual native gate")
    arm, proof = current
    entry = read(proof)
    weight = TASK / entry["numeric_actor"]["path"]
    freeze = ["--weights",str(weight),"--program",str(ACTOR),"--proof",str(proof),"--weight-sha",digest(weight)]
    for phase, args in (("freeze",freeze),("infer",[]),("score",[])):
        subprocess.run(["bash","src/edge_waymo/run_extension.sh",phase,arm,*args],cwd=TASK,check=True)
    native = TASK / "runtime/edge-waymo/extensions/heads" / arm / "dlc/accepted.json"
    output = read(native)
    expert = read(EXPERT_IDENTITY)
    rho = read(weight)["readout"]["rho"]
    match = parity(output,ACTOR,rho)
    intervals = {}
    for population,count in (("paired",479),("complete_history_only",478)):
        r = output["results"][population]
        expert_value = expert["official_results"][population]["comparators"]["native_G2_single_sample_shared_4_to_5"]["RFS"]
        drop = r["paired_deltas"]["expert"]
        if (r["count"] != count or r["spotlight_rfs"] is not None
                or abs(r["rfs_overall"]-expert_value-drop["extension_minus_comparator"])>1e-8):
            raise ValueError("The official Waymo benchmark did not preserve the corrected exact original G2 horizon")
        intervals[population] = {"RFS":r["rfs_overall"],"frames":count,"Spotlight":None,
                                  "relative_to_exact_native_G2_same_4_to_5_second_horizon":drop,"native_G2_RFS":expert_value}
    unchanged(HOME/"waymo-accepted.json",{"actor":arm,"provisional_B":True,"native":bind(native),
              "source_dual_native_qualification":bind(proof),"corrected_native_G2":bind(EXPERT_IDENTITY),
              "official_4_to_5_s":intervals,"shared_forward_all_479_command_parity":match})
    print(arm,intervals,flush=True)


if __name__ == "__main__":
    main()
