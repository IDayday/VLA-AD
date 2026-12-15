"""Read-only CPU audit of identical background-check poses in frozen action menus."""

from collections import Counter, defaultdict
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np

TASK = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TASK / "src"))
from qwen_cohort import digest, read
from world_bit_native import frozen_arrays, route_flags
from world_gap_shift_inputs import MANIFEST, load_cases
from world_gap_shift_scores import ego_state, localize
from world_motion_env_run import road, static_bank
from world_motion_physics_check import ENV, upstream
from world_native_query import public_route
from world_pair_physics import DT, rollout_ego

OUT = Path(__file__).resolve().parent
FIRST = TASK / "results/world-bit-transport"
CONFIRM = TASK / "results/world-bit-confirm"


def exact_key(row):
    return np.where(row == 0, 0, row).astype("<f8", copy=False).tobytes()


def native_replay(case, controls):
    # Execute only the exact arithmetic of upstream env.step in a fresh CPU namespace.
    focal = case["ego_states_prefix"][-1]
    box = focal["ego_box"]
    api = upstream()
    simulation = SimpleNamespace(vab=np.asarray([-box[1], box[0]], dtype=np.float64),
                                 vr=np.zeros(3, dtype=np.float64), velo=focal["ego_velo"],
                                 steer=case["steering"], dt=DT, kinematic=api.kinematic)
    simulation.vr[1] = -box[6]

    def pose():
        return [simulation.vab[1], -simulation.vab[0], -simulation.vr[1], simulation.velo, simulation.steer]

    rows = [pose()]
    for acc, steer in controls:
        api.transition(simulation, {"acc": float(acc), "steer_rate": float(steer)})
        rows.append(pose())
    return np.asarray(rows)


def counts_for(poses, names):
    keyed = [[exact_key(p) for p in a] for a in poses]
    sets = [set(keys) for keys in keyed]
    owners = defaultdict(set)
    for j, keys in enumerate(sets):
        for key in keys:
            owners[key].add(j)
    witnesses = []
    sub = []
    shared = []
    for a, keys in enumerate(sets):
        private = [i for i, key in enumerate(keyed[a]) if len(owners[key]) == 1]
        witnesses.append({"action": str(names[a]), "private_pose_steps": [i+1 for i in private],
                          "first_private_pose_xy_yaw": poses[a,private[0]].tolist() if private else None,
                          "distinct_poses_in_action": len(keys)})
        for j in range(a+1, len(sets)):
            q = sets[j]
            common = len(keys & q)
            if common:
                shared.append({"actions":[str(names[a]),str(names[j])],"identical_pose_count":common})
            if keys <= q or q <= keys:
                sub.append({"actions":[str(names[a]),str(names[j])],"relation":"equal" if keys==q else "first_subset" if keys<q else "second_subset"})
    return {"actions": len(names), "steps_per_action": poses.shape[1], "distinct_poses": len(owners),
            "shared_pose_nodes": sum(len(x)>1 for x in owners.values()), "shared_action_pairs": len(shared),
            "subset_or_equal_pairs": sub, "private_pose_witness": witnesses,
            "shared_pairs": shared, "actions_without_private_pose": [r['action'] for r in witnesses if not r['private_pose_steps']]}


def first_inputs(row, menu):
    return frozen_arrays(menu, row)


def confirm_inputs(row):
    path = CONFIRM / "inputs" / (row["id"]+".npz")
    if digest(path) != row["input_sha256"]:
        raise ValueError(f"Confirmation controls changed for {row['id']}")
    with np.load(path, allow_pickle=False) as s:
        return {name: s[name] for name in s.files}


def audit_one(row, arrays, case):
    raw = np.asarray([native_replay(case, u) for u in arrays["controls"]])
    ego = ego_state(case)
    numeric = np.asarray([rollout_ego(ego,u) for u in arrays["controls"]])
    if raw.shape != (len(arrays["names"]),17,5) or not np.array_equal(numeric[:,:,:2], arrays["ego_xy"]):
        raise ValueError(f"Packet or trajectory shape mismatch for {row['id']}")
    dr = float(np.max(np.abs(raw-numeric)))
    local_error = float(np.max(np.abs(np.asarray([localize(a,ego) for a in raw])-arrays["local_xy_yaw"])))
    if max(dr,local_error) > 1e-8:
        raise ValueError(f"Source transition differs from frozen path at {row['id']}")
    route_model = static_bank()[case["clear"]["scenario_id"]]
    camera_poses,_ = road(route_model["ground_parameters"])
    eligible, margins = route_flags(raw[:,:,:2], public_route(camera_poses))
    if not eligible.all():
        raise ValueError(f"Action can reach successful goal under the public route check for {row['id']}")
    y = counts_for(raw[:,1:,:3], arrays["names"])
    return {"id":row["id"],"group":row["group"],"source_packet_sha256":row.get("numeric_inputs_sha256",row.get("input_sha256")),
            "cpu_vs_bound_poses_max_abs":dr,"cpu_vs_local_archive_max_abs":local_error,"minimum_route_goal_margin_m":float(margins.min()),**y}


def main():
    first = read(FIRST / "binding.json")
    confirm = read(CONFIRM / "binding.json")
    if len(first["sample"]) != 12 or len(confirm["sample"]) != 8 or len({r['group'] for r in first["sample"]+confirm["sample"]})!=20:
        raise ValueError("The audit is defined for the original twelve and independent eight reconstructions")
    if first['native_manifest_sha256'] != digest(MANIFEST) or confirm['manifest_sha256'] != digest(MANIFEST):
        raise ValueError("The source case roster changed")
    cases = {c['id']:c for c in load_cases([r['id'] for r in first['sample']+confirm['sample']])}
    tabs = {}
    for menu,rows,get in [("12_mixed26",first["sample"],lambda r:first_inputs(r,"mixed26")),
                          ("12_qwen5",first["sample"],lambda r:first_inputs(r,"qwen5")),
                          ("8_confirm_qwen5",confirm["sample"],confirm_inputs)]:
        examples = [audit_one(row,get(row),cases[row["id"]]) for row in rows]
        values = {a: sum(r[a] for r in examples) for a in ("actions","distinct_poses","shared_pose_nodes","shared_action_pairs")}
        values.update({"scenes":len(rows),"subset_or_equal_action_pairs":sum(len(r['subset_or_equal_pairs']) for r in examples),
                       "actions_without_private_pose":sum(len(r['actions_without_private_pose']) for r in examples),
                       "min_private_pose_count":min(len(a['private_pose_steps']) for r in examples for a in r['private_pose_witness']),
                       "largest_cpu_vs_frozen_numeric_state_error":max(r['cpu_vs_bound_poses_max_abs'] for r in examples),
                       "smallest_route_goal_margin_m":min(r['minimum_route_goal_margin_m'] for r in examples)})
        tabs[menu] = {"summary":values,"rows":examples}
        print(menu,values,flush=True)
    result = {"status":"input_only_poses_no_native_outcome_reads","pose_key":"IEEE float64 (x,y,yaw) from source transition, signed zero unified, ticks 1..16 only",
              "source_sha256":{str(p):digest(p) for p in (MANIFEST,FIRST/'binding.json',CONFIRM/'binding.json',ENV)},"menus":tabs}
    (OUT/'audit.json').write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__ == '__main__':
    main()
