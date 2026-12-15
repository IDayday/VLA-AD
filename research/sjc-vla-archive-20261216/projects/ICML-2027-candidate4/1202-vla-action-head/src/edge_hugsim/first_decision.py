"""Compare the two scorers' first physical plans on paired, already completed HUGSIM runs."""

import csv
import hashlib
import io
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from proposal_aggregate import ROOT, REFERENCE, case_rows, read, sha


ARMS = ("winner", "native-soft-mix")


def first_decision(case):
    first_inputs, features, poses, applied = [], [], [], []
    for arm in ARMS:
        episode = ROOT / arm / "episodes" / arm / case["scenario_id"]
        proof = read(episode / "accepted.json")
        data = (episode / "EDGE_TRACE.json").read_bytes()
        if proof["scenario_id"] != case["scenario_id"] or hashlib.sha256(data).hexdigest() != proof["trace_sha256"]:
            raise ValueError(f"Changed rollout trace for {arm}, {case['scenario_id']}")
        trace = json.loads(data)
        step = trace["steps"][0]
        if {key: step[key] for key in proof["first"]} != proof["first"]:
            raise ValueError("Recorded observation does not match the accepted first input")
        first_inputs.append(proof["first"])
        features.append(step["first_features_sha256"])
        poses.append(np.asarray(step["native_plan"], dtype=np.float64))
        control = trace["applied"][0]
        applied.append(np.array([control["acc"], control["steer_rate"]]))
    if first_inputs[0] != first_inputs[1] or any(x.shape != (8, 3) for x in poses):
        raise ValueError("Initial observation or trajectory layout differs between the two policies")
    distances = np.linalg.norm(poses[0][:, :2] - poses[1][:, :2], axis=1)
    delta = np.abs(applied[0] - applied[1])
    return {"scenario": case["scenario_id"], "reconstruction": case["reconstruction"],
            "same_vlm_feature_bytes": int(features[0] == features[1]), "same_plan": int(np.array_equal(*poses)),
            "max_xy_m": float(distances.max()), "endpoint_xy_m": float(distances[-1]),
            "absolute_acceleration_difference": float(delta[0]), "absolute_steer_rate_difference": float(delta[1])}


def main():
    accepted = ROOT / "native-soft-mix-native-paired.json"
    receipt = read(accepted)
    roster = case_rows(read(REFERENCE / "protocol.json"))
    if (len(roster), receipt["scenes"], receipt["reconstructions"]) != (436, 436, 81):
        raise ValueError("Both complete official arms are required")
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(first_decision, roster))
    ids, group, counts = np.unique([r["reconstruction"] for r in rows], return_inverse=True, return_counts=True)
    if len(ids) != 81 or len({r["scenario"] for r in rows}) != 436:
        raise ValueError("Different HUGSIM reconstruction or scene roster")
    draw = np.random.default_rng(271079).multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=10000)
    changed = np.array([r["max_xy_m"] > .01 for r in rows])
    fractions = (draw @ np.bincount(group, weights=changed)) / (draw @ counts)
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    csv_path = ROOT / "first-decision-physical.csv"
    csv_path.write_text(out.getvalue())
    result = {"scope": "Exploratory, first live decision only, after frozen full rollouts, metres, no slot identities assumed",
              "arms": ARMS, "native_paired_receipt": sha(accepted), "rows_sha256": sha(csv_path), "scenes": len(rows),
              "identical_initial_cameras_history_and_ego_rows": len(rows), "identical_initial_vlm_features": sum(x["same_vlm_feature_bytes"] for x in rows),
              "identical_first_physical_trajectory": sum(x["same_plan"] for x in rows), "max_xy_more_than_one_cm": int(changed.sum()),
              "fraction_more_than_one_cm_cluster_ci95": np.quantile(fractions, [.025, .975]).tolist(),
              "equal_plans_with_acceleration_or_steer_rate_difference_above_point01": [x["scenario"] for x in rows if x["same_plan"] and
                   (x["absolute_acceleration_difference"] > .01 or x["absolute_steer_rate_difference"] > .01)],
              "median_max_xy_among_changed_m": float(np.median([r["max_xy_m"] for r in rows if r["max_xy_m"] > .01])) if changed.any() else None}
    (ROOT / "first-decision-physical.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
