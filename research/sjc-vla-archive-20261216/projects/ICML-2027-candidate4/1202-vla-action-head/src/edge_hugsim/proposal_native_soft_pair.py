"""Publish the calibrated strict HUGSIM comparison as soon as its full arm is accepted."""

import json

import numpy as np

from contract import read, sha
from proposal_aggregate import METRICS, episode
from proposal_followup import FROZEN, REFERENCE, ROOT, write_once
from run import case_rows


def compare():
    arm = "native-soft-mix"
    reference = REFERENCE / "complete.json"
    base = read(reference)
    base_protocol_file = REFERENCE / "protocol.json"
    base_protocol = read(base_protocol_file)
    proof = read(FROZEN)
    if ((base["status"], base["scenarios"], base["reconstructions"], base["devices"], base["protocol_sha256"])
            != ("HUGSIM_STRICT_S0_PAIRED_NATIVE_COMPLETE", 436, 81, 16, sha(base_protocol_file))
            or proof["base_protocol_sha256"] != sha(base_protocol_file)):
        raise ValueError("The same complete expert and BC control protocol is required")
    folders = {"expert": REFERENCE, "bc": REFERENCE, "winner": ROOT / "winner", arm: ROOT / arm}
    receipts = {"expert_and_bc": sha(reference)}
    fields = ("population_sha256", "controller", "simulator_rate_hz", "planner_horizon_s", "planner_interval_s", "S0_seed",
              "native_g2_identity", "asset_audit")
    for name in ("winner", arm):
        root = folders[name]
        ready, plan = root / "rollouts-ready.json", root / "protocol.json"
        check, settings = read(ready), read(plan)
        if ((check["status"], check["scenes"], check["devices"], check["arms"], check["protocol_sha256"])
                != ("HUGSIM_PROPOSAL_FULL_ARM_ROLLOUT_ACCEPTED", 436, 16, {name: 436}, sha(plan))
                or settings["models"] != {name: proof["models"][name]}
                or any(settings[key] != base_protocol[key] for key in fields)):
            raise ValueError(f"Incomplete live matched rollout receipt for {name}")
        receipts[name] = sha(ready)
    cases = case_rows(base_protocol)
    data = {name: [] for name in folders}
    for case in cases:
        first = []
        for name, root in folders.items():
            observation, scores = episode(root, name, case)
            data[name].append(scores)
            first.append(observation)
        if any(row != first[0] for row in first[1:]):
            raise ValueError(f"Initial live observation differs for {case['scenario_id']}")
    data = {name: np.asarray(rows) for name, rows in data.items()}
    if any(not np.isfinite(rows).all() for rows in data.values()):
        raise ValueError("HUGSIM official scores contain invalid values")
    groups, ix = np.unique([case["reconstruction"] for case in cases], return_inverse=True)
    if len(groups) != 81:
        raise ValueError("Expected all 81 HUGSIM reconstructions")
    rng = np.random.default_rng(270995)
    draw = rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups)), size=10000)
    denominators = draw @ np.bincount(ix)
    pairs = {}
    for comparison in ("expert", "bc", "winner"):
        delta = data[arm] - data[comparison]
        sums = np.stack([np.bincount(ix, weights=column) for column in delta.T], axis=1)
        intervals = np.quantile(draw @ sums / denominators[:, None] * 100, [.025, .975], axis=0).T
        pairs[f"{arm}_minus_{comparison}"] = {name: {"delta_points": float(delta[:, i].mean() * 100),
                                                     "reconstruction_bootstrap95": intervals[i].tolist()}
                                             for i, name in enumerate(METRICS)}
    result = {"status": "HUGSIM_CALIBRATED_PROPOSAL_MATCHED_NATIVE_COMPLETE", "scenes": len(cases), "reconstructions": len(groups),
              "seed": base_protocol["S0_seed"], "controller": base_protocol["controller"], "draws": 10000,
              "bootstrap_seed": 270995, "policy_lock_sha256": sha(FROZEN), "official_receipt_sha256": receipts,
              "mean_points": {name: dict(zip(METRICS, (rows.mean(0) * 100).tolist(), strict=True)) for name, rows in data.items()},
              "paired": pairs}
    write_once(ROOT / "native-soft-mix-native-paired.json", result)
    return result


if __name__ == "__main__":
    print(json.dumps(compare(), sort_keys=True), flush=True)
