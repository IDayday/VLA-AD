"""Pair the live full-A proposal HUGSIM rollouts with the original matched controls."""

import argparse
import json

import numpy as np

from contract import read, sha
from proposal_followup import ARM_METHOD, FROZEN, REFERENCE, ROOT, write_once
from run import case_rows


METRICS = ("hdscore", "pdms", "nc", "dac", "ttc", "c", "rc")


def episode(root, arm, case):
    name = case["scenario_id"]
    folder = root / "episodes" / arm / name
    receipt = read(folder / "accepted.json")
    official = folder / "COMPLETE.json"
    if (receipt["status"], receipt["scenario_id"], receipt["official_receipt_sha256"]) != (
            "ACCEPTED_STRICT_HUGSIM_EPISODE", name, sha(official)):
        raise ValueError(f"Changed live HUGSIM evidence at {folder}")
    scored = read(official)
    if scored["scenario_id"] != name or scored["seed"] != case["seed"]:
        raise ValueError(f"Wrong strict scenario or seed at {folder}")
    return receipt["first"], [scored["raw_official_scores"][metric] for metric in METRICS]


def compare(stage):
    base = read(REFERENCE / "complete.json")
    base_protocol = REFERENCE / "protocol.json"
    primary = read(FROZEN)
    if (base["status"], base["scenarios"], base["reconstructions"], base["devices"], base["protocol_sha256"]) != (
            "HUGSIM_STRICT_S0_PAIRED_NATIVE_COMPLETE", 436, 81, 16, sha(base_protocol)):
        raise ValueError("The reused expert and BC must have the full strict simulation acceptance")
    base_protocol_data = read(base_protocol)
    if primary["base_protocol_sha256"] != sha(base_protocol):
        raise ValueError("HUGSIM baseline observations were frozen before proposal rollout")
    cases = case_rows(base_protocol_data)
    learned = ("winner",) if stage == "winner" else tuple(ARM_METHOD)
    roots = {"expert": REFERENCE, "bc": REFERENCE}
    digests = {"baseline": sha(REFERENCE / "complete.json")}
    contract_fields = ("population_sha256", "controller", "simulator_rate_hz", "planner_horizon_s", "planner_interval_s", "S0_seed",
                       "native_g2_identity", "asset_audit")
    for arm in learned:
        root = ROOT / arm
        ready = root / "rollouts-ready.json"
        receipt = read(ready)
        manifest = root / "protocol.json"
        protocol = read(manifest)
        if (receipt["status"], receipt["devices"], receipt["arms"], receipt["protocol_sha256"]) != (
                "HUGSIM_PROPOSAL_FULL_ARM_ROLLOUT_ACCEPTED", 16, {arm: 436}, sha(manifest)):
            raise ValueError(f"Missing physical 16-card HUGSIM acceptance for {arm}")
        if (protocol["models"] != {arm: primary["models"][arm]}
                or any(protocol[key] != base_protocol_data[key] for key in contract_fields)):
            raise ValueError(f"Live HUGSIM settings for {arm} differ from the matched controls")
        digests[arm] = sha(ready)
        roots[arm] = root
    values = {name: [] for name in roots}
    for case in cases:
        observations = []
        for name, root in roots.items():
            first, scores = episode(root, name, case)
            observations.append(first)
            values[name].append(scores)
        if any(x != observations[0] for x in observations[1:]):
            raise ValueError(f"Paired initial live observation differs across policies: {case['scenario_id']}")
    data = {arm: np.asarray(rows) for arm, rows in values.items()}
    if any(not np.isfinite(rows).all() for rows in data.values()):
        raise ValueError("HUGSIM native scores contain an invalid number")
    unique, group = np.unique([case["reconstruction"] for case in cases], return_inverse=True)
    draws = np.random.default_rng(270995).multinomial(len(unique), np.full(len(unique), 1 / len(unique)), size=10000)
    count = draws @ np.bincount(group)
    pairs = [(arm, base) for arm in learned for base in ("expert", "bc")]
    if stage == "all":
        pairs += [("native-soft-mix", "winner"), ("native-soft-mix", "teacher-native-soft-mix")]
    comparisons = {}
    for candidate, reference in pairs:
        delta = data[candidate] - data[reference]
        sums = np.stack([np.bincount(group, weights=column) for column in delta.T], axis=1)
        intervals = np.quantile(draws @ sums * 100 / count[:, None], [0.025, 0.975], axis=0).T
        comparisons[f"{candidate}_minus_{reference}"] = dict(zip(METRICS, [
            {"delta_points": float(delta[:, i].mean() * 100), "reconstruction_bootstrap95": intervals[i].tolist()}
            for i in range(len(METRICS))], strict=True))
    result = {"status": "HUGSIM_FROZEN_PROPOSAL_MATCHED_NATIVE_COMPLETE", "stage": stage, "scenes": len(cases),
              "reconstructions": len(unique), "controller": base_protocol_data["controller"], "seed": base_protocol_data["S0_seed"],
              "frozen_policy_sha256": sha(FROZEN), "receipt_sha256": digests,
              "mean_points": {arm: dict(zip(METRICS, (rows.mean(axis=0) * 100).tolist(), strict=True))
                              for arm, rows in data.items()}, "paired": comparisons}
    write_once(ROOT / f"{stage}-native-paired.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("winner", "all"))
    print(json.dumps(compare(parser.parse_args().stage), sort_keys=True), flush=True)
