"""Decompose the signed full HUG interpolation pair using native per-tick metrics."""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import anchor_hug
from anchor_explore import TASK, read, unchanged
from bc_expand import bind
import hug_native_quality as quality
from six_hard_closure import B, HARD, LOCK, ROOT

EXISTING = TASK / "runtime/edge-target-explore/ensemble-hug-exploratory-full/ensemble-native-quality-new-arm-episodes.json"


def report():
    accepted = ROOT / "first-full-paired.json"
    base = read(accepted)
    plan = read(LOCK)
    roster = read(TASK / plan["full_roster"]["path"])
    selected = anchor_hug.roster()
    keep = {i["reconstruction"] for i in selected}
    subset = defaultdict(list)
    for row in roster:
        t = row["scenario_id"]
        subset["full"].append(t)
        subset[row["dataset"]].append(t)
        if row["reconstruction"] not in keep:
            subset["independent_of_32_reconstructions"].append(t)
    keys = subset["full"]
    if len(keys) != 436 or len(keep) != 32 or set(keys) != set(read(EXISTING)):
        raise ValueError("Different selection roster or earlier B quality record")
    episodes = {B:read(EXISTING),HARD:{}}
    with ThreadPoolExecutor(max_workers=9) as workers:
        for _,token,data in workers.map(quality.actual, ((HARD,t) for t in keys)):
            episodes[HARD][token] = data
    all_effects = {HARD:{}}
    max_error = 0.
    membership = ("first","seed","session_seed","scenario","controller","reconstruction")
    for t in keys:
        a,b = [episodes[k][t] for k in (B,HARD)]
        if any(a["identity"][k] != b["identity"][k] for k in membership):
            raise ValueError("Different causal initial state or seed")
        all_effects[HARD][t], residual = quality.differences(a,b)
        max_error = max(max_error,*residual)
    with patch.multiple(quality, MAIN=B, CONTROLS=(HARD,)):
        matches = {n:quality.split_summary(ids,episodes,all_effects) for n,ids in subset.items()}
    for split,v in matches.items():
        expected = base["matched"][split]["B_minus_hard"]
        exact = v["B_minus"][HARD]["HD"]
        if abs(expected["difference"]-exact["delta"]) > quality.TOLERANCE:
            raise ValueError("The signed per-reconstruction HD is not recovered")
    unchanged(ROOT/"hard-quality-episodes.json",episodes[HARD])
    tick_checks={name:max(case["errors"][name] for arm in episodes.values() for case in arm.values())
                 for name in episodes[B][keys[0]]["errors"]}
    unchanged(ROOT/"first-full-quality.json",{
        "accepted_direct_pair": bind(accepted), "native_original_B_episodes": bind(EXISTING),
        "native_six_hard_episodes": bind(ROOT/"hard-quality-episodes.json"), "per_group": matches,
        "max_tick_formula_errors": tick_checks, "maximum_episode_share_reconstruction_error": max_error,
        "native_measurement_arithmetic_after_execution_only": True,
    })
    print(matches["full"]["B_minus"], flush=True)


if __name__ == "__main__":
    report()
