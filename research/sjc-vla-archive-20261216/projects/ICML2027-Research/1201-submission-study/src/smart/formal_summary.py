"""Summarize accepted SMART costs and action opportunities by complete recording."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from official import ROOT, sha256


def aggregate(result, protocol_path):
    protocol = json.loads(protocol_path.read_bytes())
    acceptance = json.loads((result / "ACCEPTED.json").read_bytes())
    if acceptance["protocol_sha256"] != sha256(protocol_path):
        raise ValueError("Formal result uses a different source lock")
    cases = json.loads((ROOT / protocol["dataset"]).read_bytes())["scenarios"]
    rows = []
    for key, digest in acceptance["sources_sha256"].items():
        path = result / "rows" / f"{key}.json"
        if sha256(path) != digest:
            raise ValueError(f"Changed formal case {path}")
        rows.append(json.loads(path.read_bytes()))
    if len(rows) != acceptance["draw_units"] or len({row["recording"] for row in rows}) != len(cases):
        raise ValueError("Incomplete complete-recording grid")
    summaries = {}
    for horizon in map(str, protocol["horizons_s"]):
        methods = protocol["strategy_order"]
        executions = {name: defaultdict(float) for name in methods}
        actual_n = Counter()
        stop = defaultdict(Counter)
        counts = Counter()
        for row in rows:
            trial = row["horizons"][horizon]["strategies"]
            cold = trial["consumed"]
            controls = [cold[name] for name in protocol["deployable_actions"] if name in cold]
            counts["complete_deployable"] += len(controls) == len(protocol["deployable_actions"])
            if len(controls) == len(protocol["deployable_actions"]):
                fixed, alternative = controls
                counts["idf_can_gain_qualification"] += not fixed["qualified"] and alternative["qualified"]
                counts["idf_can_avoid_collision"] += fixed["vehicle_contact"] and not alternative["vehicle_contact"]
                counts["idf_can_lose_qualification"] += fixed["qualified"] and not alternative["qualified"]
                counts["discordant_contact"] += fixed["vehicle_contact"] != alternative["vehicle_contact"]
                counts["any_colliding_deployable"] += any(r["vehicle_contact"] for r in controls)
            for name in methods:
                for info in trial[name].values():
                    seconds = info["outer_loop_s"]
                    executions[name][row["recording"]] += seconds
                    actual_n[name] += 1
                    stop[name][info["stop_reason"]] += 1
                    stop[name]["actual_model_calls"] += info["fresh_network_calls"]
        table = {}
        ordered = sorted({row["recording"] for row in rows})
        rng = np.random.default_rng(protocol["stats"]["seed"])
        idx = rng.integers(len(ordered), size=(protocol["stats"]["bootstrap_resamples"], len(ordered)))
        base = np.asarray([executions["key"][rec] for rec in ordered])
        for name in methods:
            measures = np.asarray([executions[name][rec] for rec in ordered])
            delta = measures - base
            table[name] = {"wall_sum_s": float(measures.sum()), "results": actual_n[name], "counts": dict(stop[name]),
                           "wall_ratio_to_effective_key": float(measures.sum() / base.sum()),
                           "paired_mean_delta_seconds_per_recording": float(delta.mean()),
                           "paired_mean_delta_95_ci_by_recording": np.quantile(delta[idx].mean(1), [.025, .975]).tolist()}
        summaries[horizon] = {"expected_actions_per_method": len(rows) * len(protocol["action_order"]),
                              "recording_draw_units": len(rows), "recordings": len(ordered),
                              "deployable_action_opportunity": counts, "methods": table}
    return {"source_sha256": acceptance["sources_sha256"], "protocol_sha256": sha256(protocol_path),
            "summary": summaries, "excluded_official_proposals": acceptance["missing_native_proposals"]}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("result", type=Path)
    cli.add_argument("--protocol", type=Path, default=ROOT / "env/smart-inputs/formal-density12-protocol-r2.json")
    args = cli.parse_args()
    data = aggregate(args.result, args.protocol)
    path = args.result / "summary.json"
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
