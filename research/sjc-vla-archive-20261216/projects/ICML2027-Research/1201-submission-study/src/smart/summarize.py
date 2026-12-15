"""Recompute first-block reuse, timing and contact evidence from real SMART rollout receipts."""

import argparse
import json
from pathlib import Path

from official import ROOT, sha256


def safe_block(arm, block):
    begin, end = block * 5 + 1, (block + 1) * 5
    return not any(begin <= tick <= end for hits in arm["hits"].values() for tick, _ in hits)


def aggregate(directories):
    pairs = []
    media_receipts = {}
    for directory in directories:
        binding = json.loads((directory / "binding.json").read_bytes())
        done = json.loads((directory / "ACCEPTED.json").read_bytes())
        assert len(done["paired_results"]) == done["cases"] == len(binding["sources"])
        for record in done["paired_results"]:
            result_path = directory / f"{record['token']}.json"
            full = json.loads(result_path.read_bytes())
            record_key = {key: value for key, value in record.items() if key != "arms"}
            full_key = {key: value for key, value in full.items() if key != "arms"}
            if record_key != full_key:
                raise ValueError(f"Per-scene rows differ from coverage receipt {result_path}")
            left, right = binding["actions"]
            arms = full["arms"]
            a, b, cached = arms[left], arms[right], arms[f"{right}_shared_first"]
            if len(a["trace"]) != len(b["trace"]) or len(a["trace"]) != a["steps"] + 1:
                raise ValueError(f"Inconsistent traces for {record['token']}")
            check = record["common_randomness_block_comparison"]
            post = [r for r in check if r["block"] > 0]
            token_change = [r["block"] for r in post if not r["same_token_id"]]
            same_event_after_token_change = sum(safe_block(a, block) == safe_block(b, block)
                                                for block in token_change)
            changed_pose_steps = sum(k["ego"] != l["ego"] for k, l in zip(a["trace"], b["trace"], strict=True))
            one = arms.get(f"{right}_one_token")
            effective = arms.get(f"{right}_shared_effective")
            timing = {"cold_ego_a": a["seconds"], "cold_ego_b": b["seconds"], "first_block_cache_b": cached["seconds"],
                      "one_token_b": one["seconds"] if one else None}
            pair = {"token": record["token"], "recording": record["recording"], "source_sha256": sha256(result_path),
                    "simulated_seconds": binding["seconds"], "actions": [left, right],
                    "physical_steps": a["steps"], "full_frame_ego_pose_changes": changed_pose_steps,
                    "same_first": record["verified_identical_first_features_and_predictions"],
                    "identical_cache": cached["history_sha256"] == b["history_sha256"],
                    "identical_one_token": one["history_sha256"] == b["history_sha256"] if one else None,
                    "outer_loop_seconds": timing, "initial_dyn_vehicle_tracks": a["number_of_vehicle_tracks"],
                    "full_b_feature_seconds": b["time_in_features_s"], "full_b_network_seconds": b["time_in_smart_blocks_s"],
                    "one_token_b_network_seconds": one["time_in_smart_blocks_s"] if one else None,
                    "execution_device": binding.get("rollout_model_device", binding["device"]),
                    "optimized_base": binding.get("fast_base", False),
                    "actual_effective_key_cache": ({
                        "same_execution_trace": effective["history_sha256"] == b["history_sha256"],
                        "fresh_compute_calls_a_plus_b": [a["fresh_model_calls"] + b["fresh_model_calls"],
                                                        a["fresh_model_calls"] + effective["fresh_model_calls"]],
                        "hit_blocks": [r["block"] for r in effective["blocks"] if r["reused_effective_input"]],
                        "target_arm_seconds_uncached_and_cached": [b["seconds"], effective["seconds"]],
                        "target_arm_features_uncached_and_cached": [b["fresh_feature_calls"], effective["fresh_feature_calls"]],
                    } if effective else None),
                    "calls_cold_vs_simple_cache": [a["fresh_model_calls"] + b["fresh_model_calls"],
                        a["fresh_model_calls"] + cached["fresh_model_calls"]],
                    "post_initial_blocks": len(post), "post_initial_equal_effective_inputs": sum(
                        r["same_effective_input"] for r in post),
                    "post_initial_equal_raw_features": sum(r["same_feature"] for r in post),
                    "post_initial_equal_token_ids": sum(r["same_token_id"] for r in post),
                    "post_initial_changed_tokens_and_same_collision": same_event_after_token_change,
                    "post_initial_changed_tokens": len(token_change), "actor_traffic_delta": full["same_draw_changes"],
                    "collision_same": bool(not any(a["hits"].values())) == bool(not any(b["hits"].values())),
                    "final_qualification": [a["binary_vehicle_safe_and_progress"], b["binary_vehicle_safe_and_progress"]]}
            if a["raw_camera_bytes"] is not None:
                media_receipts[record["token"]] = {"image_hashes": a["raw_camera_bytes"],
                    "history_pose_hash": a["raw_camera_pose_sha256"], "model_input_hash": a["qwen_processed_input_sha256"]}
            pairs.append(pair)
    metric_keys = ("post_initial_blocks", "post_initial_equal_effective_inputs", "post_initial_equal_raw_features",
                   "post_initial_equal_token_ids", "post_initial_changed_tokens_and_same_collision", "post_initial_changed_tokens")
    return {"pairs": pairs, "total_pairs": len(pairs), "camera_inputs_bound": media_receipts,
            "unique_real_recordings": len({p["recording"] for p in pairs}),
            "total": {name: sum(p[name] for p in pairs) for name in metric_keys}}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--runs", type=Path, nargs="+", required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    if (ROOT / "results/smart") not in args.output.resolve().parents:
        cli.error("Output must stay within results/smart")
    result = aggregate(args.runs)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"total_pairs": result["total_pairs"], **result["total"]}, indent=2))
