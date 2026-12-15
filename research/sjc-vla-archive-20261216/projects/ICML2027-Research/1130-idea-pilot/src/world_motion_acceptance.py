"""Check all frozen temporal cases and their native render/inference receipts."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import statistics

import numpy as np

from qwen_cohort import digest, read, write_local
from world_motion_inputs import MANIFEST, ROOT, WORLDS
from world_view_inputs import CAMERAS, require
from world_view_qwen import valid_shared_focal


def timings(row):
    return row["preprocess_s"] + row["greedy_language_s"] + sum(row["action_head_s"].values())


def measure(vector):
    return None if not vector else {
        "mean": statistics.mean(vector), "median": statistics.median(vector),
        "p90": float(np.quantile(vector, .9)), "max": max(vector),
    }


def verify_vectors(path, receipt, count):
    require(receipt["vlm_vectors_sha256"] == digest(path), f"Changed hidden feature NPZ: {path}")
    with np.load(path, allow_pickle=False) as blob:
        data = blob["h_post_block_float32"]
        require(data.shape == (count, 2560) and np.isfinite(data).all(), f"Invalid native cached feature: {path}")
        if "h_post_block_bf16_bits" in blob:
            decoded = (blob["h_post_block_bf16_bits"].astype(np.uint32) << 16).view(np.float32)
            require(np.array_equal(decoded, data), f"BF16/FP32 feature bytes differ: {path}")


def validate_exposure(receipt, case):
    frames = receipt["exposures"]
    steps = case["exposure_steps"]
    require([frame["step"] for frame in frames] == steps and receipt["first_input_timing_us"] == steps[-1] * 250_000,
            "Rendered focal clock or exposure slots changed")
    require(receipt["all_historical_physical_contacts_excluded"], "Native historical contact gate missing")
    require(all(set(row["pixel_differences"]) == set(CAMERAS) for row in frames), "Unexpected physical camera rig")
    exact = [
        all(v["traffic_intervention"]["left_sha256"] == v["traffic_intervention"]["right_sha256"]
            for v in row["pixel_differences"].values()) for row in frames
    ]
    require(exact[-1] == receipt["current_rgb_exact"] and exact[-1], "Independent focal camera hashes changed")
    if case.get("history_profile", "constant") == "equal_endpoints":
        require(receipt["first_rgb_exact"] and exact[0] and receipt["parent_id"] == case["parent_id"],
                "Equal endpoint bytes changed")


def validate_inference(case_dir, a, static, r):
    require(a["frames_sha256"] == static["frames_sha256"] == r["frames_sha256"]
            and a["shared_ego_and_navigation"] and static["shared_ego_and_navigation"]
            and static["actual_rgb_content_timestamps_us"] == [r["first_input_timing_us"]] * 4,
            "Unexpected native or repeated-current Qwen input")
    pair_actions, repeat_actions = a["actions"], static["actions"]
    seeds = {row["seed"] for row in pair_actions}
    require(len(seeds) in (1, 3), "Unexpected frozen seed roster")
    actions = pair_actions + repeat_actions
    expected = {(world, head, seed) for world in (*WORLDS, "repeated-current") for head in ("rl", "il") for seed in seeds}
    identities = {(row["world"], row["head"], row["seed"]) for row in actions}
    require(expected == identities and len(actions) == len(identities), "Missing, repeated or unmatched action")
    for seed in seeds:
        require(len({row["expert_noise_sha256"] for row in actions if row["seed"] == seed}) == 1,
                "Actual Qwen noise mismatch")
    for row in actions:
        native = np.asarray(row["native_trajectory"])
        require(native.shape == (50, 3) and np.isfinite(native).all(), "Invalid expert trajectory")
        kept = native[4:40:5]
        require(np.array_equal(np.column_stack((-kept[:, 1], kept[:, 0])), row["control_plan_right_forward"]),
                "Native and HUGSIM control trajectory differ")
    require(a["render_receipt_sha256"] == digest(case_dir / "RENDER.json")
            and static["paired_actions_sha256"] == digest(case_dir / "ACTIONS.json"), "Inference receipt source changed")


def status_for(case, deep):
    anchor = ROOT / "rendered" / case["id"]
    out = {"id": case["id"], "group": case["group"], "profile": case.get("history_profile", "constant")}
    failed = anchor / "RENDER_FAILED.json"
    if failed.exists():
        return {**out, "status": "native_prefix_excluded", "reason": read(failed)["reason"]}
    render_path = anchor / "RENDER.json"
    if not render_path.exists():
        return {**out, "status": "render_pending"}
    try:
        render = read(render_path)
        require(render["case_id"] == case["id"] and render["pair_id"] == case["pair_id"], "Wrong render identity")
        render_runtime = render["runtime"]
        out.update(render_seconds=render["render_and_verify_seconds"], setup_seconds=render["setup_seconds"],
                   render_peak_allocated_GiB=render_runtime["torch_peak_allocated_bytes"] / 2 ** 30,
                   render_peak_reserved_GiB=render_runtime["torch_peak_reserved_bytes"] / 2 ** 30,
                   above_history_visibility_threshold=render["temporal_history_visible"])
        if deep:
            require(render["frames_sha256"] == digest(anchor / "frames.zip"), "Rendered PNG ZIP changed")
        if not valid_shared_focal(render):
            why = {"current_rgb_exact": render["current_rgb_exact"], "first_rgb_exact": render["first_rgb_exact"],
                   "history_visible_by_exposure": render["history_visible_by_exposure"]}
            return {**out, "status": "native_endpoint_excluded", "reason": why}
        validate_exposure(render, case)
        actions_path = anchor / "ACTIONS.json"
        static_path = anchor / "REPEATED_CURRENT.json"
        if not actions_path.exists() or not static_path.exists():
            return {**out, "status": "inference_pending"}
        actions, static = read(actions_path), read(static_path)
        validate_inference(anchor, actions, static, render)
        if deep:
            verify_vectors(anchor / "VLM.npz", actions, 2)
            verify_vectors(anchor / "VLM_REPEATED_CURRENT.npz", static, 1)
        runtime = actions["runtime"]
        return {
            **out, "status": "complete", "n_actions": len(actions["actions"]) + len(static["actions"]),
            "visual_branches_have_distinct_processed_input": actions["visual_branches_have_distinct_processed_input"],
            "qwen_pair_seconds": sum(timings(value) for value in actions["inference_s"].values()),
            "qwen_static_seconds": timings(static["inference_s"]),
            "qwen_model_load_seconds": runtime["model_load_s_once_per_process"],
            "qwen_peak_allocated_GiB": runtime["torch_peak_allocated_bytes"] / 2 ** 30,
            "qwen_peak_reserved_GiB": runtime["torch_peak_reserved_bytes"] / 2 ** 30,
            "weights_revision": runtime["weights_revision"],
        }
    except (OSError, KeyError, TypeError, ValueError) as issue:
        return {**out, "status": "verification_failed", "reason": str(issue)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, action="append")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--deep", action="store_true")
    args = parser.parse_args()
    manifests = args.manifest or [MANIFEST, ROOT / "equal-endpoints.json"]
    cases = [case for path in manifests for case in read(path)["cases"]]
    require(len({case["id"] for case in cases}) == len(cases), "Duplicate frozen case IDs")
    with ThreadPoolExecutor(max_workers=8 if args.deep else 2) as pool:
        rows = list(pool.map(lambda case: status_for(case, args.deep), cases))
    by_profile = {}
    for profile in sorted({row["profile"] for row in rows}):
        cohort = [row for row in rows if row["profile"] == profile]
        by_profile[profile] = {"counts": dict(Counter(row["status"] for row in cohort)),
                               "expected": len(cohort), "groups": len({row["group"] for row in cohort}),
                               "complete_visible_history": sum(row["status"] == "complete" and
                                   row["above_history_visibility_threshold"] for row in cohort),
                               "complete_low_visibility_history": sum(row["status"] == "complete" and
                                   not row["above_history_visibility_threshold"] for row in cohort),
                               "complete_identical_processed_input": sum(row["status"] == "complete" and
                                   not row["visual_branches_have_distinct_processed_input"] for row in cohort)}
    fields = ("render_seconds", "setup_seconds", "qwen_pair_seconds", "qwen_static_seconds",
              "render_peak_allocated_GiB", "render_peak_reserved_GiB", "qwen_peak_allocated_GiB", "qwen_peak_reserved_GiB")
    total = {key: measure([row[key] for row in rows if key in row]) for key in fields}
    print(by_profile, flush=True)
    if args.output:
        write_local(args.output, {
            "expected": len(rows), "profile_status": by_profile, "measurement": total,
            "deep_asset_verification": args.deep, "cases": rows,
            "manifest_sha256": {str(path.resolve()): digest(path) for path in manifests},
        })


if __name__ == "__main__":
    main()
