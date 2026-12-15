"""Native late-ramp render, Qwen inference and deep acceptance in an isolated tree."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import gc
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from time import perf_counter
import zipfile

import numpy as np

from build_candidate_bank import atomic
from qwen_cohort import PILOT, digest, read, write_local
from world_late_ramp_inputs import MANIFEST, PARENT_ROOT, PROFILE, ROOT, WORLDS, load_cases
from world_motion_acceptance import measure, timings, validate_exposure, validate_inference, verify_vectors
from world_motion_qwen import completed
from world_motion_render import NativePoseRejected, render_motion
from world_view_inputs import CAMERAS, require
from world_view_qwen import infer_pair, qwen_identity, valid_shared_focal


RENDERED = ROOT / "rendered"
HEADS = ("rl", "il")


def case_digest(case):
    return sha256(json.dumps(case, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def render_case(core, case):
    import torch
    from world_view_render import start_environment

    path = RENDERED / case["id"]
    identity = case_digest(case)
    if path.exists():
        failed = path / "RENDER_FAILED.json"
        if failed.exists():
            require(read(failed)["case_sha256"] == identity, "Rejected case identity changed")
            return "native_prefix_excluded"
        receipt = read(path / "RENDER.json")
        require(receipt["case_sha256"] == identity and receipt["frames_sha256"] == digest(path / "frames.zip"),
                "Existing late-ramp render differs from the frozen inputs")
        return "verified_render"
    scratch_root = PILOT / "tmp/world-late-ramp/scenes"
    scratch_root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{case['id']}-", dir=RENDERED) as temp, \
            TemporaryDirectory(prefix=f".{case['id']}-", dir=scratch_root) as scratch:
        staging = Path(temp) / "case"
        staging.mkdir()
        torch.cuda.reset_peak_memory_stats()
        wrapper, setup, model = start_environment(core, case, Path(scratch))
        try:
            receipt = render_motion(core, case, staging, (wrapper, setup, model))
        except NativePoseRejected as error:
            (staging / "frames.zip").unlink(missing_ok=True)
            write_local(staging / "RENDER_FAILED.json", {"case_id": case["id"], "case_sha256": identity,
                                                        "pair_id": case["pair_id"], "reason": str(error)})
            staging.replace(path)
            return "native_prefix_excluded"
        finally:
            wrapper.close()
        receipt.update({
            "case_sha256": identity, "equal_endpoints_parent_id": case["equal_endpoints_parent_id"],
            "method": "Native static scene and Gaussian actor rasterizer with frozen late-ramp body poses",
            "late_ramp_manifest_sha256": digest(MANIFEST),
            "profile_code_sha256": {str(path): digest(path) for path in (
                Path(__file__), Path(__file__).with_name("world_late_ramp_inputs.py"),
                Path(__file__).with_name("world_motion_render.py"),
            )},
        })
        write_local(staging / "RENDER.json", receipt)
        staging.replace(path)
    return "endpoint_exact" if receipt["current_rgb_exact"] else "endpoint_mismatch"


def run_render(cases):
    require(os.environ.get("CUDA_VISIBLE_DEVICES"), "Bind the explicitly assigned accelerator")
    import qwen_hugsim as core
    import torch
    from world_view_render import configure

    configure(core, 0, "world-late-ramp")
    RENDERED.mkdir(parents=True, exist_ok=True)
    for case in cases:
        status = render_case(core, case)
        print(f"{case['id']}: {status}", flush=True)
        gc.collect()
        torch.cuda.empty_cache()


def focal_members(path, receipt):
    """Validate the ZIP and hash its six original focal PNG member payloads."""
    require(receipt["frames_sha256"] == digest(path / "frames.zip"), "Focal source ZIP checksum mismatch")
    tick = receipt["first_input_timing_us"]
    with zipfile.ZipFile(path / "frames.zip") as source:
        return {
            camera: [sha256(source.read(f"{world}/{camera}/{tick}.png")).hexdigest() for world in WORLDS]
            for camera in CAMERAS
        }


def focal_reuse(case, path, receipt, identity):
    """Prove the old repeated-current input and processor are unchanged."""
    parent = PARENT_ROOT / "rendered" / case["equal_endpoints_parent_id"]
    render_path = parent / "RENDER.json"
    prior_render = read(render_path)
    require(prior_render["case_id"] == case["equal_endpoints_parent_id"]
            and prior_render["pair_id"] == receipt["pair_id"] == case["pair_id"]
            and prior_render["current_rgb_exact"] and receipt["current_rgb_exact"],
            "Old and new native focal cases are not the same qualified source")
    require(len(prior_render["exposures"]) == len(receipt["exposures"]) == 4, "Incomplete original exposure history")
    for a, b in zip(prior_render["exposures"], receipt["exposures"], strict=True):
        require(all(a[key] == b[key] for key in ("step", "time_us", "ego_se3", "cameras")),
                "Archived ego or camera history differs from the old static branch")
    require(prior_render["first_input_timing_us"] == receipt["first_input_timing_us"],
            "Old repeated-current used a different focal time")
    require(prior_render["exposures"][-1]["actor_se3_by_world"] == receipt["exposures"][-1]["actor_se3_by_world"],
            "Actor focal SE3 differs from original static branch")
    before, after = focal_members(parent, prior_render), focal_members(path, receipt)
    require(before == after and all(len(set(pair)) == 1 for pair in after.values()),
            "At least one of the six old/new focal PNG member hashes differs")
    for camera in CAMERAS:
        a = prior_render["exposures"][-1]["pixel_differences"][camera]["traffic_intervention"]
        b = receipt["exposures"][-1]["pixel_differences"][camera]["traffic_intervention"]
        require(a["left_sha256"] == a["right_sha256"] == b["left_sha256"] == b["right_sha256"],
                "Decoded focal RGB signature differs despite matching declared pose")

    old_receipt, old_vectors = parent / "REPEATED_CURRENT.json", parent / "VLM_REPEATED_CURRENT.npz"
    previous = read(old_receipt)
    require(previous["case_id"] == case["equal_endpoints_parent_id"]
            and previous["frames_sha256"] == prior_render["frames_sha256"]
            and previous["paired_actions_sha256"] == digest(parent / "ACTIONS.json"),
            "Original repeated-current provenance is ambiguous")
    use = ("python", "torch", "numpy", "transformers", "cuda_abi", "weights_revision")
    runtime = previous["runtime"]
    require(all(runtime[key] == identity[key] for key in use), "Qwen processor/action runtime differs")
    new_files, history_files = identity["identity_files"], runtime["identity_files"]
    entry = str(Path(__file__).resolve())
    relevant = {file for file in new_files if str(Path(file).resolve()) != entry}
    require(relevant <= history_files.keys() and all(new_files[file] == history_files[file] for file in relevant),
            "Qwen processor/action source or weights manifest digest differs")
    focus = receipt["first_input_timing_us"]
    require(previous["actual_rgb_content_timestamps_us"] == [focus] * 4
            and previous["shared_ego_and_navigation"], "Original static branch did not use the common ego/nav and focal image")
    require({(r["world"], r["head"], r["seed"]) for r in previous["actions"]}
            == {("repeated-current", head, case["reference_action_seed"]) for head in HEADS},
            "Original repeated-current did not use the requested heads and seed")
    verify_vectors(old_vectors, previous, 1)
    proof = {
        "source_case_id": case["equal_endpoints_parent_id"], "source_path": str(parent),
        "source_receipt_sha256": digest(old_receipt), "source_render_sha256": digest(render_path),
        "source_vectors_sha256": previous["vlm_vectors_sha256"], "focal_png_sha256_by_camera_world": after,
        "camera_ego_history_exact": True, "source_and_new_qwen_model_revision_exact": True,
    }
    return previous, old_vectors, proof


def publish_reuse(case, path, receipt, previous, old_vectors, proof):
    actions = read(path / "ACTIONS.json")
    require(len({row["expert_noise_sha256"] for row in actions["actions"] + previous["actions"]}) == 1,
            "Reused static branch consumed different actual expert noise")
    with np.load(path / "VLM.npz", allow_pickle=False) as new, np.load(old_vectors, allow_pickle=False) as old:
        require(np.array_equal(new["seed"], old["seed"])
                and np.array_equal(new["common_expert_noise_float32"], old["common_expert_noise_float32"]),
                "Reused raw common-noise tensor differs")
    target = path / "VLM_REPEATED_CURRENT.npz"
    with atomic(target) as temporary:
        shutil.copyfile(old_vectors, temporary)
    require(digest(target) == previous["vlm_vectors_sha256"], "Copied original vector bytes changed")
    write_local(path / "REPEATED_CURRENT.json", {
        **previous, "case_id": case["id"], "frames_sha256": receipt["frames_sha256"],
        "paired_actions_sha256": digest(path / "ACTIONS.json"),
        "inference_performed_in_late_ramp": False, "static_reuse": proof,
        "inference_s_semantics": "Original measured static duration, excluded from new work accounting",
    })


def run_inference(cases):
    require(os.environ.get("CUDA_VISIBLE_DEVICES"), "Bind the explicitly assigned accelerator")
    from qwen_runtime import QwenPilot

    init = perf_counter()
    policy = QwenPilot("both")
    load_s = perf_counter() - init
    identity = qwen_identity()
    identity["model_load_s_once_per_process"] = load_s
    for case in cases:
        path = RENDERED / case["id"]
        if (path / "RENDER_FAILED.json").exists():
            print(f"{case['id']}: excluded by native historical contact check", flush=True)
            continue
        receipt = read(path / "RENDER.json")
        if not valid_shared_focal(receipt):
            write_local(path / "INFERENCE_SKIPPED.json", {"reason": "Native current RGB equality failed"})
            print(f"{case['id']}: excluded by native focal equality", flush=True)
            continue
        seeds = (case["reference_action_seed"],)
        if completed(path, case, receipt, HEADS, seeds, identity["weights_revision"], True):
            print(f"{case['id']}: verified_existing", flush=True)
            continue
        fallback_reason = None
        try:
            previous, vectors, proof = focal_reuse(case, path, receipt, identity)
        except (OSError, KeyError, ValueError, zipfile.BadZipFile) as issue:
            fallback_reason = str(issue)
        else:
            if not completed(path, case, receipt, HEADS, seeds, identity["weights_revision"], False):
                infer_pair(case, path, policy, HEADS, seeds, identity, worlds=WORLDS)
            try:
                publish_reuse(case, path, receipt, previous, vectors, proof)
            except ValueError as issue:
                fallback_reason = str(issue)
        if fallback_reason is not None:
            infer_pair(case, path, policy, HEADS, seeds, identity, worlds=WORLDS, repeated_current=True)
            target = path / "REPEATED_CURRENT.json"
            repeated = read(target)
            write_local(target, {**repeated, "inference_performed_in_late_ramp": True,
                                 "static_reuse_unavailable_reason": fallback_reason})
        print(f"{case['id']}: pair + {'fresh_static' if fallback_reason is not None else 'verified_static_reuse'}",
              flush=True)


def check_case(case):
    path = RENDERED / case["id"]
    record = {"id": case["id"], "pair_id": case["pair_id"], "group": case["group"],
              "equal_endpoints_parent_id": case["equal_endpoints_parent_id"]}
    bad = path / "RENDER_FAILED.json"
    if bad.exists():
        return {**record, "status": "native_prefix_excluded", "reason": read(bad)["reason"]}
    if not (path / "RENDER.json").exists():
        return {**record, "status": "render_pending"}
    try:
        render = read(path / "RENDER.json")
        require(render["case_sha256"] == case_digest(case)
                and render["late_ramp_manifest_sha256"] == digest(MANIFEST)
                and render["frames_sha256"] == digest(path / "frames.zip"), "Native rendering checksum changed")
        if not valid_shared_focal(render):
            return {**record, "status": "native_optical_excluded"}
        validate_exposure(render, case)
        from world_view_qwen import validate_exposures

        with zipfile.ZipFile(path / "frames.zip") as archive:
            validate_exposures(case, archive, render, WORLDS)
        for exposure in render["exposures"]:
            tick = exposure["step"]
            for world in WORLDS:
                expected = np.array(case["actor_boxes_prefix"][world][tick])[:2]
                observed = exposure["actor_boxes_by_world"][world][:2]
                require(np.max(np.abs(expected - observed)) < 2e-4, "Native late-ramp actor coordinates changed")
        if not (path / "REPEATED_CURRENT.json").is_file():
            return {**record, "status": "inference_pending"}
        paired, static = (read(path / name) for name in ("ACTIONS.json", "REPEATED_CURRENT.json"))
        require(all(receipt["case_id"] == case["id"] and receipt["pair_id"] == case["pair_id"]
                    for receipt in (paired, static)), "Qwen case identity changed")
        validate_inference(path, paired, static, render)
        verify_vectors(path / "VLM.npz", paired, 2)
        verify_vectors(path / "VLM_REPEATED_CURRENT.npz", static, 1)
        with np.load(path / "VLM.npz", allow_pickle=False) as a, \
                np.load(path / "VLM_REPEATED_CURRENT.npz", allow_pickle=False) as b:
            require(a["world"].tolist() == list(WORLDS) and b["world"].tolist() == ["repeated-current"],
                    "Unexpected cache vector ordering")
            require(all(batch["seed"].tolist() == [case["reference_action_seed"]] for batch in (a, b))
                    and a["common_expert_noise_float32"].shape == (1, 50, 3)
                    and np.isfinite(a["common_expert_noise_float32"]).all()
                    and np.array_equal(a["common_expert_noise_float32"], b["common_expert_noise_float32"]),
                    "Unexpected actual noise tensor or parent seed")
            require(all(batch["h_post_block_bf16_bits"].dtype == np.uint16 for batch in (a, b)),
                    "Original BF16 memory was not saved")
        if not static["inference_performed_in_late_ramp"]:
            _, _, proof = focal_reuse(case, path, render, paired["runtime"])
            require(proof == static["static_reuse"], "Static reuse evidence changed after publication")
        return {
            **record, "status": "complete", "above_history_visibility_threshold": render["temporal_history_visible"],
            "distinct_qwen_inputs": paired["visual_branches_have_distinct_processed_input"],
            "actual_static_reused": not static["inference_performed_in_late_ramp"],
            "static_fallback_reason": static.get("static_reuse_unavailable_reason"),
            "cases_actions": len(paired["actions"]) + len(static["actions"]),
            "render_and_verify_seconds": render["render_and_verify_seconds"], "setup_seconds": render["setup_seconds"],
            "pair_inference_seconds": sum(timings(x) for x in paired["inference_s"].values()),
            "new_static_inference_seconds": timings(static["inference_s"]) if static["inference_performed_in_late_ramp"] else 0.0,
            "qwen_peak_reserved_GiB": paired["runtime"]["torch_peak_reserved_bytes"] / 2**30,
        }
    except (OSError, KeyError, ValueError, TypeError, zipfile.BadZipFile) as issue:
        return {**record, "status": "verification_failed", "reason": str(issue)}


def accept(cases):
    manifest = read(MANIFEST)
    with ThreadPoolExecutor(max_workers=2) as pool:
        rows = list(pool.map(check_case, cases))
    completed_rows = [row for row in rows if row["status"] == "complete"]
    summary = {
        "history_profile": PROFILE, "source_parent_denominator": manifest["expected_source_parents"],
        "frozen_eligible": len(manifest["cases"]), "cpu_prefix_exclusions": manifest["excluded"],
        "verified_or_checked": len(rows),
        "counts": dict(Counter(row["status"] for row in rows)),
        "raw_actions": sum(row["cases_actions"] for row in completed_rows),
        "static_reused": sum(row["actual_static_reused"] for row in completed_rows),
        "above_history_visibility_threshold": sum(row["above_history_visibility_threshold"] for row in completed_rows),
        "distinct_qwen_inputs": sum(row["distinct_qwen_inputs"] for row in completed_rows),
        "static_fallback_reasons": dict(Counter(row["static_fallback_reason"] for row in completed_rows
                                                if row["static_fallback_reason"])),
        "timings": {key: measure([row[key] for row in completed_rows]) for key in (
            "render_and_verify_seconds", "setup_seconds", "pair_inference_seconds", "new_static_inference_seconds",
            "qwen_peak_reserved_GiB")},
        "manifest_sha256": digest(MANIFEST), "cases": rows,
    }
    write_local(ROOT / "acceptance.json", summary)
    print({key: value for key, value in summary.items() if key not in ("cases", "timings")}, flush=True)
    require(not any(row["status"] in {"render_pending", "inference_pending", "verification_failed"} for row in rows),
            "Some requested late-ramp outputs did not pass acceptance")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("render", "infer", "accept"))
    parser.add_argument("--cases", nargs="+")
    args = parser.parse_args()
    if args.command == "accept":
        require(not args.cases, "Deep acceptance must cover the full frozen roster")
    cases = load_cases(args.cases)
    {"render": run_render, "infer": run_inference, "accept": accept}[args.command](cases)


if __name__ == "__main__":
    main()
