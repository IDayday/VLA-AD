"""Build native Qwen scenes from paired HUGSIM exposures and freeze actions by source world."""

import argparse
from io import BytesIO
import os
from pathlib import Path
import sys
from time import perf_counter
import zipfile

import numpy as np
from PIL import Image

from build_candidate_bank import write_npz
from qwen_cohort import BATCH1, PILOT, digest, read, write_local
from world_view_inputs import CAMERAS, ROOT, WORLDS, require
from world_view_render import array_sha, cases_for


def rgb_from_zip(archive, world, camera, time_us):
    name = f"{camera}/{time_us}.png"
    member = f"{world}/{name}" if world else name
    with Image.open(BytesIO(archive.read(member))) as image:
        return np.asarray(image.convert("RGB"))


def add_motion(history, states):
    for state in states:
        box = state["ego_box"]
        history.motion.append((round(state["timestamp"] * 1_000_000), box[0], box[1], box[6],
                               state["ego_velo"], state["accelerate"]))


def make_scene(case, archive, world, History, exposure_times, *, repeat_current=False):
    history = History()
    # History.scene appends the current observation; all older 4 Hz ego states
    # can be inserted independently from the exact 2 Hz exposure slots.
    add_motion(history, case["ego_states_prefix"][-8:-1])
    current = {camera: rgb_from_zip(archive, world, camera, exposure_times[-1]) for camera in CAMERAS}
    for timestamp in exposure_times[:-1]:
        for camera in CAMERAS:
            rgb = current[camera] if repeat_current else rgb_from_zip(archive, world, camera, timestamp)
            history.images[camera].append((timestamp, rgb))
    return history.scene(current, case["ego_states_prefix"][-1]), history


def validate_exposures(case, archive, record, worlds=WORLDS):
    frames = record["exposures"]
    targets = [int(step * 250_000) for step in case["exposure_steps"]]
    require(targets == [row["time_us"] for row in frames] and len(targets) == 4, "Mismatched native exposure times")
    expected = {f"{world}/{camera}/{t}.png" for world in worlds for camera in CAMERAS for t in targets}
    require(set(archive.namelist()) == expected and len(archive.namelist()) == len(expected),
            "Incomplete or duplicated native image exposures")
    for frame in frames:
        for camera in CAMERAS:
            identity = frame["pixel_differences"][camera]["traffic_intervention"]
            for world, key in zip(worlds, ("left_sha256", "right_sha256"), strict=True):
                rgb = rgb_from_zip(archive, world, camera, frame["time_us"])
                require(array_sha(rgb) == identity[key], "Lossless physical exposure hash mismatch")
    return targets


def same_ego_inputs(a, b):
    columns = ("history", "history_velocity", "history_acceleration", "ego_velocity", "ego_acceleration",
               "driving_command", "nav_command", "token")
    return all(np.array_equal(np.asarray(getattr(a, key)), np.asarray(getattr(b, key))) for key in columns)


def valid_shared_focal(receipt):
    return (receipt["current_rgb_exact"]
            and (receipt.get("history_profile", "constant") != "equal_endpoints" or receipt["first_rgb_exact"]))


def qwen_identity():
    import qwen_runtime as runtime
    import torch

    files = [Path(__file__), Path(runtime.__file__), BATCH1 / "code/audit.py",
             BATCH1 / "code/hug_capture.py", runtime.INTEGRATION / "code/hugsim_actor.py",
             runtime.INTEGRATION / "code/policy.py", runtime.WEIGHTS / "manifest.json"]
    entry = Path(sys.argv[0]).resolve()
    if entry.is_file():
        files.append(entry)
    files += sorted((runtime.VENDOR / "src/qwen_drive").glob("*.py"))
    return {"weights_revision": read(runtime.WEIGHTS / "manifest.json")["revision"],
            "device": torch.cuda.get_device_name(0), "torch": torch.__version__, "cuda_abi": torch.version.cuda,
            "numpy": np.__version__, "transformers": runtime.transformers_version, "python": sys.version.split()[0],
            "identity_files": {str(file): digest(file) for file in files},
            "frontend": "native Qwen HUGSIM History, recorded prompt and three-camera processor",
            "backend": "Qwen-Drive greedy reasoning plus one action per seed using frozen action expert"}


def infer_pair(case, folder, policy, heads, seeds, identity, *, worlds=WORLDS, repeated_current=False):
    from hug_capture import requested_times
    from hugsim_actor import History
    import torch
    from qwen_runtime import PreparedScene, input_signature

    receipt = read(folder / "RENDER.json")
    frame_path = folder / "frames.zip"
    require(receipt["case_id"] == case["id"] and receipt["pair_id"] == case["pair_id"]
            and receipt["frames_sha256"] == digest(frame_path),
            "Unexpected native render receipt")
    if worlds == WORLDS:
        require(receipt["focal_traffic_visible"] and not repeated_current, "Invalid natural-world inference protocol")
    else:
        require(receipt["world_labels"] == list(worlds) and valid_shared_focal(receipt),
                "Native current/oldest endpoint equality failed")
    scenes, phash, times, actions, durations = {}, {}, {}, [], {}
    with zipfile.ZipFile(frame_path) as archive:
        exposure_times = validate_exposures(case, archive, receipt, worlds)
        for world in worlds:
            scenes[world], history = make_scene(case, archive, world, History, exposure_times)
            times[world] = {key: list(map(int, data)) for key, data in requested_times(
                history, exposure_times[-1]).items()}
        if repeated_current:
            scenes["repeated-current"], history = make_scene(
                case, archive, worlds[0], History, exposure_times, repeat_current=True)
            times["repeated-current"] = {key: list(map(int, data)) for key, data in requested_times(
                history, exposure_times[-1]).items()}
    left, right = worlds
    require(all(same_ego_inputs(scenes[left], value) and times[left] == times[label]
                for label, value in scenes.items())
            and all(slots == exposure_times for slots in times[left].values()), "Paired native input state changed")
    shared_noise = policy.sample_noise(seeds)
    vectors, vector_positions, raw_bf16 = {}, {}, {}
    for world in scenes:
        torch.cuda.synchronize()
        started = perf_counter()
        inputs = policy.model.processor(scenes[world], with_reasoning=True, device="cpu")
        h = input_signature(inputs)
        phash[world] = h
        gpu = {key: value.to(policy.model.device) if torch.is_tensor(value) else value
               for key, value in inputs.items()}
        prepared = PreparedScene(gpu, {}, h)
        torch.cuda.synchronize()
        prepared_at = perf_counter()
        turn = policy.generate(prepared, locations=((-1, "last"),))
        ((layer, token), payload), = turn.vectors.items()
        hidden = payload["h_post_block"].detach().cpu().contiguous()
        require(token == turn.receipt["last_valid_token_index"] and tuple(hidden.shape) == (2560,),
                "The captured hidden state does not match the last valid greedy-cache token")
        vectors[world] = hidden.float().numpy()
        if hidden.dtype == torch.bfloat16:
            raw_bf16[world] = hidden.view(torch.uint16).numpy()
        vector_positions[world] = {"decoder_layer": layer, "last_valid_token": token, "dtype": str(hidden.dtype),
                                   "feature": "h_post_block", "turn": turn.receipt}
        torch.cuda.synchronize()
        generated_at = perf_counter()
        action_times = {}
        for head in heads:
            action_started = perf_counter()
            sampled = policy.plan_batch(prepared, turn, seeds, head=head, noise=shared_noise.clone())
            torch.cuda.synchronize()
            action_times[head] = perf_counter() - action_started
            for seed, action in zip(seeds, sampled, strict=True):
                plan = np.asarray(action["native_trajectory"], dtype=np.float32)
                require(plan.shape == (50, 3) and np.isfinite(plan).all(), "Invalid Qwen plan")
                points = plan[4:40:5, :2]
                action_row = {
                    "world": world, "mode": "greedy", "head": head, "seed": seed,
                    "expert_noise_sha256": action["expert_noise_sha256"], "native_trajectory": plan.tolist(),
                    "control_plan_right_forward": np.column_stack((-points[:, 1], points[:, 0])).tolist(),
                    "reasoning": turn.receipt["reasoning"], "processed_input_sha256": h,
                }
                actions.append(action_row)
        durations[world] = {
            "preprocess_s": prepared_at - started, "greedy_language_s": generated_at - prepared_at,
            "action_head_s": action_times,
        }
    require(all(len({row["expert_noise_sha256"] for row in actions if row["seed"] == seed}) == 1 for seed in seeds),
            "Matched worlds/heads consumed different expert noise")
    noise = shared_noise.detach().cpu().float().numpy()

    def dump_vectors(path, labels):
        arrays = {"world": np.asarray(labels), "h_post_block_float32": np.stack([vectors[w] for w in labels]),
                  "seed": np.asarray(seeds), "common_expert_noise_float32": noise}
        if all(label in raw_bf16 for label in labels):
            arrays["h_post_block_bf16_bits"] = np.stack([raw_bf16[w] for w in labels])
        return write_npz(path, **arrays)

    hidden_sha = dump_vectors(folder / "VLM.npz", worlds)
    identity = {**identity, "torch_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                "torch_peak_reserved_bytes": torch.cuda.max_memory_reserved()}
    write_local(folder / "ACTIONS.json", {
        "case_id": case["id"], "pair_id": case["pair_id"], "frames_sha256": receipt["frames_sha256"],
        "render_receipt_sha256": digest(folder / "RENDER.json"), "vlm_vectors_sha256": hidden_sha,
        "greedy_cache_positions": {label: vector_positions[label] for label in worlds},
        "common_noise_dtype": str(shared_noise.dtype),
        "actions": [action for action in actions if action["world"] in worlds], "world_labels": list(worlds),
        "native_exposure_timestamps_us": {label: times[label] for label in worlds},
        "shared_ego_and_navigation": True, "processed_inputs_by_world": {label: phash[label] for label in worlds},
        "native_clear_input_expected_sha256": case.get("input_processed_sha256"),
        "clear_matches_native_processed_input": (phash["clear"] == case["input_processed_sha256"]
                                                 if worlds == WORLDS else None),
        "visual_branches_have_distinct_processed_input": phash[left] != phash[right],
        "native_temporal_visibility_gate_passed": receipt.get("temporal_history_visible"),
        "inference_s": {label: durations[label] for label in worlds}, "runtime": identity,
    })
    if repeated_current:
        label = "repeated-current"
        vector_sha = dump_vectors(folder / "VLM_REPEATED_CURRENT.npz", (label,))
        write_local(folder / "REPEATED_CURRENT.json", {
            "case_id": case["id"], "pair_id": case["pair_id"], "frames_sha256": receipt["frames_sha256"],
            "paired_actions_sha256": digest(folder / "ACTIONS.json"), "vlm_vectors_sha256": vector_sha,
            "pixel_source_world": left, "repeated_rgb_timestamp_us": exposure_times[-1],
            "native_exposure_slot_timestamps_us": times[label],
            "actual_rgb_content_timestamps_us": [exposure_times[-1]] * 4,
            "shared_ego_and_navigation": True, "processed_input_sha256": phash[label],
            "greedy_cache_position": vector_positions[label], "inference_s": durations[label], "runtime": identity,
            "actions": [action for action in actions if action["world"] == label],
            "unchanged_processor_workload": "12 camera input slots, no cache reuse across exposures",
        })


def verify_archived_assembly(case):
    """CPU-only check of sparse exact slots against the unmodified History loop."""
    from qwen_runtime import torch
    from hugsim_actor import History
    from policy import CAMERA_VIEWS

    step = case["decision_step"]
    recorded = Path(case["source"]["path"]) / "camera-frames.zip"
    times = [x * 250_000 for x in case["exposure_steps"]]
    with zipfile.ZipFile(recorded) as frames:
        sparse, _ = make_scene(case, frames, None, History, times)
        native = History()
        for k in range(step + 1):
            info = case["ego_states_prefix"][k]
            rgb = {cam: rgb_from_zip(frames, None, cam, k * 250_000) for cam in CAMERAS}
            dense = native.scene(rgb, info)
    require(same_ego_inputs(sparse, dense), "Sparse exposure loading changed native ego or command inputs")
    for view in CAMERA_VIEWS:
        require(all(np.array_equal(np.asarray(a.image), np.asarray(b.image)) for a, b in
                    zip(sparse.views[view], dense.views[view], strict=True)), "Sparse assembly changed a native camera slot")
    print(f"{case['id']}: archived Qwen History exact, 12 camera slots, torch={torch.__version__}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("infer", "verify-archive"))
    parser.add_argument("--manifest", type=Path, default=ROOT / "manifest.json")
    parser.add_argument("--cases", nargs="+")
    parser.add_argument("--heads", nargs="+", choices=("il", "rl"), default=["rl", "il"])
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--rank", type=int, default=0)
    args = parser.parse_args()
    require(0 <= args.rank < args.shards, "Invalid inference shard")
    roster = cases_for(args.manifest, args.cases, args.rank, args.shards)
    if args.command == "verify-archive":
        for case in roster:
            verify_archived_assembly(case)
        return
    require(os.environ.get("CUDA_VISIBLE_DEVICES"), "Bind the explicitly assigned GPU")
    if not roster:
        return
    from qwen_runtime import QwenPilot

    require(len(args.heads) == len(set(args.heads)), "List each action head once")
    load_started = perf_counter()
    policy = QwenPilot("both" if len(args.heads) == 2 else args.heads[0])
    load_seconds = perf_counter() - load_started
    identity = qwen_identity()
    identity["model_load_s_once_per_process"] = load_seconds
    for case in roster:
        seeds = tuple(args.seeds or (case["reference_action_seed"],))
        require(len(seeds) == len(set(seeds)), "Action seeds must be unique")
        path = ROOT / "rendered" / case["id"]
        require(path.is_dir(), f"Physical exposures missing for {case['id']}")
        infer_pair(case, path, policy, args.heads, seeds, identity)
        print(f"{case['id']}: frozen {len(WORLDS) * len(seeds) * len(args.heads)} actions", flush=True)


if __name__ == "__main__":
    main()
