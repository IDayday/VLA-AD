"""Use the native Alpamayo 1.5 driver with an independently fixed expert-noise draw."""

import argparse
from contextlib import contextmanager
from hashlib import sha256
import math
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from alpa15_motion_inputs import ALPA, BRANCHES, LOGICAL_CAMERAS, NATIVE, PANEL, ROOT
from alpa15_motion_inputs import focal_time, inspect_source, load_case, rgb_with_tele, selected, sha_json
from qwen_cohort import digest, read, write_local
from world_view_inputs import require

sys.path.insert(0, str(NATIVE))
import actor as native


def tensor_sha(*tensors):
    sha = sha256()
    for value in tensors:
        host = value.detach().cpu().contiguous()
        sha.update(str((host.dtype, tuple(host.shape))).encode())
        sha.update(host.reshape(-1).view(torch.uint8).numpy().tobytes())
    return sha.hexdigest()


@contextmanager
def fixed_noise(diffusion, seed, evidence):
    """Reseed only the action sampler and audit the original first Euler state."""
    original = diffusion.sample

    def sampled(**kwargs):
        require(not evidence, "More than one action sampling call for a native single-candidate prediction")
        device = torch.device(kwargs.get("device", "cpu"))
        step = kwargs["step_fn"]

        def capture(x, t):
            if not evidence:
                require(bool(torch.all(t == 0)), "The initial noise receipt is not the first Euler step")
                evidence.update(sha256=tensor_sha(x), shape=list(x.shape), dtype=str(x.dtype), seed=seed)
            return step(x=x, t=t)

        kwargs["step_fn"] = capture
        devices = [device.index or 0] if device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            torch.random.default_generator.manual_seed(seed)
            if devices:
                torch.cuda.default_generators[devices[0]].manual_seed(seed)
            return original(**kwargs)

    with patch.object(diffusion, "sample", sampled):
        yield


def build_native_input(case, images_by_time, proof, text_seed, branch):
    history = native.History(LOGICAL_CAMERAS)
    states = case["ego_states_prefix"]
    for state in states:
        t = native.CLOCK_BASE_US + round(state["timestamp"] * 1_000_000)
        x, y, z, *_, yaw = map(float, state["ego_box"])
        if history.padded_pose is None:
            d = 2 * float(state["ego_velo"])
            history.padded_pose = native.pose_at(t - 2_000_000, x - d * math.cos(yaw), y - d * math.sin(yaw), z, yaw)
        history.poses.append(native.pose_at(t, x, y, z, yaw))
    for capture, rgb in sorted(images_by_time.items()):
        for camera in LOGICAL_CAMERAS:
            array = np.array(rgb[native.CAMERAS[camera]], copy=True)
            history.frames[camera].append(native.CameraFrame(native.CLOCK_BASE_US + capture, array))
    result = history.input("1.5", native.CLOCK_BASE_US + proof["t0_us"], states[-1], text_seed, None)
    wanted = proof["repeat_captures_us"] if branch == "repeated_current" else proof["captures_us"]
    require(all([frame.timestamp_us - native.CLOCK_BASE_US for frame in result.camera_images[camera]] == wanted
                for camera in LOGICAL_CAMERAS), "The original driver selected a different capture time")
    return result


def identity():
    import transformers

    driver = Path(sys.prefix) / "lib/python3.12/site-packages/alpasim_driver/models"
    sdk = ALPA / "public/tools/alpamayo1-5/src/alpamayo1_5"
    files = [Path(__file__), NATIVE / "actor.py", NATIVE / "simulator.py", driver / "alpamayo1_5_model.py",
             driver / "alpamayo_base.py", ALPA / "1121-first-baselines/config/1.5/driver-config.yaml",
             ALPA / "public/manifests/Alpamayo-1.5-10B.json", sdk / "diffusion/flow_matching.py",
             sdk / "models/alpamayo1_5.py"]
    return {"python": sys.version.split()[0], "python_executable": sys.executable, "torch": torch.__version__,
            "cuda_abi": torch.version.cuda, "transformers": transformers.__version__,
            "files_sha256": {str(path): digest(path) for path in files}}


def check_sdk():
    from alpasim_driver.models.alpamayo_base import build_ego_history
    from alpamayo1_5 import helper
    from alpamayo1_5.diffusion.flow_matching import FlowMatching
    from transformers import AutoTokenizer

    branch_sampler = FlowMatching(x_dims=(64, 2))
    observations = []
    for extra_rng_draws in (1, 23, 77):
        torch.randn(extra_rng_draws)
        recorded = {}
        with fixed_noise(branch_sampler, 42, recorded):
            branch_sampler.sample(batch_size=1, step_fn=lambda x, t: torch.zeros_like(x))
        observations.append(recorded)
    require(observations[0] == observations[1] == observations[2] and observations[0]["shape"] == [1, 64, 2],
            "Expert noise in the SDK depends on previous unrelated RNG consumption")
    tokenizer = AutoTokenizer.from_pretrained(helper.BASE_PROCESSOR_NAME, local_files_only=True)
    processor = helper.get_processor(tokenizer)
    entry, case = selected()[0]
    source = inspect_source(case)
    require(source["state"] == "source_ready", "First frozen case lacks a source for the CPU SDK check")
    now = focal_time(case)
    proof = {"t0_us": now, "repeat_captures_us": [now] * 4}
    repeated = []
    for world in ("slow", "fast"):
        frames = rgb_with_tele(source["frames"][world][now], source["metadata"][now])
        inputs = build_native_input(case, {now: frames}, proof, entry["text_seed"], "repeated_current")
        xyz, rot, _ = build_ego_history(inputs.ego_pose_history, native.CLOCK_BASE_US + now)
        receipt = {"images": {key: [sha256(frame.image).hexdigest() for frame in items]
                    for key, items in inputs.camera_images.items()}, "ego_history_sha256": tensor_sha(xyz, rot),
                   "ego_xyz_shape": list(xyz.shape), "ego_rot_shape": list(rot.shape),
                   "nav": inputs.navigation.instruction_text, "capture_times_us": proof["repeat_captures_us"]}
        repeated.append(receipt)
    require(repeated[0] == repeated[1] and repeated[0]["ego_xyz_shape"] == [1, 1, 16, 3],
            "The native driver's repeated-current input differed across the real paired worlds")
    output = {"runtime": identity(), "cpu_fixed_noise": observations[0], "processor": type(processor).__name__,
              "gpu_initialized": False, "real_repeated_current_input_check": {"case_id": case["id"], **repeated[0]}}
    write_local(ROOT / "sdk-check.json", output)
    print(f"CPU SDK check passed: {output['runtime']['torch']}, {output['processor']}, "
          f"noise {observations[0]['shape']}, actual case {case['id']}", flush=True)


def task_inputs(model, model_input, action_seed):
    noise, evidence = {}, {}
    inference = model._run_inference

    def traced(args, nav):
        tokenized = args["tokenized_data"]
        evidence["processed_input_sha256"] = tensor_sha(*(tokenized[key] for key in sorted(tokenized) if torch.is_tensor(tokenized[key])))
        evidence["ego_history_sha256"] = tensor_sha(args["ego_history_xyz"], args["ego_history_rot"])
        evidence["navigation"] = nav
        return inference(args, nav)

    start = perf_counter()
    with fixed_noise(model._model.diffusion, action_seed, noise), patch.object(model, "_run_inference", traced):
        prediction = model.predict(model_input)
    torch.cuda.synchronize()
    native_xyz = prediction.candidate_positions[0]
    native_rot = prediction.candidate_rotations[0]
    require(prediction.selected_index == 0 and prediction.candidate_positions.shape == (1, 64, 3)
            and native_rot.shape == (64, 3, 3) and np.isfinite(native_xyz).all() and np.isfinite(native_rot).all()
            and noise["shape"] == [1, 64, 2], "Unexpected native single-trajectory output or action noise")
    yaw = np.arctan2(native_rot[:, 1, 0], native_rot[:, 0, 0])
    return {**evidence, "expert_noise": noise, "assistant_text": prediction.reasoning_text,
            "native_trajectory_forward_left_yaw": np.column_stack((native_xyz[:, :2], yaw)).tolist(),
            "native_xyz": native_xyz.tolist(), "native_relative_times_us": (prediction.waypoint_timestamps_us - prediction.model_t0_us).tolist(),
            "control_plan_right_forward": native.controller_plan(prediction).tolist(),
            "elapsed_seconds": perf_counter() - start, "text_seed": model_input.inference_seed}


def run(args):
    require(torch.cuda.device_count() == 1, "Bind exactly one authorized PPU")
    torch.set_num_threads(1)
    roster = selected(args.cases or ())
    if args.smoke:
        require(len(roster) == 1, "The GPU smoke needs exactly one chosen supplemented case")
    provenance = {**identity(), "ppu": torch.cuda.get_device_name(0), "manifest_sha256": digest(PANEL)}
    output = ROOT.parent.parent / "results/world-motion-alpa15" / ("smoke" if args.smoke else "panel")
    binding = output / "binding.json"
    if binding.exists():
        require(read(binding) == provenance, "Existing inference environment changed")
    else:
        write_local(binding, provenance)
    model = native.load_model("1.5")
    table = []
    for entry, case in roster:
        path = output / f"{case['id']}.json"
        if path.is_file():
            previous = read(path)
            require(previous["case"] == entry and previous["runtime_sha256"] == sha_json(provenance),
                    "An existing Alpamayo result has different input or environment identity")
            table.append({"id": case["id"], "state": "complete", "inference_evidence": str(path)})
            continue
        try:
            mapped, proof = load_case(entry, case)
        except (FileNotFoundError, ValueError) as exc:
            table.append({"id": case["id"], "state": "unavailable", "reason": str(exc)})
            print(case["id"], "unavailable input", flush=True)
            if args.smoke:
                raise
            continue
        results = {}
        for branch in BRANCHES:
            sample = build_native_input(case, mapped[branch], proof, entry["text_seed"], branch)
            results[branch] = task_inputs(model, sample, entry["action_seed"])
            if args.smoke and branch == "repeated_current":
                t0 = proof["t0_us"]
                matched = build_native_input(case, {t0: mapped["fast"][t0]}, proof, entry["text_seed"], branch)
                repeated = task_inputs(model, matched, entry["action_seed"])
                fields = ("expert_noise", "processed_input_sha256", "ego_history_sha256", "assistant_text")
                require(all(results[branch][field] == repeated[field] for field in fields), "Same-frame repeat inference differed")
                delta = np.asarray(results[branch]["native_xyz"]) - repeated["native_xyz"]
                results[branch]["duplicate_focal_max_abs_delta"] = float(np.abs(delta).max())
                require(results[branch]["duplicate_focal_max_abs_delta"] <= 1e-6,
                        f"Identical focal-input re-inference exceeded 1e-6 m: {np.abs(delta).max()}")
        for unit in ("expert_noise", "ego_history_sha256", "navigation"):
            require(all(result[unit] == results["slow"][unit] for result in results.values()), f"Paired {unit} changed")
        write_local(path, {"case": entry, "input": proof, "branches": results, "runtime_sha256": sha_json(provenance)})
        table.append({"id": case["id"], "state": "complete", "inference_evidence": str(path)})
        print(case["id"], "Alpamayo 1.5 native windows and shared action noise complete", flush=True)
    write_local(output / "coverage.json", {"requested": len(roster), "cases": table})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    stages.add_parser("sdk-check")
    infer = stages.add_parser("infer")
    infer.add_argument("--cases", nargs="+")
    infer.add_argument("--smoke", action="store_true")
    options = parser.parse_args()
    check_sdk() if options.stage == "sdk-check" else run(options)
