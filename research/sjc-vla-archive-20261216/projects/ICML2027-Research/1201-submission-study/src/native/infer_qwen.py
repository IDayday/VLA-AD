"""Generate a fixed native menu for each observation; score data stay out of this stage."""

import argparse
from pathlib import Path
from time import monotonic

import numpy as np

from archive_audit import ROOT, fingerprint, read_json, sha256, write_json
from nuplan_inputs import seed


POLICY = [
    ("rl-greedy", "rl", None, (0, 1, 2)),
    ("il-greedy", "il", None, (0, 1, 2)),
    ("rl-sampled-0", "rl", 0, (0, 1)),
    ("rl-sampled-1", "rl", 1, (0, 1)),
]
TEMPERATURE, TOP_P = 0.7, 0.95


def observation(case):
    from nav_input import CAMERAS, load_scene
    from policy import CAMERA_VIEWS, driving_scene

    if "query" in case:
        return load_scene(case["query"])
    camera_receipts = case["images"]
    for slots in camera_receipts.values():
        for row in slots:
            if (row["exposure_us"] > row["slot_us"] or len(row["sha256"]) != 64
                    or sha256(Path(row["local_path"])) != row["sha256"]):
                raise ValueError(f"Image receipt mismatch: {row['local_path']}")
    paths = {view: [r["local_path"] for r in camera_receipts[camera]]
             for camera, view in zip(CAMERAS, CAMERA_VIEWS, strict=True)}
    driver = case["ego"]
    scene = driving_scene(paths, np.asarray(driver["history"]), np.asarray(driver["velocity"]),
                          np.asarray(driver["acceleration"]), case["route"]["command"], token=case["token"])
    return scene, {"recording": case["recording"], "scene": case["scene"],
                   "published_timestamps_us": [case["timestamp_us"] + d for d in case["image_offsets_us"]],
                   "camera_exposure_timestamps_us": {
                       camera: [r["exposure_us"] for r in rows] for camera, rows in camera_receipts.items()},
                   "camera_paths": paths, "history_recipe": "nuplan-causal-lidar-20hz-to-10hz",
                   "navigation": case["route"]["command"],
                   "ego_rear_axle": driver["absolute_rear_axle"]}


def cpu_check(case, scene, observation):
    import torch
    from qwen_runtime import AutoTokenizer, WEIGHTS, input_signature
    from qwen_drive.configuration_qwen_drive import QwenDriveConfig
    from qwen_drive.scene import QwenDriveProcessor

    config = QwenDriveConfig.from_pretrained(WEIGHTS, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(WEIGHTS, local_files_only=True)
    inputs = QwenDriveProcessor(tokenizer, config)(scene, with_reasoning=True, device="cpu")
    return {"token": case["token"], "observation": observation, "processed_input_sha256": input_signature(inputs),
            "shapes": {key: list(value.shape) for key, value in inputs.items() if torch.is_tensor(value)}}


def gpu_infer(case, scene, observation, model, parity):
    import torch
    from qwen_runtime import PreparedScene, input_signature

    start = monotonic()
    inputs = model.policy.prepare(scene)
    input_sha256 = input_signature(inputs)
    prepared = PreparedScene({key: val.to(model.model.device) if torch.is_tensor(val) else val
                              for key, val in inputs.items()}, observation, input_sha256)
    turns, actions = {}, []
    for source, head, text_slot, slots in POLICY:
        if text_slot not in turns:
            text_seed = case["text_seeds"][text_slot] if text_slot is not None else None
            begin = monotonic()
            turn = model.generate(prepared, text_seed=text_seed, temperature=TEMPERATURE, top_p=TOP_P)
            turns[text_slot] = (turn, monotonic() - begin)
        turn = turns[text_slot][0]
        seeds = [case["action_seeds"][i] for i in slots]
        decoded = model.plan_batch(prepared, turn, seeds, head=head)
        for row in decoded:
            row.update(branch=source, branch_candidate_index=row["candidate_index"], candidate_index=len(actions),
                       language_slot=text_slot)
            actions.append(row)
    for i in range(len(case["action_seeds"])):
        hashes = {row["expert_noise_sha256"] for row in actions if row["action_seed"] == case["action_seeds"][i]}
        if len(hashes) != 1:
            raise ValueError(f"Mismatched paired expert noise in {case['token']}")
    parity_check = {}
    if parity:
        for source, head, text_slot, slots in POLICY[:2]:
            single, = model.plan_batch(prepared, turns[text_slot][0], [case["action_seeds"][slots[0]]], head=head)
            candidate = next(row for row in actions if row["branch"] == source)
            delta = np.asarray(single["submitted_trajectory"]) - np.asarray(candidate["submitted_trajectory"])
            if single["expert_noise_sha256"] != candidate["expert_noise_sha256"]:
                raise ValueError("Single vs batch changed noise identity")
            parity_check[source] = {"max_xy_m": float(np.linalg.norm(delta[:, :2], axis=1).max()),
                                    "max_yaw_rad": float(np.abs(delta[:, 2]).max())}
    return {"token": case["token"], "recording": case["recording"], "scene": case["scene"],
            "observation": observation, "processed_input_sha256": input_sha256,
            "language": {"greedy" if slot is None else f"sampled-{slot}": {
                "elapsed_s": wall, **turn.receipt} for slot, (turn, wall) in turns.items()},
            "actions": actions, "candidate_count": len(actions), "parity": parity_check,
            "elapsed_s": monotonic() - start}


def normalized(case):
    return {**case, "token": case["query"]["token"], "recording": case["session"],
            "action_seeds": [seed("action", case["query"]["token"], i) for i in range(3)],
            "text_seeds": [seed("language", case["query"]["token"], i) for i in range(2)]} if "query" in case else case


def run(args):
    import torch
    from qwen_runtime import QwenPilot, identity

    frozen = read_json(args.manifest)
    cases = [normalized(case) for case in frozen["cases"]]
    cases = cases[args.rank::args.world_size]
    if not cases or not 0 <= args.rank < args.world_size:
        raise ValueError("Empty rank or invalid rank/world-size")
    source = fingerprint(args.manifest)
    recipe = {"qwen_runtime": identity(), "native_source": fingerprint(Path(__file__)), "source": source,
              "temperature": TEMPERATURE, "top_p": TOP_P, "branches": [row[0] for row in POLICY],
              "world_size": args.world_size, "rank": args.rank, "mode": args.op, "parity": args.parity}
    binding = args.output / f"{args.op}-binding-{args.rank:02}.json"
    if binding.exists() and recipe != read_json(binding):
        raise ValueError(f"Rank binding mismatch {binding}")
    write_json(binding, recipe)
    binding_sha256 = sha256(binding)
    model = QwenPilot("both") if args.op == "infer" else None
    if model is not None:
        torch.cuda.reset_peak_memory_stats()
    manifest_sha256 = source["sha256"]
    receipts = {}
    for case in cases:
        token = case["token"]
        path = args.output / args.op / f"{token}.json"
        if path.exists():
            existing = read_json(path)
            if (existing["manifest_sha256"], existing["binding_sha256"], existing["token"]) != (
                    manifest_sha256, binding_sha256, token):
                raise ValueError(f"Unrelated existing observation {path}")
        else:
            scene, observations = observation(case)
            row = (gpu_infer(case, scene, observations, model, args.parity) if model is not None
                   else cpu_check(case, scene, observations))
            write_json(path, {**row, "manifest_sha256": manifest_sha256, "binding_sha256": binding_sha256})
            print(f"{args.op} rank={args.rank} token={token} seconds={row.get('elapsed_s', 0):.3f}", flush=True)
        receipts[token] = sha256(path)
    write_json(args.output / f"{args.op}-rank-{args.rank:02}.json",
               {"count": len(cases), "cases": receipts, "binding_sha256": binding_sha256,
                "peak_cuda_bytes": torch.cuda.max_memory_allocated() if model is not None else None})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("op", choices=("preflight", "infer"))
    cli.add_argument("manifest", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--rank", type=int, default=0)
    cli.add_argument("--world-size", type=int, default=1)
    cli.add_argument("--parity", action="store_true")
    args = cli.parse_args()
    if (ROOT / "results/native") not in args.output.resolve().parents:
        cli.error("Choose an output directory inside results/native")
    run(args)
