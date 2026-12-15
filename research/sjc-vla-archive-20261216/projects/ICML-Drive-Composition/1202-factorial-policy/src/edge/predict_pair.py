"""Generate same-observation and same-noise paired Edge checkpoints."""

import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import hashlib
import io
from importlib.metadata import version
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
WORKSPACE = ROOT.parents[1]
UPSTREAM = WORKSPACE / "Alpamayo/1127-batch4-edge-navsim-posttraining"
ALPA = UPSTREAM.parent
SELECTION = UPSTREAM / "selection"
MODEL = {"base": ALPA / "public/models/Alpamayo2-Edge",
         "sft": UPSTREAM / "runs/g2-through-epoch-006/checkpoint-5268"}
BASE_MANIFEST = ALPA / "public/manifests/Alpamayo2-Edge.json"
SELECTED = SELECTION / "records/global-best.json"
SEED = 20261121
SALT = "navsim-edge-same-input-v1-20261202"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encode(value):
    return (json.dumps(value, sort_keys=True, allow_nan=False) + "\n").encode()


def write(path, value):
    payload = encode(value)
    if path.is_file():
        if path.read_bytes() != payload:
            raise ValueError(f"Frozen contents differ at {path}")
        return
    with path.open("xb") as out:
        out.write(payload)


def design(split, limit, output):
    index = SELECTION / "index" / f"{split}.json"
    raw = index.read_bytes()
    rows = json.loads(raw)
    accepted = json.loads((index.parent / "accepted.json").read_bytes())[split]
    if sha(raw) != accepted["sha256"] or len(rows) != accepted["count"]:
        raise ValueError("Upstream observation index differs from its acceptance receipt")
    if not 1 <= limit <= len(rows):
        raise ValueError("Scene limit exceeds the split")
    chosen = {row[0] for row in sorted(rows, key=lambda row: sha(f"{SALT}:{row[0]}".encode()))[:limit]}
    selected = [row for row in rows if row[0] in chosen]
    if len(selected) != limit:
        raise ValueError("Duplicate scene tokens in the observation index")
    if any(not (SELECTION / "frames/v1" / log / "meta.json").is_file() for log in {row[1] for row in selected}):
        raise ValueError("The accepted upstream frame cache is incomplete")
    chosen_model = json.loads(SELECTED.read_bytes())
    for key in ("v1", "v2"):
        if (chosen_model[key]["group"], chosen_model[key]["epoch"], chosen_model[key]["checkpoint"]) != (
                "g2", 4, str(MODEL["sft"])):
            raise ValueError("The prior TUNE selection receipt identifies a different checkpoint")
    receipt = {"split": split, "seed": SEED, "sample_rule": "smallest SHA-256 of salt:token",
               "sample_salt": SALT, "rows": selected, "index_sha256": sha(raw),
               "checkpoints": {name: str(path) for name, path in MODEL.items()},
               "selection_receipt_sha256": sha(SELECTED.read_bytes()),
               "release_manifest_sha256": sha(BASE_MANIFEST.read_bytes()),
               "generation_source_sha256": sha((SELECTION / "code/generation.py").read_bytes()),
               "selection_uses_tune_only": True, "prior_project_reported_navtest_for_sft": True}
    output.parent.mkdir(parents=True, exist_ok=True)
    write(output, receipt)
    print(json.dumps({"split": split, "scenes": len(selected), "logs": len({r[1] for r in selected}),
                      "design_sha256": sha(output.read_bytes())}), flush=True)


def load_rank(path, expected, payload=None):
    with np.load(path if payload is None else io.BytesIO(payload), allow_pickle=False) as data:
        token = data["token"].tolist()
        arrays = [data[name] for name in MODEL]
    if token != [row[0] for row in expected] or any(a.shape != (len(expected), 10, 3) or not np.isfinite(a).all() for a in arrays):
        raise ValueError(f"Incorrect scene coverage or nonfinite trajectories at {path}")
    return arrays


def rank_run(design_path, output, rank, world, check):
    import torch
    from generation import Agent

    started = time.monotonic()
    data = json.loads(design_path.read_bytes())
    rows = data["rows"][rank::world]
    runtime = {"host": socket.gethostname(), "torch": torch.__version__, "cuda_abi": torch.version.cuda,
               "torch_module": torch.__file__, "device": torch.cuda.get_device_name(0), "python": sys.executable,
               "transformers": version("transformers"), "numpy": np.__version__, "regex": version("regex")}
    torch.set_num_threads(1)
    base, sft = [Agent(path, wide=False) for path in MODEL.values()]
    params = [{name: (tuple(tensor.shape), str(tensor.dtype)) for name, tensor in agent.model.named_parameters()}
              for agent in (base, sft)]
    if params[0] != params[1] or base.model.config.traj_ids != sft.model.config.traj_ids:
        raise ValueError("Checkpoint architecture or trajectory encoding differs")
    diffs = [agent.model.expert.diffusion for agent in (base, sft)]
    if (diffs[0].x_dims, diffs[0].num_inference_steps) != (diffs[1].x_dims, diffs[1].num_inference_steps):
        raise ValueError("Checkpoint sampler dimensions or step count differ")
    torch_device = torch.device("cuda:0")
    probe_generator = torch.Generator(device=torch_device).manual_seed(SEED)
    common_noise = torch.randn((1, *diffs[0].x_dims), device=torch_device, generator=probe_generator)

    @torch.inference_mode()
    def predict(model, payload):
        generator = torch.Generator(device=torch_device).manual_seed(SEED)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            xyz, rot, _ = model.sample_trajectories_from_data(
                data=payload, num_traj_sets=1, num_traj_samples=1, diffusion_kwargs={"generator": generator})
        if tuple(xyz.shape) != (1, 1, 1, 64, 3):
            raise ValueError(f"Unexpected model output length {xyz.shape}")
        poses = xyz[0, 0, 0, 4:50:5, :2].float().cpu().numpy()
        rotations = rot[0, 0, 0, 4:50:5].float().cpu().numpy()
        return np.column_stack((poses, np.arctan2(rotations[:, 1, 0], rotations[:, 0, 0])))

    trajectories = {name: [] for name in MODEL}
    for index, case in enumerate(rows):
        check_case = check and (data["split"] == "TUNE" or index == 0)
        item = base.item(case, check=check_case)
        if check_case:
            sft_item = sft.item(case, check=True)
            if item["tokenized_data"].keys() != sft_item["tokenized_data"].keys() or not all(
                    torch.equal(value, sft_item["tokenized_data"][key]) if torch.is_tensor(value)
                    else value == sft_item["tokenized_data"][key]
                    for key, value in item["tokenized_data"].items()):
                raise ValueError(f"Processor tensors differ at {case[0]}")
        batch = base.collator([item])
        payload = {"tokenized_data": {key: value.to(torch_device) for key, value in batch["tokenized_data"].items()},
                   **{key: value.to(torch_device) for key, value in batch["traj_data"].items()}}
        if set(payload) != {"tokenized_data", "ego_history_xyz", "ego_history_rot"}:
            raise ValueError("Inference payload contains fields outside the public observation")
        for model, agent in zip(MODEL, (base, sft), strict=True):
            plan = predict(agent.model, payload)
            if check_case:
                original = agent.predict(case, seed=SEED, check=True)
                np.testing.assert_array_equal(plan[:8], original)
            trajectories[model].append(plan)
    target = output / f"rank-{rank:03d}.npz"
    temporary = target.with_suffix(".tmp")
    with temporary.open("wb") as out:
        np.savez(out, token=[r[0] for r in rows], **trajectories)
    temporary.replace(target)
    load_rank(target, rows)
    write(output / f"rank-{rank:03d}.json", {
        "runtime": runtime, "allocated_device": os.environ.get("CUDA_VISIBLE_DEVICES"), "world": world,
        "rank": rank, "scenes": len(rows), "design_sha256": sha(design_path.read_bytes()),
        "common_initial_noise_sha256": sha(common_noise.cpu().numpy().tobytes()), "seed": SEED,
        "parameter_shapes_sha256": sha(encode(params[0])), "shared_observation_payload": True,
        "original_input_and_output_parity_verified": check,
        "trajectory_sha256": sha(target.read_bytes()), "seconds": time.monotonic() - started,
        "peak_device_reserved_bytes": torch.cuda.max_memory_reserved()})


def pair(design_path, output, ppd, smoke):
    data = json.loads(design_path.read_bytes())
    mask = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")
    expected_devices = 1 if smoke else 16
    if len(mask) != expected_devices or len(set(mask)) != expected_devices or "" in mask:
        raise ValueError(f"Expected {expected_devices} visible devices, received {mask}")
    if data["split"] != ("TUNE" if smoke else "TEST") or data["seed"] != SEED:
        raise ValueError("Smoke must use TUNE and the formal pair must use TEST")
    checkpoints = {name: str(path) for name, path in MODEL.items()}
    generation_hash = sha((SELECTION / "code/generation.py").read_bytes())
    if data["checkpoints"] != checkpoints or data["generation_source_sha256"] != generation_hash:
        raise ValueError("Frozen inference source or checkpoint identity differs")
    world = len(mask) * ppd
    if not 1 <= ppd <= 4 or len(data["rows"]) < world or world > len(os.sched_getaffinity(0)):
        raise ValueError("Workers per device do not fit the scene, device or CPU allocation")
    output.mkdir(parents=True, exist_ok=True)
    config_hash = sha(design_path.read_bytes())
    binding = {"design_sha256": config_hash, "world": world, "nodes": [socket.gethostname()],
               "code_sha256": sha(Path(__file__).read_bytes())}
    write(output / "run.json", binding)
    begin = time.monotonic()
    processes = {}
    progress = None
    if os.environ.get("COMPUTE_POOL_RUN_DIR"):
        sys.path.append(str(WORKSPACE / "compute-pool"))
        from poollib.monitor import progress

    def publish_progress(completed):
        if progress is not None:
            try:
                progress(completed, world, "paired_edge_ranks")
            except OSError as error:
                print(f"Pool progress temporarily unavailable: {error}", file=sys.stderr, flush=True)

    with ExitStack() as opened:
        try:
            for rank in range(world):
                rank_receipt = output / f"rank-{rank:03d}.json"
                if rank_receipt.is_file():
                    parsed = json.loads(rank_receipt.read_bytes())
                    path = rank_receipt.with_suffix(".npz")
                    if parsed["design_sha256"] != config_hash or parsed["trajectory_sha256"] != sha(path.read_bytes()):
                        raise ValueError(f"Existing prediction hash failed at {rank_receipt}")
                    load_rank(path, data["rows"][rank::world])
                    continue
                log = opened.enter_context((output / f"rank-{rank:03d}.log").open("a"))
                argv = [sys.executable, "-B", str(Path(__file__).resolve()), "rank", str(design_path), str(output),
                        str(rank), str(world), *(["--check"] if smoke or rank == 0 else [])]
                env = {**os.environ, "CUDA_VISIBLE_DEVICES": mask[rank % len(mask)]}
                processes[rank] = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT, env=env)
            completed = world - len(processes)
            publish_progress(completed)
            while processes:
                for rank, proc in list(processes.items()):
                    state = proc.poll()
                    if state is None:
                        continue
                    del processes[rank]
                    if state:
                        raise RuntimeError(f"Rank {rank} exited {state}; see {output}/rank-{rank:03d}.log")
                if world - len(processes) != completed:
                    completed = world - len(processes)
                    publish_progress(completed)
                if processes:
                    time.sleep(1)
        finally:
            for process in processes.values():
                process.terminate()
            for process in processes.values():
                process.wait()

    records = [json.loads((output / f"rank-{rank:03d}.json").read_bytes()) for rank in range(world)]
    for name in ("parameter_shapes_sha256", "common_initial_noise_sha256"):
        if len({record[name] for record in records}) != 1:
            raise ValueError(f"Ranks disagree on {name}")
    if sum(r["scenes"] for r in records) != len(data["rows"]):
        raise ValueError("Incomplete paired predictions")
    accepted = output / "ACCEPTED.json"
    if accepted.is_file():
        receipt = json.loads(accepted.read_bytes())
        if receipt["ranks"] != records:
            raise ValueError("The existing acceptance has different rank receipts")
        print(json.dumps({key: receipt[key] for key in ("status", "split", "scenes", "devices", "elapsed_s")}))
        return
    receipt = {**binding, "status": "accepted", "split": data["split"], "scenes": len(data["rows"]),
               "devices": len(mask), "workers_per_device": ppd, "seed": SEED, "ranks": records,
               "elapsed_s": time.monotonic() - begin,
               "completed_utc": datetime.now(timezone.utc).isoformat()}
    write(accepted, receipt)
    print(json.dumps({key: receipt[key] for key in ("status", "split", "scenes", "devices", "elapsed_s")}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("design")
    plan.add_argument("split", choices=("TUNE", "TEST"))
    plan.add_argument("limit", type=int)
    plan.add_argument("output", type=Path)
    launch = commands.add_parser("pair")
    launch.add_argument("design", type=Path)
    launch.add_argument("output", type=Path)
    launch.add_argument("--workers-per-device", type=int, default=2)
    launch.add_argument("--smoke", action="store_true")
    rank = commands.add_parser("rank")
    rank.add_argument("design", type=Path)
    rank.add_argument("output", type=Path)
    rank.add_argument("rank", type=int)
    rank.add_argument("world", type=int)
    rank.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.command == "design":
        design(args.split, args.limit, args.output)
    elif args.command == "pair":
        pair(args.design.resolve(), args.output.resolve(), args.workers_per_device, args.smoke)
    else:
        rank_run(args.design, args.output, args.rank, args.world, args.check)


if __name__ == "__main__":
    main()
