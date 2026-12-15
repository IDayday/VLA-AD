"""Verify the same two known SMART fixtures concurrently on all sixteen allocated PPUs."""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import subprocess
from uuid import uuid4

from official import ROOT, sha256


HERE = Path(__file__).resolve().parent
HORIZON = 0.7
DRAW = 20261201
CONTROL = "1a1a559267eb5df8"
VISION = "bd52a40e1b8a5b66"
FIXTURES = (CONTROL, VISION)


def read(path):
    return json.loads(path.read_bytes())


def put(path, data):
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def by_token(path, field, tok):
    return next(row for row in read(path)[field] if row["token"] == tok)


def setup_worker(rank, output):
    import torch
    import rollout as base
    from official import load_model
    from engine_nuplan import CONTROLS, Window, references
    from token_bounds_r3 import run_arm as verify_token_geometry

    if torch.cuda.device_count() != 1:
        raise ValueError("Smoke process must see one real device")
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    model, identity = load_model(traffic_wrapper=True)
    base.cpu_neighbor_search_for_accelerator()
    token = FIXTURES[rank % len(FIXTURES)]
    rank_dir = output / f"rank-{rank:02}"
    rank_dir.mkdir(parents=True, exist_ok=True)
    if token == CONTROL:
        manifest = ROOT / "inputs/engine-dev.json"
        record = by_token(manifest, "scenarios", token)
        names = ("keep", "brake")
        native, camera = None, None
        gold_path = ROOT / f"results/smart/accelerator-deterministic/{token}.json"
    else:
        manifest = ROOT / "inputs/native/nuplan-camera-smoke-scenarios.json"
        record = by_token(manifest, "scenarios", token)
        names = ("0", "3")
        native_path = ROOT / f"results/native/nuplan-smoke/infer/{token}.json"
        media_path = ROOT / "inputs/native/nuplan-camera-smoke-inputs.json"
        native = read(native_path)
        camera = by_token(media_path, "cases", token)
        if native["manifest_sha256"] != sha256(media_path):
            raise ValueError("Smoke does not use the real frozen camera inputs")
        gold_path = ROOT / f"results/smart/native-camera-smoke/{token}.json"
    gold = read(gold_path)
    a, b = names
    result = base.solve(model, record, HORIZON, DRAW, names, repeat=False, one_token_check=False,
                        native=native, camera_inputs=camera, fast=True, effective_check=True)
    window = Window(record, HORIZON)
    if native is None:
        actions = references(window, HORIZON, [row for row in CONTROLS if row[0] in names])
    else:
        actions = references(window, HORIZON, [], submitted=[
            row for row in native["actions"] if str(row["candidate_index"]) in names])
    complete, _ = base.run_arm(model, record, window, actions[b], DRAW, one_token=False, skip_cached_features=True)
    independent, _ = base.run_arm(model, record, window, actions[b], DRAW + 1,
                                  one_token=True, skip_cached_features=True)
    proof_dir = rank_dir / f"codebook-{uuid4().hex}"
    token_proof = verify_token_geometry(model, record, window, actions[b], result["arms"][b], proof_dir, DRAW)
    arms = result["arms"]
    reference_bit = {name: any(i <= 7 for entries in gold["arms"][name]["hits"].values() for i, _ in entries)
                     for name in names}
    emitted_bit = {name: any(arms[name]["hits"].values()) for name in names}
    checks = {
        "fixed_known_contact_bits": reference_bit == emitted_bit,
        "deterministic_first_and_effective_cache": result["passed_same_run_exact_contract"],
        "full_original_80_and_optimized_five_exact": complete["history_sha256"] == arms[b]["history_sha256"],
        "full_80_timing_not_synthetic": complete["fresh_model_calls"] == 2 and
            [row["prediction_steps_computed"] for row in complete["blocks"]] == [80, 80],
        "exactly_two_consumed_token_calls": all(arms[name]["fresh_model_calls"] == 2 and
            [row["prediction_steps_computed"] for row in arms[name]["blocks"]] == [5, 5] for name in names),
        "each_refresh_builds_features_once": all(arms[name]["fresh_feature_calls"] == 2 for name in names),
        "no_cross_seed_cache": independent["fresh_model_calls"] == 2 and not any(
            row["reused_effective_input"] or row["reused_only_first_five"] for row in independent["blocks"]),
        "native_float32_codebook": len(token_proof) == 2 and all(
            row["sampled_outputs_equal_codebook"] and row["realized_geometry_equal_codebook"] for row in token_proof),
    }
    minimal = {name: {k: v for k, v in arm.items() if k != "trace"} for name, arm in arms.items()}
    receipt = {"status": "accepted" if all(checks.values()) else "rejected", "physical_rank": rank,
               "certificate_revision": "r3",
               "token": token, "draw": DRAW, "reference_device": "PPU" if token == CONTROL else "CPU",
               "manifest_sha256": sha256(manifest), "gold_sha256": sha256(gold_path),
               "fixture_numerical_geometry": {name: arms[name]["history_sha256"] for name in names},
               "checks": checks, "arms": minimal, "full_decoder_s": complete["seconds"],
               "boot_load_s": identity["load_seconds"],
               "max_device_bytes": torch.cuda.max_memory_allocated(),
               "device_name": torch.cuda.get_device_name(0),
               "codebook_validation": [{k: v for k, v in row.items() if k != "actors"} for row in token_proof]}
    put(rank_dir / "ACCEPTED.json", receipt)
    print(json.dumps({"rank": rank, "token": token, "checks": checks}, indent=2), flush=True)
    if not all(checks.values()):
        raise ValueError(f"SMART real-fixture parity failed for rank {rank}")


def launch(output, ranks):
    devices = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    if len(devices) != ranks or len(set(devices)) != ranks or "" in devices or ranks != 16:
        raise ValueError("Smoke requires exactly 16 distinct real pool devices")
    output.mkdir(parents=True, exist_ok=True)
    children = []
    try:
        for rank, device in enumerate(devices):
            env = {**os.environ, "SMART_DEVICE": "cuda", "CUDA_VISIBLE_DEVICES": device,
                   "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}
            cli = ["/bin/bash", str(HERE / "run.sh"), str(Path(__file__).resolve()), "--output", str(output),
                   "--worker-rank", str(rank)]
            with (output / f"rank-{rank:02}.log").open("ab") as log:
                children.append(subprocess.Popen(cli, env=env, stdout=log, stderr=subprocess.STDOUT))
        status = [proc.wait() for proc in children]
    except BaseException:
        for proc in children:
            if proc.poll() is None:
                proc.terminate()
        for proc in children:
            proc.wait()
        raise
    paths = [output / f"rank-{r:02}" / "ACCEPTED.json" for r in range(ranks)]
    if any(status) or not all(path.is_file() for path in paths):
        raise ValueError(f"16-rank SMART smoke failed, process statuses {status}")
    groups = defaultdict(list)
    for rank, path in enumerate(paths):
        row = read(path)
        if (row["physical_rank"] != rank or row["status"] != "accepted" or row["token"] != FIXTURES[rank % 2]
                or row.get("certificate_revision") != "r3"):
            raise ValueError(f"Wrong per-rank acceptance {path}")
        groups[row["token"]].append(row)
    for token, receipts in groups.items():
        standard = receipts[0]["fixture_numerical_geometry"]
        if any(row["fixture_numerical_geometry"] != standard for row in receipts):
            raise ValueError(f"Same-device rank determinism failed on {token}")
    put(output / "ACCEPTED.json", {"status": "accepted", "certificate_revision": "r3",
         "physical_ranks": ranks, "unique_real_recordings": len(groups),
         "rank_receipts": {str(path): sha256(path) for path in paths},
         "replicas_by_recording": {token: len(receipts) for token, receipts in groups.items()},
         "peak_device_bytes": max(row["max_device_bytes"] for rows in groups.values() for row in rows)})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--ranks", type=int, default=16)
    cli.add_argument("--worker-rank", type=int)
    args = cli.parse_args()
    if (ROOT / "results/smart") not in args.output.resolve().parents:
        cli.error("Output must stay within results/smart")
    if args.worker_rank is None:
        launch(args.output, args.ranks)
    else:
        setup_worker(args.worker_rank, args.output)
