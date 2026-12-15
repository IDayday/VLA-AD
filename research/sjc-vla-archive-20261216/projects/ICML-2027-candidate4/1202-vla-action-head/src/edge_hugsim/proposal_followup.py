"""Run the frozen full-A proposal generator with three registered HUGSIM value heads."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import sleep
from uuid import uuid4

import numpy as np

from contract import ALPA_SIM_CODE, HERE, OUT, POPULATION, TASK, file_ref, read, sha
from run import case_rows, launch as engineering_launch, scene_folder, verify_trace
from transfer_contract import write_json


ROOT = OUT / "proposals-v1"
REFERENCE = OUT / "formal-v1"
ARM_METHOD = {"winner": "original", "native-soft-mix": "native-soft-mix", "teacher-native-soft-mix": "teacher-native-soft-mix"}
FROZEN = ROOT / "freeze.json"
SEED = 271011
PROFILES = ("engineering", "gate", *ARM_METHOD)


def write_once(path, values):
    if path.exists():
        if read(path) != values:
            raise ValueError(f"Existing frozen receipt changed at {path}")
    else:
        write_json(path, values)


def gate_roster():
    entries = sorted((r for r in read(POPULATION) if not r["load_HD_map"]), key=lambda r: r["scenario_id"])
    ids = [row["scenario_id"] for row in entries]
    grades = ("easy", "medium", "hard", "extreme")
    one_per_mode = [next(name for name in ids if name.rsplit("-", 2)[1] == grade) for grade in grades]
    remainder = [r["scenario_id"] for r in entries if r["scenario_id"] not in one_per_mode]
    return one_per_mode + remainder[:12]


def freeze():
    import torch
    from edge_full_support.calibrate import CONTRACT, ROOT as SUPPORT, checkpoint, model_from_weights

    base = read(REFERENCE / "protocol.json")
    lock = SUPPORT / "design/freeze.json"
    selection = read(lock)
    if (selection["method"], selection["seed"], selection["contract_sha256"]) != ("native-soft-mix", SEED, sha(CONTRACT)):
        raise ValueError("Unexpected calibrated DESIGN freeze")
    plugin = TASK / "src/edge_full_support/calibrate.py"
    weights = {}
    states = {}
    evidence = {}
    for arm, method in ARM_METHOD.items():
        path = checkpoint(SEED, method)
        digest = selection["weights"][f"{method}-{SEED}"]
        proof = path.with_name("complete.json")
        receipt = read(proof)
        if receipt["weights_sha256"] != digest:
            raise ValueError(f"Mismatch in frozen full-model identity for {arm}")
        states[arm] = model_from_weights(path, digest).state_dict()
        evidence[arm] = file_ref(proof)
        weights[arm] = {"kind": "custom", "method": method, "weights": str(path), "weights_sha256": digest,
                        "plugin": str(plugin), "plugin_sha256": sha(plugin)}
    original = states["winner"]
    motion = [key for key in original if not key.startswith("value.")]
    for arm in tuple(ARM_METHOD)[1:]:
        state = states[arm]
        if (list(state) != list(original) or any(state[key].dtype != original[key].dtype or state[key].shape != original[key].shape
                                                 for key in original)
                or any(not torch.equal(state[key].contiguous().view(torch.uint8), original[key].contiguous().view(torch.uint8))
                       for key in motion)):
            raise ValueError(f"{arm} differs in frozen trajectory generation parameters")
    sources = [HERE / "proposal_followup.py", plugin, TASK / "src/edge_proposals/model.py", CONTRACT,
               TASK / "research/edge-hugsim-proposal-followup.md", lock]
    result = {"status": "HUGSIM_FULL_A_PROPOSAL_ARMS_FROZEN", "base_protocol_sha256": sha(REFERENCE / "protocol.json"),
              "calibrated_design_sha256": sha(lock), "seed": SEED, "main_actor_calibration": ARM_METHOD["native-soft-mix"],
              "non_value_parameters_bitwise_equal": motion, "models": weights, "model_receipts": evidence,
              "gate_cases": gate_roster(), "population_sha256": base["population_sha256"],
              "sources": [file_ref(path) for path in sources]}
    ROOT.mkdir(exist_ok=True, parents=True)
    write_once(FROZEN, result)
    return result


def fixed_profile(profile):
    proof = read(FROZEN)
    protocol_path = REFERENCE / "protocol.json"
    if proof["status"] != "HUGSIM_FULL_A_PROPOSAL_ARMS_FROZEN" or proof["base_protocol_sha256"] != sha(protocol_path):
        raise ValueError("Expected the same G2 expert/controller protocol and roster")
    base = read(protocol_path)
    base["models"] = proof["models"] if profile in ("engineering", "gate") else {profile: proof["models"][profile]}
    base["g2_head_seed"] = SEED
    base["engineering"] = profile == "engineering"
    base["num_scenarios"] = 1 if profile == "engineering" else 436
    base["gate_cases"] = proof["gate_cases"] if profile == "gate" else None
    base["sources"] += proof["sources"] + list(proof["model_receipts"].values()) + [file_ref(FROZEN)]
    location = ROOT / profile
    location.mkdir(exist_ok=True, parents=True)
    write_once(location / "protocol.json", base)
    if any(file_ref(Path(row["path"])) != row for row in base["sources"]):
        raise ValueError("Proposal HUGSIM source files changed after freezing")
    return location, base


def profile_cases(protocol):
    rows = case_rows(protocol)
    chosen = protocol["gate_cases"]
    if chosen is None:
        return rows
    data = {row["scenario_id"]: row for row in rows}
    return [data[name] for name in chosen]


def worker(root, rank):
    import run

    run.case_rows = profile_cases
    run.worker(root, rank, 16)


def audited(root, protocol):
    sys.path.append(str(ALPA_SIM_CODE))
    from batch import check_case

    cases = profile_cases(protocol)
    buckets = {arm: {} for arm in protocol["models"]}
    for arm, group in buckets.items():
        devices = [read(root / f"worker-{rank:03d}" / f"{arm}.device.json")["uuid"] for rank in range(16)]
        if len(set(devices)) != 16:
            raise ValueError(f"Missing sixteen physical cards for {arm}")
        for case in cases:
            directory = scene_folder(root, arm, case)
            result, accepted = verify_trace(directory, case, check_case, accept=False)
            if accepted != read(directory / "accepted.json"):
                raise ValueError(f"Changed live action trace at {directory}")
            group[case["scenario_id"]] = (result, accepted["first"])
    if len(buckets) > 1:
        for case in cases:
            first = [group[case["scenario_id"]][1] for group in buckets.values()]
            if any(row != first[0] for row in first):
                raise ValueError(f"New live heads received different initial inputs at {case['scenario_id']}")
    return cases, buckets


def launch(profile):
    import torch

    root, protocol = fixed_profile(profile)
    if profile == "engineering":
        return engineering_launch(root)
    status = "HUGSIM_PROPOSAL_PHYSICAL_16_CARD_GATE_ACCEPTED" if profile == "gate" else "HUGSIM_PROPOSAL_FULL_ARM_ROLLOUT_ACCEPTED"
    output = root / "rollouts-ready.json"
    cases = profile_cases(protocol)
    devices = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    if len(set(devices)) != 16 or torch.cuda.device_count() != 16:
        raise ValueError("Exactly sixteen allocated physical PPU devices are required")
    if not output.exists():
        old_workers = sorted(root.glob("worker-???"))
        if old_workers:
            backup = root / f"prior-attempt-{uuid4().hex}"
            backup.mkdir()
            for path in old_workers:
                path.rename(backup / path.name)
        if profile != "gate" and (ROOT / "map-cache").is_dir() and not (root / "map-cache").exists():
            (root / "map-cache").symlink_to(ROOT / "map-cache", target_is_directory=True)
        sys.path.insert(0, str(TASK.parents[1] / "compute-pool"))
        from poollib.monitor import progress

        processes = []
        try:
            for rank, device in enumerate(devices):
                with (root / f"rank-{rank:02d}.log").open("a") as log:
                    processes.append(subprocess.Popen([sys.executable, "-B", __file__, "worker", "--profile", profile,
                                                       "--rank", str(rank)], env={**os.environ, "CUDA_VISIBLE_DEVICES": device},
                                                      stdout=log, stderr=subprocess.STDOUT))
            while True:
                codes = [proc.poll() for proc in processes]
                if any(code not in (0, None) for code in codes):
                    raise RuntimeError(f"HUGSIM workers failed: {codes}; see {root}/rank-*.log")
                done = sum((scene_folder(root, arm, case) / "accepted.json").exists()
                           for arm in protocol["models"] for case in cases)
                progress(done, len(cases) * len(protocol["models"]), f"hugsim-{profile}")
                if all(code == 0 for code in codes):
                    break
                sleep(5)
        finally:
            for proc in processes:
                if proc.poll() is None:
                    proc.terminate()
            for proc in processes:
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
    cases, records = audited(root, protocol)
    result = {"status": status, "profile": profile, "scenes": len(cases), "devices": 16,
              "protocol_sha256": sha(root / "protocol.json"), "arms": {key: len(value) for key, value in records.items()}}
    write_once(output, result)
    return result


def cache():
    loc = ROOT / "map-cache"
    if not loc.is_dir():
        pending = ROOT / f".maps-{uuid4().hex}"
        shutil.copytree(REFERENCE / "map-cache", pending)
        pending.rename(loc)
    return {"map_cache": str(loc), "source": str(REFERENCE / "map-cache")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "cache", "launch", "worker"))
    parser.add_argument("--profile", choices=PROFILES)
    parser.add_argument("--rank", type=int)
    args = parser.parse_args()
    if args.phase == "worker":
        worker(ROOT / args.profile, args.rank)
        sys.exit(0)
    operations = {"freeze": freeze, "cache": cache, "launch": lambda: launch(args.profile)}
    print(json.dumps(operations[args.phase](), sort_keys=True), flush=True)
