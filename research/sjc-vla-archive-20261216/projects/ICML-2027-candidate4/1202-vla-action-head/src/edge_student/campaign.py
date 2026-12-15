"""Run the preregistered two-backbone Edge control grid on the shared compute pool."""

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from threading import Lock

from data import OUT, TASK, prepare, read, sha
from model import METHODS
from train import CONTRACT, SEEDS, json_file


HERE = Path(__file__).resolve().parent
FEATURES = TASK / "runtime/edge_backbone"
BACKBONES = ("release", "sft-g2")
NODE = "dlc1y655hnd6ohva-master-0"
PACK = OUT / "priority-pack-v1"
GRID = OUT / "grid-v1"
DESIGN = OUT / "design-v1"
CONFIRM = OUT / "confirm-v1"
FROZEN = DESIGN / "confirmation-lock.json"
ARMS = [(bone, method, seed) for bone in BACKBONES for method in METHODS for seed in SEEDS]


def feature_binding(bone):
    root = FEATURES / f"{bone}-formal"
    plans = FEATURES / f"{bone}-formal-priority-plans"
    ready_file = root / "priority-ready.json"
    ready = read(ready_file)
    train = ready["splits"]["TRAIN"]
    if (ready["status"] != "accepted" or train["count"] != 8192
            or train["plan_sha256"] != sha(plans / "TRAIN/plan.json")):
        raise ValueError(f"Unvalidated priority TRAIN features for {bone}")
    return root, plans, train, sha(ready_file)


def pack_role(root, bone, role, confirmation=None):
    features, plans, train, ready_sha = feature_binding(bone)
    folder = root / bone / role
    if (folder / "complete.json").exists():
        proof = read(folder / "complete.json")
        if (proof["role"] != role or proof["feature_plan_sha256"] != train["plan_sha256"]
                or proof["smoke"] or set(proof["feature_blocks"]).difference(train["chunks"])):
            raise ValueError(f"Incompatible existing {bone}/{role} selection")
    else:
        prepare(role, features, plans, folder, confirmation=confirmation, allowed_chunks=set(train["chunks"]))
    return {"panel_sha256": sha(folder / "complete.json"), "priority_sha256": ready_sha}


def pack(only=None):
    PACK.mkdir(parents=True, exist_ok=True)
    selected = (only,) if only else BACKBONES
    panels = {bone: {role: pack_role(PACK, bone, role) for role in ("fit", "design")} for bone in selected}
    if only:
        result = {"status": "ONE_BACKBONE_FIT_DESIGN_PACKED", "backbones": panels, "contract_sha256": sha(CONTRACT)}
        json_file(PACK / only / "packing.json", result)
        return result
    result = {"status": "TRAIN_FIT_DESIGN_PACKED", "backbones": panels, "contract_sha256": sha(CONTRACT)}
    json_file(PACK / "complete.json", result)
    return result


def run_log(command, log, environment):
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a") as stream:
        subprocess.run([sys.executable, "-B", *map(str, command)], env=environment, cwd=TASK,
                       stdout=stream, stderr=subprocess.STDOUT, check=True)


def threaded_env(threads, device):
    return {**os.environ, "CUDA_VISIBLE_DEVICES": device, "OMP_NUM_THREADS": str(threads),
            "OPENBLAS_NUM_THREADS": str(threads), "MKL_NUM_THREADS": str(threads)}


def weight_path(bone, method, seed):
    return GRID / bone / f"{method}-{seed}"


def receipt_weights():
    files = {}
    for bone, method, seed in ARMS:
        folder = weight_path(bone, method, seed)
        receipt = read(folder / "complete.json")
        if (receipt["status"] != "FIT_ONLY_WEIGHTS_FROZEN"
                or receipt["identity"]["fit_sha256"] != sha(PACK / bone / "fit/complete.json")
                or receipt["identity"]["method"] != method or receipt["identity"]["seed"] != seed
                or receipt["weights_sha256"] != sha(folder / "weights.pt")):
            raise ValueError(f"FIT result cannot be verified for {bone}/{method}/{seed}")
        files[f"{bone}/{method}-{seed}"] = receipt["weights_sha256"]
    return files


def fit_grid():
    import torch

    node = socket.gethostname()
    devices = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    if (node != NODE or os.environ.get("COMPUTE_POOL_NODE") != node or torch.cuda.device_count() != 16
            or len(set(devices)) != 16 or json.loads(os.environ.get("COMPUTE_POOL_DEVICES", "[]")) != list(range(16))
            or any(torch.cuda.get_device_name(i) != "PPU-ZW810E" for i in range(16))):
        raise ValueError("The FIT grid requires one full public 16-PPU allocation on the authorized G2 DLC")
    packed = read(PACK / "complete.json")
    if packed["status"] != "TRAIN_FIT_DESIGN_PACKED" or packed["contract_sha256"] != sha(CONTRACT):
        raise ValueError("Missing validated FIT packs")
    for bone in BACKBONES:
        if packed["backbones"][bone]["fit"]["panel_sha256"] != sha(PACK / bone / "fit/complete.json"):
            raise ValueError(f"Changed FIT pack for {bone}")
    GRID.mkdir(parents=True, exist_ok=True)
    queue = deque(sorted(ARMS, key=lambda arm: (arm[1] in ("bc", "drivor-v1"), METHODS.index(arm[1]), arm[0], arm[2])))
    threads = max(1, len(os.sched_getaffinity(0)) // 16)
    done = 0
    lock = Lock()
    sys.path.insert(0, str(TASK.parents[1] / "compute-pool"))
    from poollib.monitor import progress
    progress(0, len(ARMS), "fit-grid")

    def lane(device):
        nonlocal done
        while True:
            with lock:
                if not queue:
                    return
                bone, method, seed = queue.popleft()
            folder = weight_path(bone, method, seed)
            print(f"Starting {bone}/{method}/{seed} on PPU {device}", flush=True)
            run_log([HERE / "train.py", "fit", "--bundle", PACK / bone / "fit", "--out", folder,
                     "--method", method, "--seed", seed], folder / "train.log", threaded_env(threads, device))
            with lock:
                done += 1
                progress(done, len(ARMS), "fit-grid")
                print(f"{done}/{len(ARMS)} complete: {bone}/{method}/{seed} on PPU {device}", flush=True)

    with ThreadPoolExecutor(16) as workers:
        list(workers.map(lane, devices))
    result = {"status": "FIT_GRID_FROZEN", "effective_cpus": len(os.sched_getaffinity(0)),
              "ppus": 16, "hostname": node, "pack_sha256": sha(PACK / "complete.json"),
              "weights_sha256": receipt_weights(), "contract_sha256": sha(CONTRACT)}
    json_file(GRID / "complete.json", result)
    return result


def evaluate(role):
    root = DESIGN if role == "design" else CONFIRM
    grid = read(GRID / "complete.json")
    if grid["status"] != "FIT_GRID_FROZEN" or grid["weights_sha256"] != receipt_weights():
        raise ValueError("Missing or changed FIT grid")
    root.mkdir(parents=True, exist_ok=True)
    if role == "confirm":
        freeze = read(FROZEN)
        if (freeze["status"] != "DESIGN_FROZEN_FOR_CONFIRMATION"
                or set(freeze["weights_sha256"]) != set(grid["weights_sha256"].values())
                or freeze["design_receipt_sha256"] != sha(DESIGN / "complete.json")):
            raise ValueError("Missing or changed frozen DESIGN decision")
        for bone in BACKBONES:
            pack_role(CONFIRM, bone, "confirm", FROZEN)

    def export(arm):
        bone, method, seed = arm
        bundle = (PACK if role == "design" else CONFIRM) / bone / role
        folder = root / bone / "exports" / f"{method}-{seed}"
        if (folder / "complete.json").exists():
            rec = read(folder / "complete.json")
            if (rec["role"] != role or rec["bundle_sha256"] != sha(bundle / "complete.json")
                    or rec["weights_sha256"] != grid["weights_sha256"][f"{bone}/{method}-{seed}"]
                    or rec["plans_sha256"] != sha(folder / "plans.npz")):
                raise ValueError(f"Existing plan export differs: {folder}")
            return
        extra = [] if role == "design" else ["--confirmation", FROZEN]
        run_log([HERE / "train.py", "export", "--weights", weight_path(*arm), "--bundle", bundle,
                 "--out", folder, "--device", "cpu", *extra], folder / "export.log", threaded_env(2, ""))

    cpu_count = len(os.sched_getaffinity(0))
    with ThreadPoolExecutor(max(1, min(16, cpu_count // 2))) as workers:
        list(workers.map(export, ARMS))

    def score(bone):
        bundle = (PACK if role == "design" else CONFIRM) / bone / role
        folder = root / bone / "native"
        if not (folder / "complete.json").exists():
            paired = [item for bb, method, seed in ARMS if bb == bone
                      for item in ("--export", root / bone / "exports" / f"{method}-{seed}")]
            extra = [] if role == "design" else ["--confirmation", FROZEN]
            run_log([HERE / "native_score.py", "--bundle", bundle, "--out", folder, *paired, *extra,
                     "--workers-per-protocol", max(1, cpu_count // 4)], root / bone / "native.log", threaded_env(1, ""))
        evidence = read(folder / "complete.json")
        if evidence["status"] != "EDGE_NATIVE_TRAIN_PANEL_COMPLETE" or evidence["role"] != role:
            raise ValueError(f"Missing official TRAIN scoring receipt for {bone}")
        return bone, evidence

    with ThreadPoolExecutor(len(BACKBONES)) as workers:
        official = dict(workers.map(score, BACKBONES))
    result = {"status": "EDGE_STUDENT_NATIVE_PANEL_COMPLETE", "role": role, "backbones": official,
              "grid_sha256": sha(GRID / "complete.json"), "contract_sha256": sha(CONTRACT)}
    json_file(root / "complete.json", result)
    if role == "design":
        freeze_confirmation(official, grid["weights_sha256"])
    return result


def freeze_confirmation(official, weights):
    nominations = {}
    for bone, result in official.items():
        values = result["protocols"]
        points = {method: sum(v["scores"][method]["mean_points"] for v in values.values()) / len(values)
                  for method in METHODS}
        nominations[bone] = {"design_mean_two_protocols": points,
                             "selected_non_bc": max(METHODS[1:], key=points.__getitem__)}
    lock = {"status": "DESIGN_FROZEN_FOR_CONFIRMATION", "weights_sha256": sorted(weights.values()),
            "nominations": nominations, "confirmation_arms": list(METHODS), "seeds": list(SEEDS),
            "design_receipt_sha256": sha(DESIGN / "complete.json"), "contract_sha256": sha(CONTRACT)}
    if FROZEN.exists() and read(FROZEN) != lock:
        raise ValueError("There is already a different preregistered CONFIRM comparison")
    if not FROZEN.exists():
        json_file(FROZEN, lock)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("pack", "fit", "design", "confirm"))
    parser.add_argument("--backbone", choices=BACKBONES, help="Pack one available backbone while the other exports")
    args = parser.parse_args()
    if args.backbone and args.phase != "pack":
        parser.error("--backbone applies only to pack")
    print({"pack": lambda: pack(args.backbone), "fit": fit_grid, "design": lambda: evaluate("design"),
           "confirm": lambda: evaluate("confirm")}[args.phase](), flush=True)
