"""Train the locked full-A control heads from read-only Edge feature blocks."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import socket
import subprocess
import sys
from threading import Lock
from time import monotonic

import numpy as np
import torch

from features import bound_train, verified_npy
from source import BACKBONES, CONTRACT, HERE, OUT, ROLES, SOURCE, TASK, read, sha

from model import CANDIDATE_METHODS, METHODS
from train import (BATCH, DECAY, EPOCHS, LR, SEEDS, WIDTH, atomic_file, bank_tensor,
                   exposure, json_file, seeded_head, step)


TARGETS = {"release": "dlch36bkb1sl1c3u-master-0", "sft-g2": "dlc1y655hnd6ohva-master-0"}
ARMS = [(method, seed) for method in METHODS for seed in SEEDS]
TRAINED = OUT / "trained-v1"
DEVICE = torch.device("cuda:0")


def weights_folder(bone, method, seed):
    return TRAINED / bone / f"{method}-{seed}"


def fit(bone, method, seed):
    if socket.gethostname() != TARGETS[bone] or torch.cuda.device_count() != 1:
        raise ValueError("Each FIT process must run on one assigned PPU of the authorized node")
    mapped, rows, bound_source, ready_sha = bound_train(bone, "fit")
    size = len(rows)
    if size != ROLES["fit"][0] or bound_source["contract_sha256"] != sha(CONTRACT):
        raise ValueError("Wrong full-A training source")
    out = weights_folder(bone, method, seed)
    out.mkdir(parents=True, exist_ok=True)
    checkpoint, weights = out / "checkpoint.pt", out / "weights.pt"
    receipt = out / "complete.json"
    steps_per_epoch = (size + BATCH - 1) // BATCH
    identity = {"release": "full-a-v1", "bone": bone, "method": method, "seed": seed, "rows": size,
                "epochs": EPOCHS, "batch": BATCH, "steps": steps_per_epoch * EPOCHS, "width": WIDTH,
                "contract_sha256": sha(CONTRACT), "source_sha256": sha(SOURCE / "complete.json"),
                "full_feature_receipt_sha256": ready_sha, "feature_plan_sha256": mapped.plan_sha,
                "sources_sha256": {name: sha(HERE / name) for name in ("source.py", "features.py", "fit.py")}}
    if receipt.is_file():
        final = read(receipt)
        if final["identity"] != identity or final["weights_sha256"] != sha(weights):
            raise ValueError("Existing full-A weights differ")
        return final
    began = monotonic()
    resident = mapped.resident(DEVICE)
    resident_seconds = monotonic() - began
    print(json.dumps({"fit_rows": size, "resident_feature_bytes": resident["feature_bytes"],
                      "resident_seconds": resident_seconds}), flush=True)

    def cache(name):
        source = verified_npy(SOURCE, bound_source, name + ".npy")
        return torch.from_numpy(np.array(source, copy=True)).to(DEVICE)

    aux = cache("fit-aux")
    menu = bank_tensor(method, DEVICE)
    if method in CANDIDATE_METHODS:
        candidate_ids, scores = cache("candidate_ids").long(), cache("scores")
    else:
        gt = cache("gt")
        teacher = cache("teacher") if method == "drivor-v1" else None
    model = seeded_head(method, seed, DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=DECAY)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps_per_epoch * EPOCHS, eta_min=.1 * LR)
    history = []
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location=DEVICE, weights_only=True)
        if state["identity"] != identity:
            raise ValueError("Checkpoint identity does not match full-A fit")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["schedule"])
        history = state["history"]
    train_begin = monotonic()
    for epoch in range(len(history), EPOCHS):
        started = monotonic()
        order = exposure(size, seed, epoch)
        loss_total = 0.
        seen = 0
        for offset in range(0, size, BATCH):
            selected = torch.as_tensor(order[offset:offset + BATCH], device=DEVICE)
            feature_rows = resident["storage_order"][selected]
            batch = {"z": resident["z"][feature_rows], "query": resident["query"][feature_rows], "aux": aux[selected]}
            if method in CANDIDATE_METHODS:
                batch["poses"] = menu[candidate_ids[selected]]
                val = scores[selected]
                batch["components"], batch["final_scores"] = val[..., :5], val[..., 5]
            else:
                batch["gt"] = gt[selected]
                if teacher is not None:
                    batch["teacher"] = teacher[selected]
            loss, _ = step(method, model, batch, optimizer, DEVICE)
            schedule.step()
            loss_total += loss * len(selected)
            seen += len(selected)
        record = {"epoch": epoch + 1, "loss": loss_total / seen, "rows": seen,
                  "updates": steps_per_epoch, "wall_seconds": monotonic() - started}
        history.append(record)
        state = {"identity": identity, "history": history, "model": model.state_dict(),
                 "optimizer": optimizer.state_dict(), "schedule": schedule.state_dict()}
        atomic_file(checkpoint, lambda handle: torch.save(state, handle))
        print(json.dumps(record, allow_nan=False), flush=True)
    if any(item["rows"] != size for item in history):
        raise ValueError("An epoch did not expose the complete A roster")
    atomic_file(weights, lambda handle: torch.save(model.state_dict(), handle))
    result = {"status": "FULL_A_WEIGHTS_FROZEN", "identity": identity, "history": history,
              "weights_sha256": sha(weights), "resident_seconds": resident_seconds,
              "training_seconds_this_session": monotonic() - train_begin,
              "peak_ppu_bytes": torch.cuda.max_memory_allocated(DEVICE)}
    json_file(receipt, result)
    return result


def grid(bone):
    hostname = socket.gethostname()
    allocation = json.loads(os.environ.get("COMPUTE_POOL_DEVICES", "[]"))
    devices = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    if (hostname != TARGETS[bone] or os.environ.get("COMPUTE_POOL_NODE") != hostname
            or torch.cuda.device_count() != 16 or allocation != list(range(16)) or len(set(devices)) != 16
            or any(torch.cuda.get_device_name(i) != "PPU-ZW810E" for i in range(16))):
        raise ValueError("Full-A grid requires a public 16-card allocation on the selected DLC")
    bound_train(bone, "fit")
    cores = len(os.sched_getaffinity(0))
    threads = str(max(1, cores // len(ARMS)))
    sys.path.insert(0, str(TASK.parents[1] / "compute-pool"))
    from poollib.monitor import progress
    progress(0, len(ARMS), "full-a-fit")
    lock, completed = Lock(), {}

    def lane(assignment):
        device, (method, seed) = assignment
        out = weights_folder(bone, method, seed)
        out.mkdir(parents=True, exist_ok=True)
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": device, "OMP_NUM_THREADS": threads,
               "OPENBLAS_NUM_THREADS": threads, "MKL_NUM_THREADS": threads}
        with (out / "train.log").open("a") as log:
            subprocess.run([sys.executable, "-B", __file__, "arm", bone, "--method", method, "--seed", str(seed)],
                           env=env, cwd=TASK, stdout=log, stderr=subprocess.STDOUT, check=True)
        result = read(out / "complete.json")
        if (result["status"] != "FULL_A_WEIGHTS_FROZEN" or result["identity"]["rows"] != 72075
                or result["identity"]["steps"] != 27036 or result["weights_sha256"] != sha(out / "weights.pt")):
            raise ValueError(f"Incomplete full-A run {bone}/{method}/{seed}")
        with lock:
            completed[f"{method}-{seed}"] = result["weights_sha256"]
            progress(len(completed), len(ARMS), "full-a-fit")
            print(f"{len(completed)}/{len(ARMS)} complete: {bone}/{method}/{seed}", flush=True)

    with ThreadPoolExecutor(len(ARMS)) as workers:
        list(workers.map(lane, zip(devices[:len(ARMS)], ARMS, strict=True)))
    result = {"status": "FULL_A_BACKBONE_GRID_FROZEN", "bone": bone, "weights_sha256": completed,
              "contract_sha256": sha(CONTRACT), "hostname": hostname, "gpus_allocated": 16,
              "gpus_used": len(ARMS), "cpu_cores": cores}
    json_file(TRAINED / bone / "complete.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("grid", "arm"))
    parser.add_argument("bone", choices=BACKBONES)
    parser.add_argument("--method", choices=METHODS)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    if args.phase == "arm" and (args.method is None or args.seed is None):
        parser.error("arm requires both --method and --seed")
    print(json.dumps(grid(args.bone) if args.phase == "grid" else fit(args.bone, args.method, args.seed)), flush=True)
