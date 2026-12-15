"""Recompute and publish the exact causal G2 feature tensors from signed Waymo predictions."""

import argparse
import os
from pathlib import Path
import socket
import subprocess
import sys
from tempfile import NamedTemporaryFile
from time import sleep

import cv2
import numpy as np
import torch

from common import FREEZE, HERE, JOB, OUT, RUNTIME, TASK, bind, once, read, sha
from inference import WaymoInputs, digest
from sft import SFTFeatures


DEST = OUT / "extensions"


def smoke_ids(profile, config):
    return config["smoke"] if profile == "dsw" else config["targets"]


def validate_feature(path, original):
    with np.load(path, allow_pickle=False) as saved:
        if (saved["z"].shape != (132, 2048) or saved["query"].shape != (2048,) or
                saved["z"].dtype != np.uint16 or saved["query"].dtype != np.uint16 or
                saved["aux"].shape != (24,) or saved["aux"].dtype != np.float32 or
                saved["aux"].tolist() != original["aux"] or
                any(digest(saved[key]) != original["feature_sha256"][key] for key in ("z", "query"))):
            raise ValueError(f"Feature tensors differ from the original frozen Waymo forward: {path}")


def worker(profile, rank, world):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_properties(0).name != "PPU-ZW810E":
        raise ValueError("Expected one assigned PPU-ZW810E")
    config = read(FREEZE)
    if any(sha(row["path"]) != row["sha256"] for row in config["sources"]
           if row["path"] != str(RUNTIME / "labels.json")):
        raise ValueError("Source differs from accepted Waymo frozen inference")
    ids = smoke_ids(profile, config)[rank::world]
    observations = read(RUNTIME / "manifest.json")["observations"]
    output = DEST / profile
    frames = output / "features"
    frames.mkdir(parents=True, exist_ok=True)
    assigned = {}
    backlog = []
    for key in ids:
        path = frames / f"{key}.npz"
        reference = OUT / profile / "frames" / f"{key}.json"
        original = read(reference)
        if original["freeze_sha256"] != sha(FREEZE):
            raise ValueError(f"Wrong frozen trajectory provenance for {key}")
        if path.exists():
            validate_feature(path, original)
            assigned[key] = {"feature": bind(path), "original": bind(reference)}
        else:
            backlog.append((key, path, reference, original))
    if backlog:
        model = SFTFeatures()
        adapter = WaymoInputs(model)
        for key, path, reference, original in backlog:
            packed, aux = adapter.prepare(key, observations[key])
            values = model.forward(packed)
            if (values["camera"].tolist() != original["camera_indices"] or
                    values["capture_offset_us"].tolist() != original["capture_offsets_us"]):
                raise ValueError(f"Capture identity changed for {key}")
            with NamedTemporaryFile(dir=frames, suffix=".npz", delete=False) as stream:
                temp = Path(stream.name)
                try:
                    np.savez(stream, z=values["z"], query=values["query"], aux=aux[0].numpy())
                    stream.flush()
                    validate_feature(temp, original)
                    temp.replace(path)
                finally:
                    temp.unlink(missing_ok=True)
            assigned[key] = {"feature": bind(path), "original": bind(reference)}
            print(key, assigned[key]["feature"]["sha256"], flush=True)
    once(output / f"rank-{rank:02d}.json", {"freeze_sha256": sha(FREEZE), "rank": rank,
                                           "uuid": str(torch.cuda.get_device_properties(0).uuid),
                                           "frames": assigned})


def finish(profile, world):
    config = read(FREEZE)
    root = DEST / profile
    receipts = [root / f"rank-{r:02d}.json" for r in range(world)]
    parts = [read(p) for p in receipts]
    if len({p["uuid"] for p in parts}) != world or any(p["freeze_sha256"] != sha(FREEZE) for p in parts):
        raise ValueError("Wrong feature replay providers")
    pairs = [(key, entry) for part in parts for key, entry in part["frames"].items()]
    if sorted(k for k, _ in pairs) != sorted(smoke_ids(profile, config)):
        raise ValueError("Replayed features do not cover the accepted frozen population")
    once(root / "features-complete.json", {"status": "FEATURE_REPLAY_BITWISE_ACCEPTED", "cards": world,
                                          "freeze_sha256": sha(FREEZE), "rank_receipts": [bind(p) for p in receipts],
                                          "frames": dict(pairs)})


def launch():
    if socket.gethostname() != f"{JOB}-master-0":
        raise ValueError("Unexpected release worker")
    original = read(OUT / "dlc/predictions-complete.json")
    config = read(FREEZE)
    if original["freeze_sha256"] != sha(FREEZE) or original["frames"] != len(config["targets"]):
        raise ValueError("The original Waymo forward is incomplete")
    devices = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    if len(set(devices)) != 16 or torch.cuda.device_count() != 16:
        raise ValueError("Expected sixteen physical PPU allocations")
    sys.path.insert(0, str(TASK.parents[1] / "compute-pool"))
    from poollib.monitor import progress

    target = DEST / "dlc"
    target.mkdir(parents=True, exist_ok=True)
    processes = []
    try:
        for rank, device in enumerate(devices):
            cli = [sys.executable, "-Bu", __file__, "worker", "--profile", "dlc", "--rank", str(rank), "--world", "16"]
            with (target / f"rank-{rank:02d}.log").open("a") as log:
                env = {**os.environ, "CUDA_VISIBLE_DEVICES": device}
                processes.append(subprocess.Popen(cli, env=env, stdout=log, stderr=subprocess.STDOUT))
        while True:
            states = [p.poll() for p in processes]
            completed = sum(1 for _ in (target / "features").glob("*.npz"))
            progress(completed, len(config["targets"]), "Waymo frozen G2 feature replay")
            if any(state not in (0, None) for state in states):
                raise RuntimeError(f"Feature replay worker failure: {states}; see {target}")
            if all(state == 0 for state in states):
                break
            sleep(5)
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
        for process in processes:
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
    finish("dlc", 16)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("worker", "launch", "dsw"))
    cli.add_argument("--profile", choices=("dsw", "dlc"), default="dsw")
    cli.add_argument("--rank", type=int, default=0)
    cli.add_argument("--world", type=int, default=1)
    args = cli.parse_args()
    if args.phase == "launch":
        launch()
    elif args.phase == "dsw":
        worker("dsw", 0, 1)
        finish("dsw", 1)
    else:
        worker(args.profile, args.rank, args.world)
