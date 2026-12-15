"""Accepted frozen-vision checkpoints and benchmark worker checks."""

import os
from pathlib import Path
import socket

from stage2_job import ELIGIBILITY, NODES, STAGE, read


ROOT = Path(__file__).resolve().parents[1]
RECORDS = ROOT / "records"
VARIANTS = ("plain", "coc")
SEEDS = (20261121, 20261122, 20261123)
EPOCH = 4


def weights(variant):
    branch = STAGE if variant == "coc" else STAGE.parent
    receipt = read(branch / "records/train-ready-04.json")
    if (receipt["status"], receipt["epoch"], receipt["step"]) != ("PASS", EPOCH, 5268):
        raise RuntimeError(f"Missing accepted epoch-4 checkpoint for {variant}")
    return Path(receipt["checkpoint"])


def require_worker(smoke=False):
    host = socket.gethostname()
    if smoke:
        os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    elif (host not in {f"{node}-master-0" for node in NODES} or not ELIGIBILITY.is_file()
          or len(os.environ["CUDA_VISIBLE_DEVICES"].split(",")) != 16):
        raise RuntimeError("The benchmark requires an accepted 16-card worker")
    return host
