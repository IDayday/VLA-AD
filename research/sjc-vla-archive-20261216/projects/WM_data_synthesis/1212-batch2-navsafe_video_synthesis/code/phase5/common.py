"""Paths and durable receipts for nCoC E4 continuation."""
import hashlib
import json
import os
from pathlib import Path
import sys

TASK = Path(__file__).resolve().parents[2]
ALPA = TASK.parent.parent / "Alpamayo"
E4_TASK = ALPA / "1210-edge-navsim-llm-only"
BASE = E4_TASK / "runs/train/checkpoint-5268"
LEGACY = ALPA / "1127-batch4-edge-navsim-posttraining/work/index"
WORK = TASK / "work/phase5"
REC = TASK / "records/phase5"
POOL = TASK.parent.parent / "compute-pool"
GROUP = "wm2-p5-e4-lora"
STEPS = 188
EPOCHS = 4
NAVSAFE = Path("/mnt/data/NavSafe/eval-3ff667e-ppu22-generic")
DRIVER = ALPA / "1214-navsafe-official-eval-optimization/external/driver.py"
DRIVER_PY = Path("/mnt/data/alpasim/0.197.0-ppu22/public/envs/alpamayo-drivers-ppu22/bin/python")


def read(path):
    return json.loads(Path(path).read_bytes())


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    temp.replace(path)


def progress(n, total, name):
    if os.environ.get("COMPUTE_POOL_RUN_DIR"):
        sys.path.insert(0, str(POOL))
        from poollib.monitor import progress as update

        update(n, total, name)
        sys.path.pop(0)
