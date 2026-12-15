"""Confirm each authorized queue worker and restrict later tasks to enrolled pods."""
import json
import os
import socket
import time
from pathlib import Path

import torch

root = Path(os.environ["LOOP_TASK"])
records = root / "records/enrollment"
records.mkdir(parents=True, exist_ok=True)
host = socket.gethostname()
expected = {f"{job}-master-0" for job in (root / "configs/nodes.txt").read_text().splitlines()}
if host not in expected or torch.cuda.device_count() != 16:
    raise RuntimeError(f"Unexpected node or device count: {host}, {torch.cuda.device_count()}")
source = Path(os.environ["UPSTREAM"])
for file in (source / "runs/g2-through-epoch-006/checkpoint-5268/model.safetensors",
             source / "work/index/TRAIN.json", source / "selection/index/TUNE.json"):
    with file.open("rb") as f:
        if not f.read(16):
            raise IOError(file)
if torch.ones(1, device="cuda").item() != 1:
    raise RuntimeError("Device execution failed")
Path("/dev/shm/loopvla-1207-batch1").touch()
result = records / f"{host}.json"
temporary = result.with_suffix(".tmp")
temporary.write_text(json.dumps({
    "host": host, "devices": torch.cuda.device_count(),
    "accelerator": torch.cuda.get_device_name(0),
    "torch": torch.__version__, "status": "PASS",
}))
temporary.replace(result)
# Hold one exclusive enrollment per worker until all three workers have checked in.
# This prevents a fast worker from consuming multiple identical enrollment tasks.
deadline = time.monotonic() + 120
while not all((records / f"{name}.json").is_file() for name in expected):
    if time.monotonic() >= deadline:
        raise TimeoutError("Waiting for the other two enrollment receipts")
    time.sleep(2)
print(result.read_text(), flush=True)
