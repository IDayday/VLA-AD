"""Verify the pool allocation before starting research code."""

import json
import os
from pathlib import Path
import socket
import sys


JOB = "dlcapsaa397jh5ti"
NODE = f"{JOB}-master-0"
MARKER = Path("/dev/shm/icml2027-sparse-feedback-1201-admitted")
STUDY = Path("/mnt/workspace/ICML2027-Research/1201-submission-study")
ADMISSION = {"job": JOB, "hostname": NODE, "task": str(STUDY)}


def verify(gpus):
    if socket.gethostname() != NODE or os.environ.get("COMPUTE_POOL_NODE") != NODE:
        raise SystemExit(f"This task requires the pool worker on {NODE}")
    for key in ("PAI_JOB_ID", "DLC_JOB_ID"):
        value = os.environ.get(key)
        if value and value != JOB:
            raise SystemExit(f"{key} identifies a different job")

    mounts = Path("/proc/self/mounts").read_text().splitlines()
    if not any(row.split()[1:3] == ["/dev/shm", "tmpfs"] for row in mounts):
        raise SystemExit("The admission marker must be on container-local tmpfs")
    if json.loads(MARKER.read_bytes()) != ADMISSION:
        raise SystemExit("The admission marker identifies a different worker")

    assigned = json.loads(os.environ["COMPUTE_POOL_DEVICES"])
    mask = os.environ["CUDA_VISIBLE_DEVICES"]
    visible = mask.split(",") if mask else []
    if len(assigned) != gpus or len(set(assigned)) != gpus:
        raise SystemExit(f"The pool must assign exactly {gpus} distinct devices")
    if len(visible) != gpus or len(set(visible)) != gpus or "" in visible:
        raise SystemExit(f"The pool allocation must expose exactly {gpus} distinct devices")
    return {"job": JOB, "node": NODE, "task": os.environ["COMPUTE_POOL_TASK"],
            "assigned_devices": assigned, "visible_devices": visible,
            "python": sys.executable, "python_version": sys.version.split()[0]}


if __name__ == "__main__":
    gpus, *command = sys.argv[1:]
    print(json.dumps(verify(int(gpus))), flush=True)
    os.execvp(command[0], command)
