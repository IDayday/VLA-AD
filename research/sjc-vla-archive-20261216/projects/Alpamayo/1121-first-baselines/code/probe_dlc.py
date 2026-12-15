"""Read the live DLC startup identity and the Alpamayo deployment dependencies."""

import argparse
import json
import os
import socket
import subprocess
import sys
from pathlib import Path


TASK = Path(__file__).resolve().parents[1]
PROJECT = TASK.parent
NODE_GATE = Path("/dev/shm/alpamayo-1121-pool-eligible")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job_id", help="Actual DLC JobId verified before connecting")
    parser.add_argument("--enable-campaign", action="store_true", help="Create the node-local eligibility marker")
    args = parser.parse_args()
    node = socket.gethostname()
    if node != args.job_id + "-master-0":
        parser.error(f"Container {node} does not belong to {args.job_id}")
    public = PROJECT / "public"
    for path in (public / "models/Alpamayo-1.5-10B", public / "models/Alpamayo2-Edge",
                 public / "datasets/NuRec-26.01/all-usdzs", TASK / "work/stages"):
        if not os.access(path, os.R_OK | os.X_OK):
            raise PermissionError(path)
    if not os.access(TASK / "work", os.W_OK):
        raise PermissionError(TASK / "work")
    packages = public / "envs/alpamayo-drivers-ppu22/bin/python"
    probe = '''
import json, sys
from importlib.metadata import version
import torch
print(json.dumps({"python":sys.version.split()[0],"torch":version("torch"),
    "cuda":torch.version.cuda,"device_count":torch.cuda.device_count(),
    "devices":[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]}))
'''
    result = subprocess.run([packages, "-B", "-c", probe], capture_output=True, text=True, check=True, timeout=100)
    device_info = json.loads(result.stdout.splitlines()[-1])
    if device_info["device_count"] != 16 or not all("PPU" in device for device in device_info["devices"]):
        raise RuntimeError(f"Expected a 16-PPU environment, found {device_info}")
    receipt = {"job_id": args.job_id, "node": node, "cpu_affinity": len(os.sched_getaffinity(0)),
               "memory_cgroup": Path("/sys/fs/cgroup/memory.max").read_text().strip()
               if Path("/sys/fs/cgroup/memory.max").exists() else None,
               "devices": device_info, "gate_ready": NODE_GATE.is_file()}
    if args.enable_campaign:
        with NODE_GATE.open("x") as marker:
            marker.write(args.job_id + "\n")
        receipt["gate_ready"] = True
    json.dump(receipt, sys.stdout, indent=2)
    print()


if __name__ == "__main__":
    main()
