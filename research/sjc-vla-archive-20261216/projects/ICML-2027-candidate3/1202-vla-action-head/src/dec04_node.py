"""Bind candidate 3 work to the explicitly assigned December 4 DLC pod."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "evidence/resume-1204"
POOL = Path("/mnt/workspace/compute-pool")
JOB = "dlc1b52uq3vieec0"
NODE = JOB + "-master-0"
MARKER = Path("/dev/shm") / ("icml-candidate3-1204-" + JOB)


def require_pod():
    if socket.gethostname() != NODE:
        raise SystemExit(f"Expected the authorized pod {NODE}.")


def admit():
    require_pod()
    import torch

    devices = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    if len(devices) != 16 or set(devices) != {"PPU-ZW810E"} or not os.path.ismount("/mnt/workspace"):
        raise RuntimeError("The pod does not match the verified shared mount and devices")
    payload = {"job": JOB, "hostname": NODE, "marker": str(MARKER), "status": "PASS",
               "torch": str(torch.__version__), "devices": devices, "utc": datetime.now(timezone.utc).isoformat()}
    if not MARKER.exists():
        MARKER.write_text(NODE + "\n")
    if MARKER.read_text().strip() != NODE:
        raise RuntimeError("Node-local marker identity differs")
    receipt = OUT / "node-marker.json"
    if not receipt.exists():
        receipt.write_text(json.dumps(payload, indent=2) + "\n")
    print(NODE, "admitted", len(devices), devices[0])


def run(command):
    require_pod()
    if MARKER.read_text().strip() != NODE:
        raise RuntimeError("Unverified node-local marker")
    os.chdir(ROOT)
    os.environ.update(PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                      MKL_NUM_THREADS="1", HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1")
    for name, relative in {"TMPDIR":"tmp", "XDG_CACHE_HOME":"xdg", "TORCH_HOME":"torch",
                           "TRITON_CACHE_DIR":"triton", "MPLCONFIGDIR":"matplotlib"}.items():
        directory = ROOT / "cache" / relative
        directory.mkdir(parents=True, exist_ok=True)
        os.environ[name] = str(directory)
    os.execvp(command[0], command)


def submit(args):
    mark = json.loads((OUT / "node-marker.json").read_bytes())
    binding = json.loads((POOL / "pools/main/bindings" / (NODE + ".json")).read_bytes())
    if (mark["hostname"], mark["job"], mark["marker"], binding["instance_id"], binding["status"]) != (
            NODE, JOB, str(MARKER), JOB, "BOUND"):
        raise RuntimeError("Assigned DLC binding or project marker differs")
    spec = [str(POOL / "bin/pool"), "submit", "--id", args.id, "--group", "c3-1204",
            "--gpus", str(args.gpus), "--cpus", str(args.cpus), "--mem-gb", str(args.mem),
            "--priority", str(args.priority), "--label", "mode=production", "--require-path", str(MARKER)]
    for name in [__file__, *args.code]:
        spec.extend(["--code", str((ROOT / name).resolve())])
    for parent in args.after:
        spec.extend(["--after", parent])
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        raise ValueError("A command is required")
    spec.extend(["--", "{python}", "-B", str(Path(__file__).resolve()), "run", *command])
    output = subprocess.check_output(spec, text=True)
    response = json.loads(output)
    if response["id"] != args.id or response["required_paths"] != [str(MARKER)]:
        raise RuntimeError("Queue readback differs")
    target = OUT / (args.id + "-submission.json")
    target.write_text(output)
    print(args.id, hashlib.sha256(output.encode()).hexdigest()[:12])


if __name__ == "__main__":
    import sys

    if sys.argv[1] == "admit":
        admit()
    elif sys.argv[1] == "run":
        run(sys.argv[2:])
    else:
        parser = argparse.ArgumentParser()
        parser.add_argument("--id", required=True)
        parser.add_argument("--cpus", type=int, required=True)
        parser.add_argument("--gpus", type=int, required=True)
        parser.add_argument("--mem", type=int, required=True)
        parser.add_argument("--priority", type=int, default=5)
        parser.add_argument("--code", action="append", default=[])
        parser.add_argument("--after", action="append", default=[])
        parser.add_argument("command", nargs=argparse.REMAINDER)
        submit(parser.parse_args())
