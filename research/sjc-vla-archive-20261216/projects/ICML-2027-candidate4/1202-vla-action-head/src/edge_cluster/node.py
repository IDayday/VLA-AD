"""Select the authorized DLC pods and record a real 16-device admission probe."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import socket
import sys
from tempfile import NamedTemporaryFile


JOBS = ("dlch36bkb1sl1c3u", "dlc1y655hnd6ohva")
TASK = Path(__file__).resolve().parents[2]
MARKERS = Path("/dev/shm/icml-candidate4-1202-edge-20261204")
MOUNTS = (
    "/mnt/workspace", "/mnt/sjc_workspace", "/mnt/data", "/mnt/LLM_weight",
    "/mnt/yehr_workspace", "/mnt/zhangt_workspace", "/mnt/data_and_weight", "/dev/shm",
)


def identity():
    hostname = socket.gethostname()
    job = hostname.removesuffix("-master-0")
    if job == hostname or job not in JOBS:
        raise RuntimeError(f"Unexpected DLC hostname: {hostname}")
    for variable in ("DLC_JOB_ID", "PAI_JOB_ID"):
        if os.getenv(variable) not in (None, "", job):
            raise RuntimeError(f"{variable} conflicts with DLC hostname {hostname}")
    return job


def select(expected):
    job = identity()
    if expected and expected != job:
        raise RuntimeError(f"Expected DLC {expected}, received {job}")
    return job


def mounts():
    entries = {}
    for line in Path("/proc/mounts").read_text().splitlines():
        source, target, filesystem, *_ = line.split()
        if target in MOUNTS:
            if source.startswith("rund:"):
                source = source.split(":", 2)[2]
            entries[target] = {"source": source, "filesystem": filesystem}
    if entries.get("/dev/shm", {}).get("filesystem") != "tmpfs":
        raise RuntimeError("Expected container-local /dev/shm tmpfs")
    return entries


def publish(path, content):
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as target:
        temporary = Path(target.name)
        try:
            target.write(content)
            target.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def stage_marker(expected):
    job = select(expected)
    entries = mounts()
    project_entry = TASK / "PLAN.md"
    if not os.access(project_entry, os.R_OK):
        raise RuntimeError(f"Missing shared project entry {project_entry}")
    MARKERS.mkdir(mode=0o700, exist_ok=True)
    if MARKERS.is_symlink() or MARKERS.stat().st_uid != os.getuid():
        raise RuntimeError("Unexpected ownership of the candidate4 marker directory")
    publish(MARKERS / job, job + "\n")
    print(json.dumps({"job": job, "hostname": socket.gethostname(), "mounts": entries,
                      "marker": str(MARKERS / job), "time": datetime.now(timezone.utc).isoformat()}))


def require_marker(expected):
    job = select(expected)
    marker = MARKERS / (expected or "admitted")
    if marker.read_text().strip() != job:
        raise RuntimeError(f"Marker {marker} does not match DLC {job}")
    return job


def probe(expected):
    import torch

    job = require_marker(expected)
    task_id = os.environ["COMPUTE_POOL_TASK"]
    if os.environ["COMPUTE_POOL_NODE"] != socket.gethostname():
        raise RuntimeError("Queue worker name conflicts with DLC hostname")
    visible = torch.cuda.device_count()
    if visible != 16:
        raise RuntimeError(f"Expected 16 visible devices, found {visible}")
    devices = []
    for index in range(visible):
        device = torch.device("cuda", index)
        properties = torch.cuda.get_device_properties(device)
        if properties.name != "PPU-ZW810E":
            raise RuntimeError(f"Unexpected GPU {index}: {properties.name}")
        computed = int((torch.ones(256, device=device) * (index + 1)).sum().item())
        if computed != 256 * (index + 1):
            raise RuntimeError(f"Incorrect device arithmetic on GPU {index}: {computed}")
        devices.append({"index": index, "name": properties.name, "memory_bytes": properties.total_memory,
                        "arithmetic_result": computed})
    mount_entries = mounts()
    missing = set(MOUNTS).difference(mount_entries)
    if missing:
        raise RuntimeError(f"Expected mounts are missing: {sorted(missing)}")
    shm = os.statvfs("/dev/shm")
    record = {"status": "COMPLETE", "job": job, "hostname": socket.gethostname(), "task": task_id,
              "time": datetime.now(timezone.utc).isoformat(), "python": sys.version.split()[0],
              "torch": str(torch.__version__), "cuda_abi": torch.version.cuda,
              "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
              "devices": devices, "mounts": mount_entries, "shm_bytes": shm.f_blocks * shm.f_frsize}
    path = TASK / "records" / "edge-cluster" / f"{task_id}.probe.json"
    publish(path, json.dumps(record, ensure_ascii=False, indent=2) + "\n")
    publish(MARKERS / "admitted", job + "\n")
    print(json.dumps(record, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    operations = parser.add_subparsers(dest="operation", required=True)
    for name in ("stage-marker", "probe"):
        operations.add_parser(name).add_argument("job", choices=JOBS)
    runner = operations.add_parser("run")
    runner.add_argument("--job", choices=JOBS)
    runner.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()

    if args.operation == "stage-marker":
        stage_marker(args.job)
    elif args.operation == "probe":
        probe(args.job)
    else:
        require_marker(None)
        if args.job:
            require_marker(args.job)
        command = args.command[1:] if args.command[:1] == ["--"] else args.command
        if not command:
            parser.error("run requires a command after --")
        os.execvp(command[0], command)


if __name__ == "__main__":
    main()
