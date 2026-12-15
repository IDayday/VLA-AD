"""Project-local admission of the two user-assigned compute-pool workers."""
import json
import os
from pathlib import Path
import platform
import socket
import sys
from datetime import datetime, timezone


JOBS = {"dlc73kxsbupkbrtb", "dlch36bkb1sl1c3u"}
TASK = Path(__file__).resolve().parents[1]
MARKER = Path("/dev/shm/icml-candidate4-1202-action-head")


def identity():
    host = socket.gethostname()
    job = host.removesuffix("-master-0")
    if host == job or job not in JOBS:
        raise RuntimeError(f"Unexpected compute-pool host {host}")
    for variable in ("DLC_JOB_ID", "PAI_JOB_ID"):
        if os.getenv(variable) not in (None, "", job):
            raise RuntimeError(f"{variable} disagrees with the hostname")
    return job


def admit(expected):
    job = identity()
    if job != expected:
        raise RuntimeError(f"Expected {expected}, received {job}")
    import torch
    devices = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    if len(devices) != 16:
        raise RuntimeError(f"Expected 16 devices, received {devices}")
    sources = [TASK/'PLAN.md', Path('/mnt/data/navsim'), Path('/mnt/zhangt_workspace/ddp_drs_assets/drivesuprim/test_8192_kmeans.npy'), Path('/mnt/yehr_workspace/ReCogDrive/ReCogDrive/recogdrive/ReCogDrive-VLM-2B/model.safetensors')]
    if not all(os.access(path, os.R_OK) for path in sources):
        raise RuntimeError('A required model, vocabulary, data or project mount is missing')
    if not any(line.split()[1:3] == ['/dev/shm', 'tmpfs'] for line in Path('/proc/mounts').read_text().splitlines()):
        raise RuntimeError('Expected container-local shared memory')
    record = dict(job=job, host=socket.gethostname(), utc=datetime.now(timezone.utc).isoformat(), devices=devices, python=platform.python_version(), torch=str(torch.__version__), cuda_abi=torch.version.cuda, sources=[str(p) for p in sources])
    MARKER.write_text(job+'\n')
    target=TASK/'records'/f'admitted-{job}.json'
    target.write_text(json.dumps(record, indent=2)+'\n')
    print(json.dumps(record), flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'admit':
        admit(sys.argv[2])
    elif sys.argv[1] == 'run':
        if MARKER.read_text().strip() != identity():
            raise RuntimeError('Missing project admission')
        os.execvp(sys.argv[2], sys.argv[2:])
    else:
        raise SystemExit('Expected admit JOB_ID or run COMMAND...')
