"""Read-only container inventory. No CUDA contexts or workload changes."""
import datetime
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess


def run(argv):
    try:
        p = subprocess.run(argv, capture_output=True, text=True, timeout=20)
        return {"argv": argv, "returncode": p.returncode, "stdout": p.stdout, "stderr": p.stderr}
    except Exception as e:
        return {"argv": argv, "error": str(e)}


root = Path('/mnt/project/navhard-recovery-research-20261124T170555Z')
mounts = Path('/proc/self/mountinfo').read_text()
uids = sorted(set(re.findall(r'pods/([0-9a-f]{8}-[0-9a-f-]{27,})', mounts)))
mem = {a: b.strip() for a, b in (x.split(':', 1) for x in Path('/proc/meminfo').read_text().splitlines()) if a in ['MemTotal', 'MemAvailable']}
out = {
    'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
    'hostname': socket.gethostname(),
    'pod_uids_from_mountinfo': uids,
    'cpu_count': os.cpu_count(),
    'memory': mem,
    'shared_brief_visible': (root / 'RESEARCH_BRIEF.md').exists(),
    'gpu': run(['nvidia-smi', '--query-gpu=index,uuid,name,memory.total,memory.used,memory.free,utilization.gpu', '--format=csv,noheader,nounits']),
    'compute_apps': run(['nvidia-smi', '--query-compute-apps=pid,process_name,used_memory,gpu_uuid', '--format=csv,noheader,nounits']),
    'interpreters': [s for s in ['/root/miniconda3/envs/navsim/bin/python', '/root/miniconda3/envs/simscale/bin/python', '/opt/conda/bin/python', '/usr/bin/python3'] if Path(s).exists()],
    'disk': {p: dict(zip(['total', 'used', 'free'], shutil.disk_usage(p))) for p in ['/mnt/project', '/tmp']},
}
print(json.dumps(out, ensure_ascii=False, indent=2))
