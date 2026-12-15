"""Inspect only descendants of this pool task's recorded launcher."""
import json
from pathlib import Path
import psutil
import time

ROOT=Path(__file__).resolve().parents[1]
pool=ROOT.parents[2]/"compute-pool/pools/main"
start=json.loads((pool/"claims/edge1210-s6-smoke16-v1/STARTED.json").read_text())
main=psutil.Process(start["identity"]["pid"])
for child in main.children(recursive=True):
    try:
        args=child.cmdline()
        if "profiled_train" not in args or "torch.distributed.run" in args:
            continue
        p=Path("/proc")/str(child.pid)
        print(json.dumps(dict(time=time.time(),pid=child.pid,rss=round(child.memory_info().rss/1024**3,2),
              cpu=child.cpu_times().user,system=child.cpu_times().system,status=child.status(),
              wchan=(p/"wchan").read_text().strip(),threads=child.num_threads(),
              io=child.io_counters()._asdict())))
    except psutil.NoSuchProcess:
        pass
