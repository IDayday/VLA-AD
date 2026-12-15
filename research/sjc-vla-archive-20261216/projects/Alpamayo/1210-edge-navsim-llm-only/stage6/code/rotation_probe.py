"""Read-only runtime checks and task-specific admission markers for known pool nodes."""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
pod=socket.gethostname()
home=ROOT.parent.parent/"1127-batch4-edge-navsim-posttraining/work/ppu-venv/bin/python"
paths=[home,ROOT/"current.json",ROOT.parent.parent/"public/models/Alpamayo2-Edge/config.json",
       Path("/mnt/data/simscale/dataset/navsim_logs"),Path("/mnt/data/navsim/trainval_sensor_blobs")]
assert all(p.exists() for p in paths),paths
result=subprocess.check_output(["nvidia-smi","--query-gpu=index,name,memory.total","--format=csv,noheader"],text=True)
assert len(result.splitlines())==16
checks=subprocess.run(["/bin/bash","-c",'source "$1"\n"$PY" -B -c "import torch,transformers,omegaconf; print(torch.__version__, transformers.__version__, torch.cuda.device_count())"',
                       "probe",str(ROOT/"code/rotation_environment.sh")],capture_output=True,text=True,check=True)
for name in (f"edge1210-stage6-{pod}","edge1210-stage6-eval"):
    (Path("/dev/shm")/name).touch()
row=dict(status="PASS",node=pod,time=time.time(),gpu_inventory=result,python=checks.stdout[-300:],
         device_count=16,shared_root=str(ROOT),pid=os.getpid())
target=ROOT/"records/nodes"/(pod+".json")
target.parent.mkdir(parents=True,exist_ok=True)
target.write_text(json.dumps(row,indent=2)+"\n")
print(json.dumps(row))
