#!/usr/bin/env bash
# Run from the DLC platform terminal for dlcodvw972lndntg.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
python3 -B - <<'PY'
from pathlib import Path
import json
import os
import resource
import signal
import socket
import subprocess
import time

node="dlcodvw972lndntg-master-0"
pool=Path("/mnt/workspace/compute-pool")
queue=pool/"pools/main"
state=queue/"nodes"/node
log=Path.cwd()/"work/node-eight-worker.log"
assert socket.gethostname()==node, "Run this from the specified DLC container"
assert resource.getrlimit(resource.RLIMIT_AS)==(-1,-1), "Use the DLC platform terminal"
assert not (queue/"bindings"/f"{node}.json").exists(), "Check the existing node binding before replacing the worker"
hello=json.loads((state/"HELLO.json").read_text())
live=json.loads((state/"LIVE.json").read_text())
assert hello["instance_id"]=="dlcodvw972lndntg" and hello["session"]==live["session"]
assert hello["devices"]==list(range(8)) and not live["tasks"]
if hello["gpu_groups"]==[list(range(8))] and hello["labels"].get("qwen-batch4-eight")=="admitted":
    print("The eight-device worker already has its group")
    raise SystemExit(0)
assert live["status"] in ("UNBOUND","STOPPED")
pid=hello["identity"]["pid"]
proc=Path("/proc")/str(pid)
if proc.exists():
    argv=(proc/"cmdline").read_bytes().split(b"\0")
    ticks=(proc/"stat").read_text().split(") ",1)[1].split()[19]
    assert ticks==hello["identity"]["start_ticks"]
    assert str(pool/"pool.py").encode() in argv and b"worker" in argv
    os.kill(pid,signal.SIGTERM)
    for _ in range(90):
        if not proc.exists():
            break
        time.sleep(.5)
    else:
        raise TimeoutError("The old worker has not exited")
args=["/bin/sh",str(pool/"bin/launch-worker"),"--pool",str(queue),"worker",
      "--python",hello["python"],"--gpu-groups",json.dumps([list(range(8))]),
      "--label","qwen-batch4-eight=admitted"]
with log.open("ab") as out:
    subprocess.Popen(args,stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
for _ in range(60):
    current=json.loads((state/"HELLO.json").read_text())
    if current["session"]!=hello["session"] and current["gpu_groups"]==[list(range(8))]:
        print(f"{node}: eight devices approved, worker started")
        break
    time.sleep(.5)
else:
    raise TimeoutError(f"Check {log}")
PY
