"""Stop only the verified old isolated-queue worker on this authorized node."""
import json
import os
from pathlib import Path
import signal
import socket
import sys
import time

old_pool = Path(sys.argv[1])
node = sys.argv[2]
if node != socket.gethostname():
    raise RuntimeError("Unexpected pod")
if json.loads((old_pool / "CONTROL.json").read_text())["status"] != "PAUSED":
    raise RuntimeError("Old queue is still accepting work")
entry = old_pool / "nodes" / node / "LIVE.json"
for i in range(8):
    try:
        state = json.loads(entry.read_bytes())
        break
    except OSError:
        if i == 7:
            raise
        time.sleep(.1)
identity = state["identity"]
pid = identity["pid"]
proc = Path("/proc") / str(pid)
if state["status"] != "DRAINED" or state["tasks"] or state["idle_fill"]["status"] != "STOPPED":
    raise RuntimeError("Old worker has yet to drain")
if entry.stat().st_mtime < time.time() - 45:
    raise RuntimeError("Stale worker state")
args = proc.joinpath("cmdline").read_bytes().decode().rstrip("\0").split("\0")
if str(old_pool) not in args or "worker" not in args:
    raise RuntimeError("Process does not target the old isolated queue")
ticks = proc.joinpath("stat").read_text().rsplit(")", 1)[1].split()[19]
if ticks != identity["start_ticks"] or os.readlink(proc / "ns/pid") != identity["pid_namespace"]:
    raise RuntimeError("Process identity changed")
os.kill(pid, signal.SIGTERM)
for _ in range(40):
    if not proc.exists() or proc.joinpath("stat").read_text().rsplit(")", 1)[1].split()[0] == "Z":
        print(json.dumps({"node": node, "old_worker_pid": pid, "status": "STOPPED"}))
        break
    time.sleep(.25)
else:
    raise TimeoutError(f"Old worker {pid} did not exit normally")
