"""Reap only descendants of one already exited, named B23 v1 feedback job."""
import json
import os
from pathlib import Path
import signal
import socket
import sys

pool = Path("/mnt/workspace/compute-pool/pools/main")
task = sys.argv[1]
assert task in {"b23_s0_average_k32_shard0_v1", "b23_s0_ward_k32_shard0_v1"}
claim = pool / "claims" / task
owner = json.loads((claim / "OWNER.json").read_text())
started = json.loads((claim / "STARTED.json").read_text())
live = json.loads((pool / "nodes" / owner["node"] / "LIVE.json").read_text())
assert owner["node"] == socket.gethostname()
assert (claim / "output.log").read_text().find("RuntimeError: Feedback workers failed") >= 0
assert started["node_identity"]["boot"] == Path("/proc/sys/kernel/random/boot_id").read_text().strip()
assert started["node_identity"]["pid_namespace"] == os.readlink("/proc/self/ns/pid")
pgid = int(started["pgid"])
assert not Path(f"/proc/{pgid}").exists(), "leader still exists"
expected = ("COMPUTE_POOL_TASK=" + task).encode()
handles = []
try:
    for p in Path("/proc").iterdir():
        if not p.name.isdecimal():
            continue
        try:
            data = (p / "stat").read_text().rsplit(")", 1)[1].split()
            if int(data[2]) != pgid or int(data[3]) != pgid or data[0] == "Z":
                continue
            handle = os.pidfd_open(int(p.name))
            try:
                assert expected in (p / "environ").read_bytes().split(b"\0")
                handles.append((int(p.name), handle))
            except BaseException:
                os.close(handle)
                raise
        except (FileNotFoundError, ProcessLookupError):
            continue
    for pid, handle in handles:
        try:
            signal.pidfd_send_signal(handle, signal.SIGTERM)
        except ProcessLookupError:
            continue
    print(json.dumps({"task": task, "node": owner["node"], "pgid": pgid,
                      "owned_orphans_signaled": [pid for pid, _ in handles],
                      "observed_node_status": live["status"]}))
finally:
    for _, handle in handles:
        os.close(handle)
