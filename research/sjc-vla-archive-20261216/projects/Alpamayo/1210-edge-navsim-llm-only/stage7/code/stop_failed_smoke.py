"""Stop only the original, blocked stage-seven smoke allocation."""
import json
import os
from pathlib import Path
import signal
import socket

from poollib.common import process_identity, read

MAIN = Path("/mnt/workspace/compute-pool/pools/main")
TASK = "edge1210-s7-navtrain-b64-smoke16"
claim = MAIN / "claims" / TASK
started = read(claim / "STARTED.json")
owner = read(claim / "OWNER.json")
node = socket.gethostname()
assert owner["node"] == started["owner"]["node"] == node
identity = started["identity"]
pid = identity["pid"]
assert pid == started["pgid"]
if (MAIN / "results" / f"{TASK}.json").exists():
    print(json.dumps({"status": "ALREADY_FINISHED"}))
else:
    fd = os.pidfd_open(pid)
    try:
        assert process_identity(pid) == identity
        assert os.getpgid(pid) == pid
        cmd = Path(f"/proc/{pid}/cmdline").read_bytes().rstrip(b"\0").split(b"\0")
        assert cmd[-2].endswith(b"/stage7/code/campaign_stage7.py") and cmd[-1] == b"smoke16"
        with (claim / "output.log").open("rb") as stream:
            stream.seek(max(0, (claim / "output.log").stat().st_size - (1 << 20)))
            assert b"OSError: [Errno 95] Operation not supported" in stream.read()
        os.killpg(pid, signal.SIGTERM)
    finally:
        os.close(fd)
    print(json.dumps({"status": "SIGNALLED", "node": node, "task": TASK, "pgid": pid}))
