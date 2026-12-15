"""Stop the hung first launch after verifying its public-pool process identity."""

import json
import os
from pathlib import Path
import signal
import socket


TASK = Path(__file__).resolve().parents[1]
IDENT = "edge1210-frozen-vision-joint-a1"
NODE = "dlc1eyurd7t0qa1g-master-0"
CLAIM = TASK.parents[1] / "compute-pool/pools/main/claims" / IDENT


def stat(pid):
    return (Path("/proc") / str(pid) / "stat").read_text().rsplit(")", 1)[1].split()


def main():
    owner = json.loads((CLAIM / "OWNER.json").read_text())
    started = json.loads((CLAIM / "STARTED.json").read_text())
    leader = started["identity"]["pid"]
    if (socket.gethostname() != NODE or owner["node"] != NODE or started["task"] != IDENT
            or str(started["identity"]["start_ticks"]) != stat(leader)[19]
            or (TASK / "runs/train/progress.json").exists()):
        raise RuntimeError("Unexpected target or progress has resumed")

    matches = []
    for proc in Path("/proc").glob("[0-9]*"):
        try:
            pid = int(proc.name)
            if os.getpgid(pid) != started["pgid"]:
                continue
            argv = (proc / "cmdline").read_bytes().split(b"\0")
            if b"torch.distributed.run" in argv and os.fsencode(TASK / "configs") in argv:
                matches.append(pid)
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
    pid, = matches
    with_pidfd = os.pidfd_open(pid)
    try:
        if os.getpgid(pid) != started["pgid"]:
            raise RuntimeError("The verified process changed its process group")
        signal.pidfd_send_signal(with_pidfd, signal.SIGTERM)
    finally:
        os.close(with_pidfd)
    print(json.dumps({"task": IDENT, "node": NODE, "torchrun": pid, "signal": "SIGTERM"}), flush=True)


if __name__ == "__main__":
    main()
