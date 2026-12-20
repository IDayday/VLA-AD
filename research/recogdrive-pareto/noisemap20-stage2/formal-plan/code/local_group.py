"""One-node GRPO driver. Local CPU reduction leaves both existing distributed jobs untouched."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import select
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import numpy as np

CAP = 120000


def packet(obj):
    b = json.dumps(obj, allow_nan=False, separators=(",", ":")).encode()
    assert len(b) < CAP
    return b


def receive(sockets, workers, timeout):
    items = [None] * len(workers)
    pending = set(sockets)
    deadline = time.monotonic() + timeout
    while pending:
        ready, _, _ = select.select(list(pending), [], [], 2.0)
        for sock in ready:
            p = sock.recv(CAP)
            if not p:
                raise RuntimeError(f"worker {sockets.index(sock)} disconnected")
            items[sockets.index(sock)] = json.loads(p)
            pending.remove(sock)
        if time.monotonic() > deadline:
            raise TimeoutError([sockets.index(s) for s in pending])
        for j, proc in enumerate(workers):
            if proc.poll() is not None and sockets[j] in pending:
                raise RuntimeError(f"worker {j} exited {proc.returncode}")
    tags = [k[0] for k in items]
    assert len(set(tags)) == 1, tags
    return tags[0], [v[1] for v in items]


def combine(buf):
    # The original local loss divides by 32. Sum unscaled FP32 gradients once.
    buf[-1, :] = buf[0, :]
    for row in buf[1:-1]:
        np.add(buf[-1], row, out=buf[-1])


def coordinate(sockets, workers, loc):
    p = len(sockets)
    tag, initial = receive(sockets, workers, 1800)
    assert tag == "start" and all(t == initial[0] for t in initial)
    n, step, end = initial[0][:3]
    assert n > 0 and 0 <= step <= end
    size = (p + 1) * n * 4
    assert shutil.disk_usage(loc).free > size + 2**30
    buf = np.memmap(loc / "grad", mode="w+", dtype=np.float32, shape=(p + 1, n))
    for sock in sockets:
        assert sock.send(b"true") == 4
    while True:
        tag, rows = receive(sockets, workers, 600)
        if tag == "gradient":
            step += 1
            assert step <= end and all(
                x["step"] == step and x["mask"] == rows[0]["mask"] for x in rows
            )
            combine(buf)
        elif tag in ("snapshot", "finish"):
            assert all(x == rows[0] for x in rows) and rows[0][0] == step
            if tag == "finish":
                assert step == end
        else:
            raise ValueError(tag)
        for j, sock in enumerate(sockets):
            response = packet(rows) if j == 0 and tag == "gradient" else b"true"
            assert sock.send(response) == len(response)
        if tag == "finish":
            break
    del buf
    assert all(w.wait(timeout=180) == 0 for w in workers)


def main(args):
    devices = list(map(int, args.devices.split(",")))
    assert len(devices) in (2, 4, 8) and len(set(devices)) == len(devices)
    assert all(0 <= d < 16 and d % 2 == 0 for d in devices)
    assert os.environ.get("OMP_NUM_THREADS") == "1" and not sys.flags.optimize
    guard = Path(os.environ["R"]) / "code/single_device.sh"
    driver = Path(__file__).resolve().with_name("train_g.py")
    assert guard.exists() and driver.exists()
    procs = []
    sockets = []

    def stop(*_):
        raise KeyboardInterrupt()

    signal.signal(signal.SIGTERM, stop)
    with tempfile.TemporaryDirectory(prefix="grpo-", dir="/dev/shm") as work:
        try:
            for j, d in enumerate(devices):
                own, other = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
                sockets.append(own)
                # Reserve descriptor 9 for the existing single-device lock.
                fd = fcntl.fcntl(other.fileno(), fcntl.F_DUPFD_CLOEXEC, 64)
                other.close()
                argv = [
                    "bash",
                    str(guard),
                    str(d),
                    "--reserve",
                    "nice",
                    "-n",
                    "6",
                    sys.executable,
                    "-Bu",
                    str(driver),
                    str(args.root),
                    args.arm,
                    str(args.epoch),
                    str(args.stop),
                    "--mode",
                    args.mode,
                    "--size",
                    str(len(devices)),
                    "--rank",
                    str(j),
                    "--fd",
                    str(fd),
                    "--buf",
                    work,
                ]
                try:
                    procs.append(
                        subprocess.Popen(argv, pass_fds=(fd,), start_new_session=True)
                    )
                finally:
                    os.close(fd)
            coordinate(sockets, procs, Path(work))
        finally:
            for s in sockets:
                s.close()
            for proc in procs:
                if proc.poll() is None:
                    try:
                        os.killpg(proc.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
            for proc in procs:
                if proc.poll() is None:
                    try:
                        proc.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid, signal.SIGKILL)
                        proc.wait(timeout=30)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("arm", choices=["A", "B", "D0", "FullR"])
    p.add_argument("epoch", type=int)
    p.add_argument("stop", type=int)
    p.add_argument("--mode", choices=["parity", "dry", "formal"], required=True)
    p.add_argument("--devices", required=True)
    main(p.parse_args())
