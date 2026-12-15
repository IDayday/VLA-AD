"""Benchmark the current transport, tuned sockets and InfiniBand on all three Pods."""

import argparse
import os
from pathlib import Path
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic

from node_entry import TRANSPORTS, ipv4_interface, negotiate, transport_settings, wait_for
from screen import STAGE, read, write


def useful_lines(logfile):
    with logfile.open(errors="replace") as stream:
        keys = ("using network", "net/ib", "net/socket", "ib_disable", "traceback", "failed", "error")
        matching = [row.strip() for row in stream if any(key in row.lower() for key in keys)]
        return matching[:85] + matching[-35:] if len(matching) > 120 else matching


def phase(root, rank, pods, transport, timeout):
    output = root / transport
    deadline = monotonic() + 300
    iface, address = ipv4_interface()
    visible = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    if len(visible) != 16 or len(set(visible)) != 16:
        raise ValueError("Expected sixteen assigned devices on each benchmark Pod")
    write(output / f"ready-rank-{rank}.json", dict(address=address, pod=socket.gethostname()))
    ready = wait_for(output, [f"ready-rank-{i}.json" for i in range(3)], deadline)
    if [item["pod"] for item in ready] != pods:
        raise ValueError("Benchmark Pod assignment changed")
    master = negotiate(output, rank, pods, ready, deadline)
    with TemporaryDirectory(prefix="edge1210-pccl-", dir="/dev/shm") as local:
        env = dict(os.environ, MASTER_ADDR=master["address"], MASTER_PORT=str(master["port"]), TMPDIR=local)
        env.update(transport_settings(transport, iface))
        env.update(PCCL_DEBUG="INFO", PCCL_DEBUG_SUBSYS="INIT,NET", NCCL_DEBUG="INFO", NCCL_DEBUG_SUBSYS="INIT,NET")
        command = [sys.executable, "-B", "-m", "torch.distributed.run", "--nnodes=3", "--nproc-per-node=16",
                   f"--node-rank={rank}", f"--master-addr={master['address']}", f"--master-port={master['port']}",
                   STAGE / "code/collective_probe.py", output / "metrics.json"]
        log = output / f"node-{rank}.log"
        with log.open("w") as stream, subprocess.Popen(list(map(str, command)), env=env,
                                                      stdout=stream, stderr=subprocess.STDOUT) as child:
            try:
                code = child.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                child.terminate()
                try:
                    code = child.wait(timeout=25)
                except subprocess.TimeoutExpired:
                    child.kill()
                    code = child.wait()
        write(output / f"node-{rank}.json", dict(status="PASS" if code == 0 else "FAILED",
              node=pods[rank], exit_code=code, network=useful_lines(log)))
    receipts = wait_for(output, [f"node-{i}.json" for i in range(3)], monotonic() + 60)
    return all(row["status"] == "PASS" for row in receipts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("rank", type=int, choices=(0, 1, 2))
    parser.add_argument("--transports", nargs="+", choices=TRANSPORTS, default=("tcp", "tcp4", "rdma"))
    parser.add_argument("--phase-timeout", type=int, default=180)
    args = parser.parse_args()
    pods = read(args.run / "cluster.json")["pods"]
    if socket.gethostname() != pods[args.rank]:
        raise ValueError("Unintended benchmark Pod")
    for transport in args.transports:
        phase(args.run, args.rank, pods, transport, args.phase_timeout)


if __name__ == "__main__":
    main()
