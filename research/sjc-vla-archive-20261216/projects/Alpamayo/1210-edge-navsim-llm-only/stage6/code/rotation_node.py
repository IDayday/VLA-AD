"""Coordinate the independently claimed, Pod-bound training partitions."""

import argparse
import fcntl
import ipaddress
import os
from pathlib import Path
import signal
import socket
import struct
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic, sleep, time

from screen import digest, read, write
STAGE=Path(__file__).resolve().parents[1]


SOCKET_THREADS = {"tcp4": 4, "tcp8": 8, "tcp16": 16, "tcp-eth8": 8}
TRANSPORTS = ("tcp", *SOCKET_THREADS, "rdma", "rdma-no-ro", "rdma-host")


def ipv4_interface():
    routes = [row.split() for row in Path("/proc/net/route").read_text().splitlines()[1:]]
    defaults = [row[0] for row in sorted(routes, key=lambda row: int(row[6])) if row[1] == "00000000"]
    interfaces = ["net0", *defaults, *(name for _, name in socket.if_nameindex())]
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as interface_socket:
        for iface in dict.fromkeys(interfaces):
            try:
                request = struct.pack("256s", iface.encode())
                address = socket.inet_ntoa(fcntl.ioctl(interface_socket, 0x8915, request)[20:24])
            except OSError:
                continue
            ip = ipaddress.ip_address(address)
            if not (ip.is_loopback or ip.is_link_local or ip.is_unspecified):
                return iface, address
    raise RuntimeError(f"No reachable IPv4 candidate interface among {interfaces}")


def wait_for(folder, targets, deadline):
    while monotonic() < deadline:
        failure = next(folder.glob("failed-rank-*.json"), None)
        if failure:
            raise RuntimeError(f"Peer failed: {read(failure)}")
        if all((folder / target).is_file() for target in targets):
            return [read(folder / target) for target in targets]
        sleep(2)
    raise TimeoutError(f"Timed out waiting for {targets}")


def negotiate(folder, rank, members, ready, deadline):
    addresses = [item["address"] for item in ready]
    if len(set(addresses)) != len(addresses):
        raise ValueError("DLC nodes must have distinct reachable IPv4 addresses")
    if rank == 0:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
            server.bind((addresses[0], 0))
            server.listen(2)
            route = dict(address=addresses[0], port=server.getsockname()[1])
            write(folder / "route-probe.json", route)
            active = set()
            server.settimeout(2)
            while active != set(members[1:]) and monotonic() < deadline:
                if next(folder.glob("failed-rank-*.json"), None):
                    raise RuntimeError("Peer failed during route validation")
                try:
                    conn, remote = server.accept()
                except socket.timeout:
                    continue
                with conn:
                    conn.settimeout(3)
                    pod = conn.recv(512).decode()
                    if pod not in members[1:] or addresses[members.index(pod)] != remote[0]:
                        raise ConnectionError(f"Unexpected rendezvous peer {remote[0]} / {pod}")
                    conn.sendall(b"ok")
                    active.add(pod)
            if active != set(members[1:]):
                raise TimeoutError("The three DLC Pods could not reach the rank-zero interface")
        # Pick a separate, currently free port for torchrun. The probe socket
        # had live TCP connections and can remain in TIME_WAIT after close.
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as rendezvous:
            rendezvous.bind((addresses[0], 0))
            final = dict(address=addresses[0], port=rendezvous.getsockname()[1])
        write(folder / "rendezvous.json", final)
    else:
        route, = wait_for(folder, ["route-probe.json"], deadline)
        with socket.create_connection((route["address"], route["port"]), timeout=8,
                                      source_address=(addresses[rank], 0)) as conn:
            conn.sendall(members[rank].encode())
            if conn.recv(8) != b"ok":
                raise ConnectionError("Rank zero did not accept the connectivity probe")
    final, = wait_for(folder, ["rendezvous.json"], deadline)
    return final


def transport_settings(transport, interface):
    settings = {"NCCL_SOCKET_IFNAME": interface, "GLOO_SOCKET_IFNAME": interface,
                "NCCL_IB_DISABLE": "1", "NCCL_DEBUG": "WARN"}
    if transport in SOCKET_THREADS:
        socket_interface = "=eth0" if transport == "tcp-eth8" else interface
        settings.update(PCCL_SOCKET_IFNAME=socket_interface, PCCL_NET="Socket", PCCL_IB_DISABLE="1",
                        PCCL_SOCKET_NTHREADS=str(SOCKET_THREADS[transport]), PCCL_NSOCKS_PERTHREAD="4")
    elif transport in ("rdma", "rdma-no-ro", "rdma-host"):
        settings.update(NCCL_IB_DISABLE="0", PCCL_IB_DISABLE="0", PCCL_SOCKET_IFNAME=interface,
                        PCCL_NET="IB", PCCL_IB_GID_INDEX="1", NCCL_IB_GID_INDEX="1")
        if transport != "rdma":
            settings["PCCL_IB_PCI_RELAXED_ORDERING"] = "0"
        if transport == "rdma-host":
            settings.update(PCCL_NET_GDR_LEVEL="LOC", PCCL_NET_GDR_READ="0")
    elif transport != "tcp":
        raise ValueError(f"Unknown training transport: {transport}")
    return settings


def rank_run(mode, run, rank, members, rendezvous_dir, extra):
    deadline = monotonic() + 30 * 60
    iface, address = ipv4_interface()
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    if len(visible) != 16 or len(set(visible)) != 16:
        raise RuntimeError(f"Expected exactly 16 unique worker device assignments, got {visible}")
    write(rendezvous_dir / f"ready-rank-{rank}.json", dict(
        status="PASS", pod=socket.gethostname(), rank=rank, address=address,
        interface=iface, devices=visible, timestamp=time()))
    ready = wait_for(rendezvous_dir, [f"ready-rank-{i}.json" for i in range(3)], deadline)
    if [row["pod"] for row in ready] != members:
        raise ValueError("Claimed Pod names differ from the submitted rank map")
    master = negotiate(rendezvous_dir, rank, members, ready, deadline)
    transport = os.environ.get("STAGE5_TRANSPORT", "tcp")
    with TemporaryDirectory(prefix="edge1210-stage5-", dir="/dev/shm") as local:
        env = dict(os.environ, NODE_RANK=str(rank), MASTER_ADDR=master["address"],
                   MASTER_PORT=str(master["port"]), STAGE5_NODE_TMPDIR=local)
        env.update(transport_settings(transport, iface))
        command = ["/bin/bash", STAGE / "code/rotation_train.sh", mode, run / read(run / "cluster.json")["config_dirs"][rank], *extra]
        # The worker manages this process tree. On peer failure, terminate the
        # local launcher and let torchrun clean up its own children.
        with subprocess.Popen(command, env=env) as child:
            try:
                while child.poll() is None:
                    if failure := next(rendezvous_dir.glob("failed-rank-*.json"), None):
                        raise RuntimeError(f"Peer failed: {failure}")
                    sleep(5)
                if child.returncode:
                    raise RuntimeError(f"torchrun rank {rank} exited {child.returncode}")
            finally:
                if child.poll() is None:
                    child.terminate()
                    try:
                        child.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        child.kill()
                        child.wait()
    write(rendezvous_dir / f"done-rank-{rank}.json", dict(status="PASS", rank=rank))
    wait_for(rendezvous_dir, [f"done-rank-{i}.json" for i in range(3)], monotonic() + 300)


def stopped(signum, _frame):
    raise InterruptedError(f"Received signal {signum}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("formal", "multicard-smoke"))
    parser.add_argument("run", type=Path)
    parser.add_argument("rank", type=int, choices=(0, 1, 2))
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, stopped)
    signal.signal(signal.SIGINT, stopped)
    cluster = read(args.run / "cluster.json")
    members = cluster["pods"]
    if socket.gethostname() != members[args.rank]:
        raise RuntimeError(f"Rank {args.rank} addressed to the wrong DLC Pod")
    roster = read(args.run / "roster-accepted.json")
    if digest(args.run / "roster.json") != roster["roster_sha256"]:
        raise ValueError("The screened training roster changed after the task was prepared")
    phase = "train"
    try:
        if args.mode == "multicard-smoke":
            phase = "first-epoch"
            rank_run(args.mode, args.run, args.rank, members, args.run / phase,
                     ["callbacks.audit.stop_after_epoch=1"])
            checkpoint = read(args.run / "train/epoch-01.json")["checkpoint"]
            phase = "resume"
            rank_run(args.mode, args.run, args.rank, members, args.run / phase,
                     [f"trainer.resume_from_checkpoint={checkpoint}"])
        else:
            rank_run(args.mode, args.run, args.rank, members, args.run / phase, [])
    except (Exception, KeyboardInterrupt) as error:
        write(args.run / phase / f"failed-rank-{args.rank}.json",
              dict(status="FAILED", rank=args.rank, error=str(error)))
        raise


if __name__ == "__main__":
    main()
