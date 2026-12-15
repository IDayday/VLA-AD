"""Repeat the already registered DSW two-clip serial AlpaSim phase once."""
import argparse
import os
from pathlib import Path
import signal
import socket

from alpasim_contract import digest, pinned_sources, read, task_path, write
from alpasim_parallel_gate import affinity, check_ports, devices_for, load_panel, phase, sample_ppu, utc
from alpasim_run import check_node_runtime, prior_stack


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reference", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--port-base", type=int, default=31264)
    a = ap.parse_args()
    ref, dst = task_path(a.reference), task_path(a.output)
    if (ref.name != "alpasim-parallel-dsw" or dst == ref or not dst.name.startswith("alpasim-parallel-dsw-repeat")
            or dst.exists()):
        raise ValueError("Use the original DSW gate and a fresh, dedicated repeat output")

    completed = read(ref / "complete.json")
    host = read(ref / "host.json")
    orig = read(ref / "serial/allocation.json")
    panel, frozen = load_panel(ref)
    devices = devices_for(1)
    cpus, supervisor = affinity(devices, parallel=False)
    lane = orig["lanes"]["0"]
    if (socket.gethostname() != host["node"] or cpus != [lane["cpus"]] or supervisor != orig["watchdog_cpu_slots"]
            or lane["cases"] != panel["cases"] or devices != [lane["physical_device_mask"]]
            or completed["status"] != "REJECT_CONCURRENCY_REPLAY_DIFFERENCE"
            or a.port_base in range(30400, 31168)):
        raise ValueError("The host, lane, CPUs, case order or port policy differs from the registered repeat")
    if pinned_sources(frozen["policy_module"]) != frozen["source_sha256"] or digest(frozen["checkpoint"]) != frozen["checkpoint_sha256"]:
        raise ValueError("The frozen worker or weights changed")
    check_ports(a.port_base, 1)
    start = sample_ppu(devices)
    if any(start[d]["uuid"] != host["initial"][d]["uuid"] or start[d]["used_mib"] > host["initial"][d]["used_mib"] + 64
           for d in devices):
        raise RuntimeError("Selected PPU is different or an incumbent device consumer is present")
    native, _ = prior_stack()
    abi = check_node_runtime(native, frozen["profile"], frozen["policy_module"], frozen["feature_width"])
    if abi != host["profile"]:
        raise ValueError("The original DSW software ABI must match")
    dst.mkdir(parents=True, exist_ok=False)
    (dst / "panel.json").write_bytes((ref / "panel.json").read_bytes())
    write(dst / "launch-repeat.json", {"status": "SERIAL_REPLAY_SAME_DSW_HOST_AND_PPU", "at_utc": utc(),
          "node": socket.gethostname(), "port_base": a.port_base, "initial_ppu": start,
          "repeat_driver_sha256": digest(Path(__file__)), "reference_gate_sha256": digest(ref / "complete.json"),
          "reference_serial_allocation_sha256": digest(ref / "serial/allocation.json"),
          "panel_sha256": digest(dst / "panel.json"), "cpu": cpus, "supervisor_cpu": supervisor})

    def stop(signum, _frame):
        raise KeyboardInterrupt(f"serial repeat interrupted by {signum}")

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    print(f"Starting frozen serial repeat on {socket.gethostname()} {devices} at port {a.port_base}: {dst}", flush=True)
    phase(dst / "serial", frozen, panel, abi, devices, a.port_base, 1800, 1800, start)


if __name__ == "__main__":
    main()
