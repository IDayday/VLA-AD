"""Compare complete three-Pod communication and checkpoint-resume timing receipts."""

import argparse
import math
from pathlib import Path
import re
from statistics import median

from node_entry import SOCKET_THREADS
from screen import STAGE, read, write


WORK = STAGE / "work/performance"
RECORDS = STAGE / "records/performance"


def network_results():
    configurations = {}
    folders = {"48pccl-gid1": ("tcp", "tcp4", "rdma"), "48pccl-rdma-mr": ("rdma-no-ro", "rdma-host"),
               "48pccl-tcp-tuning": ("tcp8", "tcp16", "tcp-eth8")}
    for folder, transports in folders.items():
        if not (WORK / folder / "start.json").is_file():
            continue
        for transport in transports:
            configurations[transport] = collective_run(WORK / folder / transport, transport)
    candidates = [key for key in configurations if configurations[key]["status"] == "PASS"]
    selected = min(candidates, key=lambda key: configurations[key]["median_seconds"]) if candidates else "tcp"
    record = dict(status="PASS" if candidates else "FALLBACK", selected=selected, configurations=configurations)
    write(RECORDS / "collective-comparison.json", record)
    return record


def collective_run(path, transport):
    if not (path / "metrics.json").is_file():
        log = path / "node-0.log"
        failures = [line.strip() for line in log.read_text(errors="replace").splitlines()
                    if "ibv_reg_mr" in line and "failed" in line] if log.is_file() else []
        return dict(status="FAILED", reason="No complete collective metrics",
                    registration_error=failures[0] if failures else None)
    metrics = read(path / "metrics.json")
    pattern = r"using network Socket" if transport == "tcp" else r"using network IB\b"
    if transport in SOCKET_THREADS:
        pattern = rf"using {SOCKET_THREADS[transport]} threads and 4 sockets per thread"
    verified = []
    for rank in range(3):
        node = read(path / f"node-{rank}.json")
        log = (path / f"node-{rank}.log").read_text(errors="replace")
        if node["status"] == "PASS" and re.search(pattern, log, re.IGNORECASE):
            verified.append(rank)
    return dict(status="PASS" if len(verified) == 3 else "UNVERIFIED", verified_nodes=verified,
                **{k: v for k, v in metrics.items() if k != "status"}, median_seconds=median(metrics["max_rank_seconds"]))


def training_results(trial):
    path = WORK / f"real32-{trial}"
    config = read(path / "start.json")
    original_step = config["checkpoint_step"]
    batch = config.get("global_batch", 96)
    micro_batch = config.get("micro_batch", 1)
    start = original_step * 96 // batch
    accumulation = batch // (48 * micro_batch)
    end_step = start + 32
    steps_per_epoch = math.ceil(593430 / batch)
    sync_pattern = [False] * (accumulation - 1) + [True]
    profile = [read(path / "timing" / f"rank-{rank:02}.json") for rank in range(48)]
    durations = []
    loaders = []
    forwards = []
    local = []
    sync = []
    for rank, receipt in enumerate(profile):
        rows = receipt["rows"]
        if (receipt["rank"] != rank or receipt["world_size"] != 48 or receipt["status"] != "PASS"
                or [row["previous_completed_step"] for row in rows] != list(range(start + 4, start + 28))
                or any(row["synchronized"] != sync_pattern or len(row["backward_ms"]) != accumulation
                       or len(row["forward_ms"]) != accumulation for row in rows)):
            raise ValueError(f"Incorrect measurement coverage for {trial} rank {rank}")
        durations.append([b["start_monotonic"] - a["start_monotonic"] for a, b in zip(rows, rows[1:])])
        loaders.append([row["loader_ms"] for row in rows])
        forwards.extend(value for row in rows for value in row["forward_ms"])
        local.extend(value for row in rows for value in row["backward_ms"][:-1])
        sync.extend(row["backward_ms"][-1] for row in rows)
    audit = read(path / "train/training-audit-08.json")
    state = read(path / "train/trainer_state.json")
    if (audit["status"] != "PASS" or audit["world_size"] != 48 or audit["optimizer_step"] != start + 1
            or state["global_step"] != end_step or state["max_steps"] != 8 * steps_per_epoch):
        raise ValueError(f"Unexpected optimization or resume audit for {trial}")
    critical = [max(step) for step in zip(*durations, strict=True)]
    elapsed = sum(critical) / len(critical)
    peaks = {key: max(receipt[key] for receipt in profile) / 1024**3
             for key in ("peak_allocated_bytes", "peak_reserved_bytes") if all(key in receipt for receipt in profile)}
    return dict(status="PASS", trial=trial, checkpoint_step=original_step, start_step=start, final_step=end_step,
                transport=config["transport"], global_batch=batch, micro_batch=micro_batch,
                gradient_accumulation_steps=accumulation, steps_per_epoch=steps_per_epoch,
                measured_iterations=len(critical), mean_step_seconds=elapsed, median_step_seconds=median(critical),
                samples_per_second=batch / elapsed, estimated_epoch_hours=steps_per_epoch * elapsed / 3600,
                peak_allocated_gib=peaks.get("peak_allocated_bytes"), peak_reserved_gib=peaks.get("peak_reserved_bytes"),
                median_loader_ms=median(x for row in loaders for x in row),
                median_slowest_rank_loader_ms=median(max(step) for step in zip(*loaders, strict=True)),
                median_forward_ms=median(forwards), median_local_backward_ms=median(local),
                median_sync_backward_ms=median(sync))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", nargs="?", choices=("candidate-a2", "candidate-fallback-a2",
                                                       "rdma-chunked", "rdma-staged", "rdma-ring", "rdma-ring-chunked",
                                                       "rdma-packed"))
    args = parser.parse_args()
    if args.candidate is None:
        print(network_results()["selected"])
        return
    baseline = training_results("baseline-a2")
    candidate = training_results(args.candidate)
    improvement = 1 - candidate["mean_step_seconds"] / baseline["mean_step_seconds"]
    meets_ceiling = candidate["estimated_epoch_hours"] <= 4.5
    record = dict(status="PASS" if meets_ceiling else "ABOVE_TARGET", step_time_reduction=improvement,
                  target_epoch_hours=4, ceiling_epoch_hours=4.5, baseline=baseline, candidate=candidate)
    write(RECORDS / "training-comparison.json", record)
    print(record)


if __name__ == "__main__":
    main()
