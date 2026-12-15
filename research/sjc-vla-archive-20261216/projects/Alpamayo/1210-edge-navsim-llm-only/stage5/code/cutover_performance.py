"""Retire the original Stage 5 processes after a complete periodic checkpoint."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
from time import monotonic, sleep

from screen import PROJECT, STAGE, read, write
from stage5_state import checkpoint_files, checkpoint_receipt


MAIN = PROJECT.parent / "compute-pool/pools/main"
RUN = STAGE / "runs/40-40-20"
TRIAL = STAGE / "work/performance/48pccl-gid1"
GROUP = "edge1210-mixed-40-40-20"
BENCHMARK = "edge1210-stage5-pccl-ab-gid1"
REMOTE_CONTROL = """
import os
from pathlib import Path
import signal
import socket
import sys

pod, pid, script, root, rank, mode = sys.argv[1:]
pid = int(pid)
if socket.gethostname() != pod or pid <= 1 or os.getpgid(pid) != pid:
    raise RuntimeError('task identity mismatch')
command = Path(f'/proc/{pid}/cmdline').read_bytes().rstrip(b'\\0').decode().split('\\0')
if command[-4:] != [script, 'formal', root, rank]:
    raise RuntimeError('unexpected task command')
if mode == 'stop':
    os.kill(pid, signal.SIGTERM)
print(f'{mode} {pod} {pid}')
"""


def check_checkpoint(step):
    receipt = read(RUN / "train/resume-ready.json")
    folder = RUN / "train" / f"checkpoint-{step}"
    files = checkpoint_receipt(folder, 48)
    if files != receipt["files"]:
        # Another Pod wrote this checkpoint. Refresh sizes if the DSW still
        # holds metadata from when the optimizer file was being written.
        names = checkpoint_files(48)
        sizes = subprocess.check_output(["stat", "--cached=never", "-c", "%s", *[folder / n for n in names]],
                                        text=True)
        files = dict(zip(names, map(int, sizes.splitlines()), strict=True))
    expected = ("PASS", step, 48, 49456, str(folder))
    actual = tuple(receipt[key] for key in ("status", "step", "world_size", "max_steps", "checkpoint"))
    if (actual != expected or files != receipt["files"] or files.keys() != set(checkpoint_files(48))
            or read(folder / "trainer_state.json")["global_step"] != step):
        raise RuntimeError(f"The expected full checkpoint at step {step} is unavailable")
    return receipt


def original_claims():
    cluster = read(RUN / "cluster.json")
    claims = []
    for rank, (job, pod) in enumerate(zip(cluster["job_ids"], cluster["pods"], strict=True)):
        task = f"{GROUP}-r{rank}"
        claim = read(MAIN / "claims" / task / "STARTED.json")
        if (claim["task"], claim["owner"]["node"], claim["owner"]["instance_id"]) != (task, pod, job):
            raise RuntimeError(f"Worker ownership mismatch for {task}")
        if not (MAIN / "tasks" / f"{BENCHMARK}-r{rank}.json").is_file():
            raise RuntimeError(f"Missing benchmark registration for {pod}")
        claims.append((rank, task, job, pod, int(claim["pgid"])))
    return claims


def remote_control(claim, mode):
    rank, task, job, pod, pid = claim
    response = json.loads(subprocess.check_output([
        str(PROJECT.parent / "bin/dlc-connect"), "exec", job, "-o", "json", "--pod", pod,
        "--timeout", "20s", "--", "/usr/local/bin/python3", "-c", REMOTE_CONTROL,
        pod, str(pid), str(STAGE / "code/node_entry.py"), str(RUN), str(rank), mode,
    ], text=True, timeout=45))
    return dict(task=task, pod=pod, pid=pid, code=response["Code"],
                exit_code=response.get("RemoteExitCode"), output=response.get("Stdout"),
                error=response.get("Stderr"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", type=int)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--wait-seconds", type=int, default=0)
    args = parser.parse_args()
    if args.execute:
        deadline = monotonic() + args.wait_seconds
        while read(RUN / "train/resume-ready.json")["step"] < args.step and monotonic() < deadline:
            sleep(2)
        checkpoint = check_checkpoint(args.step)
    claims = original_claims()
    with ThreadPoolExecutor(max_workers=3) as workers:
        checked = list(workers.map(lambda claim: remote_control(claim, "check"), claims))
        if any(row["exit_code"] != 0 for row in checked):
            raise RuntimeError(f"Original processes did not pass identity checks: {checked}")
        print(json.dumps(checked, ensure_ascii=False), flush=True)
        if not args.execute:
            return
        if (TRIAL / "start.json").exists():
            raise RuntimeError("Benchmark was already released")
        progress = read(RUN / "train/progress.json")
        record = dict(status="STOPPING", time=datetime.now(timezone.utc).isoformat(),
                      checkpoint=checkpoint, progress=progress, identity_checks=checked)
        report = STAGE / "records/performance/cutover.json"
        write(report, record)
        stopped = list(workers.map(lambda claim: remote_control(claim, "stop"), claims))
        record["stop_attempts"] = stopped
        write(report, record)
    paths = [MAIN / "results" / f"{claim[1]}.json" for claim in claims]
    deadline = monotonic() + 120
    while not all(path.is_file() for path in paths):
        if monotonic() >= deadline:
            raise TimeoutError("Public pool has not yet retired all three training tasks")
        sleep(2)
    record.update(status="PASS", old_results=[read(path)["status"] for path in paths])
    write(report, record)
    write(TRIAL / "start.json", dict(status="START", checkpoint_step=args.step))
    print(f"Released PCCL trial after complete checkpoint {args.step}", flush=True)


if __name__ == "__main__":
    main()
