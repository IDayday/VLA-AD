"""Hold the stage-one coordinator until its in-flight epoch has saved and exited."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import socket


TASK = Path(__file__).resolve().parents[1]
TASK_ID = "edge1210-frozen-vision-joint-a2"
NODE = "dlc1eyurd7t0qa1g-master-0"
CLAIM = TASK.parents[1] / "compute-pool/pools/main/claims" / TASK_ID
EPOCH_STEPS = 1317


def read(path):
    return json.loads(path.read_text())


def stat(pid):
    return (Path("/proc") / str(pid) / "stat").read_text().rsplit(")", 1)[1].split()


def checkpoint(epoch):
    target = TASK / "runs/train" / f"checkpoint-{epoch * EPOCH_STEPS}"
    names = ("model.safetensors", "optimizer.pt", "scheduler.pt", "trainer_state.json", "config.json",
             "tokenizer.json", *(f"rng_state_{rank}.pth" for rank in range(16)))
    sizes = {}
    for name in names:
        f = target / name
        if not f.is_file() or not f.stat().st_size:
            return None
        sizes[name] = f.stat().st_size
    state = read(target / "trainer_state.json")
    if (state["global_step"], state["epoch"], state["max_steps"]) != (epoch * EPOCH_STEPS, float(epoch), 4 * EPOCH_STEPS):
        raise RuntimeError(f"Unexpected checkpoint metadata: {target}")
    return dict(checkpoint=str(target), optimizer_step=state["global_step"], bytes=sizes)


def running_children(group, leader):
    processes = []
    for handle in Path("/proc").glob("[0-9]*/stat"):
        pid = int(handle.parent.name)
        if pid == leader:
            continue
        try:
            values = stat(pid)
            if int(values[2]) == group and values[0] not in ("Z", "X"):
                processes.append(pid)
        except (FileNotFoundError, ProcessLookupError):
            continue
    return processes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("arm", "finish"))
    parser.add_argument("epoch", type=int, choices=range(1, 5))
    args = parser.parse_args()
    started = read(CLAIM / "STARTED.json")
    owner = read(CLAIM / "OWNER.json")
    leader = started["identity"]["pid"]
    current = stat(leader)
    argv = (Path("/proc") / str(leader) / "cmdline").read_bytes().split(b"\0")
    if (socket.gethostname() != NODE or owner["node"] != NODE or started["task"] != TASK_ID
            or current[19] != str(started["identity"]["start_ticks"]) or os.getpgid(leader) != started["pgid"]
            or os.fsencode(TASK / "code/campaign.py") not in argv):
        raise RuntimeError("The live process is not the named stage-one campaign")
    snapshot = read(TASK / "records/live.json")
    if snapshot["epoch"] != args.epoch or snapshot["status"] != "TRAIN":
        raise RuntimeError(f"Stage changed before the pause was secured: {snapshot}")
    report = dict(task=TASK_ID, node=NODE, coordinator_pid=leader, epoch=args.epoch,
                  time=datetime.now(timezone.utc).isoformat())

    pidfd = os.pidfd_open(leader)
    try:
        if args.operation == "arm":
            if current[0] not in ("T", "t"):
                signal.pidfd_send_signal(pidfd, signal.SIGSTOP)
            report.update(status="ARMED")
        else:
            if current[0] not in ("T", "t"):
                raise RuntimeError("The campaign coordinator is not held at the checkpoint boundary")
            saved = checkpoint(args.epoch)
            children = running_children(started["pgid"], leader)
            if not saved or children:
                report.update(status="TRAINING_OR_SAVING", active_children=len(children))
            else:
                signal.pidfd_send_signal(pidfd, signal.SIGTERM)
                signal.pidfd_send_signal(pidfd, signal.SIGCONT)
                report.update(status="CHECKPOINT_SAVED_CAMPAIGN_PAUSED", **saved)
    finally:
        os.close(pidfd)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
