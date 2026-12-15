"""Pause the three named training ranks after the epoch-one checkpoint is durable."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
from time import monotonic, sleep

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"stage5/code"))
from screen import PROJECT, TRANSIENT, read, retry, write
STAGE=Path(__file__).resolve().parents[1]
from stage5_state import checkpoint_files, wait_for_checkpoint


MAIN = PROJECT.parent / "compute-pool/pools/main"
CONNECT = PROJECT.parent / "bin/dlc-connect"
STEP = 872


def ready(run):
    output = run / "train"
    try:
        accepted = read(output / "epoch-01.json")
        latest = read(output / "resume-ready.json")
    except FileNotFoundError:
        return None
    if latest != accepted:
        return None
    checkpoint = output / f"checkpoint-{STEP}"
    files = wait_for_checkpoint(checkpoint, 48)
    state = read(checkpoint / "trainer_state.json")
    if ((accepted["status"], accepted["world_size"], accepted["step"], accepted["epoch"]) != ("PASS", 48, STEP, 1)
            or (state["global_step"], state["max_steps"], state["epoch"]) != (STEP, 3488, 1)
            or accepted["checkpoint"] != str(checkpoint) or accepted["files"] != files
            or set(files) != set(checkpoint_files(48))):
        raise ValueError(f"The epoch-one resume point did not pass verification: {checkpoint}")
    return accepted


def proc_argv(pid):
    return (Path("/proc") / str(pid) / "cmdline").read_bytes().decode().rstrip("\0").split("\0")


def task_name(attempt, rank):
    return f"edge1210-s6-selected65k-v2-r2-train-r{rank}"


def signal_rank(run, attempt, rank):
    name = task_name(attempt, rank)
    claim = read(MAIN / "claims" / name / "STARTED.json")
    identity = claim["identity"]
    pid = identity["pid"]
    pod = read(attempt / "cluster.json")["pods"][rank]
    if claim["task"] != name or claim["owner"]["node"] != pod or socket.gethostname() != pod:
        raise ValueError(f"Unexpected Pod or public claim for {name}")
    if not ready(run):
        raise ValueError("The complete epoch-one checkpoint is required before signaling a rank")
    try:
        pidfd = os.pidfd_open(pid)
    except ProcessLookupError:
        return {"status": "EXITED", "pid": pid, "task": name}
    try:
        expected = [str(STAGE / "code/node_stage6.py"), "formal", str(attempt), str(rank)]
        stat = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        if stat[0] in ("Z", "X"):
            return {"status": "EXITED", "pid": pid, "task": name}
        if (proc_argv(pid)[-len(expected):] != expected or stat[19] != str(identity["start_ticks"])
                or os.readlink("/proc/self/ns/pid") != identity["pid_namespace"]):
            raise ValueError(f"The running process no longer matches {name}")
        signal.pidfd_send_signal(pidfd, signal.SIGTERM)
    except (ProcessLookupError, FileNotFoundError):
        return {"status": "EXITED", "pid": pid, "task": name}
    finally:
        os.close(pidfd)
    return {"status": "SIGTERM_SENT", "pid": pid, "task": name}


def remaining(attempt):
    launch = str(STAGE / "code/node_stage6.py")
    config = str(attempt / "config")
    pids = []
    for proc in Path("/proc").iterdir():
        if not proc.name.isdecimal():
            continue
        try:
            argv = proc_argv(int(proc.name))
        except (FileNotFoundError, ProcessLookupError, PermissionError, UnicodeDecodeError):
            continue
        if (launch in argv and str(attempt) in argv) or ("--config-path" in argv and config in argv):
            pids.append(int(proc.name))
    return {"status": "CHECKED", "remaining": pids}


def wait_and_pause(run, attempt):
    cluster = read(attempt / "cluster.json")
    if Path(cluster.get("canonical_run",attempt)) != run:
        raise ValueError("The selected training attempt belongs to a different run")
    destination = run / "train/epoch-01-paused.json"
    if destination.exists():
        return read(destination)
    while True:
        try:
            checkpoint = ready(run)
        except OSError as error:
            if error.errno not in TRANSIENT:
                raise
            print(f"Retrying checkpoint lookup after {error!r}", file=sys.stderr, flush=True)
        else:
            if checkpoint is not None:
                break
        sleep(4)

    def pod_action(rank, action):
        job, pod = cluster["job_ids"][rank], cluster["pods"][rank]
        command = [CONNECT, "exec", job, "-o", "json", "--pod", pod, "--timeout", "20s", "--",
                   "/usr/local/bin/python3", "-B", Path(__file__).resolve(), run, attempt, action, str(rank)]
        for trial in range(3):
            try:
                verdict = json.loads(subprocess.check_output(list(map(str, command)), text=True, timeout=35))
                code = verdict.get("Code")
                target = (verdict.get("Target") or {}).get("PodId")
                if (code, verdict.get("RemoteExitCode"), target) == ("Success", 0, pod):
                    return json.loads(verdict["Stdout"])
            except (OSError, ValueError, subprocess.SubprocessError) as error:
                if action == "signal":
                    return dict(status="SIGNAL_UNCONFIRMED", pod=pod, code=type(error).__name__)
                if trial == 2:
                    raise
            else:
                state = verdict.get("ExecutionState")
                if code == "NEEDS_ACKNOWLEDGMENT":
                    raise RuntimeError(f"Pause {action} on {pod} needs the DLC connection acknowledgment")
                if action == "signal" and state not in ("completed", "not_started"):
                    return dict(status="SIGNAL_UNCONFIRMED", pod=pod, code=code)
                if trial == 2 or (action == "signal" and state == "completed"):
                    raise RuntimeError(f"Pause {action} on {pod}: {code} {verdict.get('Stderr', '')}")
            sleep(2)

    with ThreadPoolExecutor(max_workers=3) as pool:
        signaled = list(pool.map(lambda rank: pod_action(rank, "signal"), range(3)))
        deadline = monotonic() + 240
        while monotonic() < deadline:
            paths = [MAIN / "results" / f"{task_name(attempt, rank)}.json" for rank in range(3)]
            if all(path.is_file() for path in paths):
                checked = list(pool.map(lambda rank: pod_action(rank, "verify"), range(3)))
                if all(not row["remaining"] for row in checked):
                    result = dict(**checkpoint, paused_at=datetime.now(timezone.utc).isoformat(),
                                  intentional_stop=True, signaled=signaled, checked=checked,
                                  terminal_statuses=[read(path)["status"] for path in paths])
                    retry(write, destination, result)
                    return result
            sleep(3)
    raise RuntimeError(f"The three ranks did not exit cleanly after the checkpoint: {signaled}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("attempt", type=Path)
    parser.add_argument("action", choices=("watch", "signal", "verify"), default="watch", nargs="?")
    parser.add_argument("rank", type=int, choices=(0, 1, 2), nargs="?")
    args = parser.parse_args()
    run, attempt = args.run.resolve(), args.attempt.resolve()
    if args.action == "watch":
        print(json.dumps(wait_and_pause(run, attempt)), flush=True)
    elif args.action == "signal":
        print(json.dumps(signal_rank(run, attempt, args.rank)), flush=True)
    else:
        print(json.dumps(remaining(attempt)), flush=True)
