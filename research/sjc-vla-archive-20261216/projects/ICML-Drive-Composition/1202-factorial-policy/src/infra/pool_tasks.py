"""Submit and monitor this study's tasks on the admitted DLC worker."""

import argparse
from datetime import datetime, timezone
import errno
import json
from pathlib import Path
import re
import subprocess
import time

from run_on_node import ADMISSION, JOB, MARKER, NODE, STUDY


ROOT = Path(__file__).resolve().parents[2]
WORKSPACE = ROOT.parents[1]
POOL = WORKSPACE / "compute-pool"
QUEUE = POOL / "pools/main"
LOGS = ROOT / "logs/infra"
WRAPPER = Path(__file__).with_name("run_on_node.py").resolve()
GROUP = "icml-drive-composition-1202"
TERMINAL = {"COMPLETE", "FAILED", "INVALID", "LOST"}
RETRYABLE = {errno.ESTALE, errno.EIO, errno.EAGAIN, errno.ETIMEDOUT}


def task_id(value):
    if not re.fullmatch(r"[a-z][a-z0-9_-]{0,64}", value):
        raise argparse.ArgumentTypeError("Provide a lowercase task name using letters, digits, hyphens or underscores")
    return f"{GROUP}-{value}"


def load(path):
    for attempt in range(6):
        try:
            return json.loads(path.read_bytes())
        except FileNotFoundError:
            return None
        except OSError as error:
            if attempt == 5 or error.errno not in RETRYABLE:
                raise
            time.sleep(0.1 * 2 ** attempt)


def condition(value):
    path, marker, expected = value.partition("=")
    if not path or not marker or not expected:
        raise argparse.ArgumentTypeError("Use PATH=STATUS for an acceptance dependency")
    if not path.startswith("{workspace}/"):
        path = str(ROOT / path)
    return f"{path}={expected}"


def require_admission():
    admission_dir = STUDY / "monitor"
    admissions = [load(path) for path in admission_dir.glob("admitted-dlc*.json")]
    if admissions != [ADMISSION]:
        raise SystemExit("Routing requires the sole study admission receipt for " + NODE)
    binding = load(QUEUE / "bindings" / f"{NODE}.json")
    if binding is None or (binding["instance_id"], binding["node"], binding["status"]) != (JOB, NODE, "BOUND"):
        raise SystemExit("The authorized node lacks a matching production pool binding")


def submit(args):
    require_admission()
    command = list(args.command)
    if command and command[0] == "--":
        command.pop(0)
    if not command:
        raise SystemExit("Supply the research command after --")
    if args.cpus < 1 or args.mem_gb <= 0:
        raise SystemExit("CPU and memory reservations must be positive")

    argv = [str(POOL / "bin/pool"), "submit", "--id", args.name, "--group", GROUP,
            "--cwd", str(ROOT), "--gpus", str(args.gpus), "--cpus", str(args.cpus),
            "--mem-gb", str(args.mem_gb), "--priority", str(args.priority),
            "--label", "mode=production", "--require-path", str(MARKER),
            "--env", "PYTHONNOUSERSITE=1", "--code", str(WRAPPER)]
    if args.timeout_seconds is not None:
        argv += ["--timeout-seconds", str(args.timeout_seconds)]
    if args.stall_seconds is not None:
        argv += ["--stall-seconds", str(args.stall_seconds)]
    if args.no_fill:
        argv.append("--no-fill")
    for option, values in (("after", args.after), ("require-status", args.require_status),
                           ("code", args.code), ("env", args.env)):
        for value in values:
            argv += [f"--{option}", value]
    argv += ["--", "{python}", "-B", str(WRAPPER), str(args.gpus), *command]

    if args.dry_run:
        print(json.dumps(argv))
        return 0
    receipt = subprocess.run(argv, cwd=ROOT, text=True, stdout=subprocess.PIPE, check=True)
    reported = json.loads(receipt.stdout)
    if reported["id"] != args.name or reported["group"] != GROUP:
        raise SystemExit("The pool returned a different task receipt")
    LOGS.mkdir(parents=True, exist_ok=True)
    with (LOGS / f"{args.name}.submit.json").open("x") as out:
        json.dump({"expected_job": JOB, "expected_node": NODE, "task": reported}, out, indent=2)
        out.write("\n")
    print(receipt.stdout, end="", flush=True)
    return 0


def status(name):
    task_file = QUEUE / "tasks" / f"{name}.json"
    task = load(task_file)
    if task is None or task["group"] != GROUP:
        return {"id": name, "status": "MISSING"}

    claim = QUEUE / "claims" / name
    owner = load(claim / "OWNER.json")
    started = load(claim / "STARTED.json")
    progress = load(claim / "PROGRESS.json")
    terminal = load(QUEUE / "results" / f"{name}.json")
    invalid = load(QUEUE / "invalid" / f"{name}.json")
    item = {"id": name, "status": "QUEUED", "resources": task["resources"]}

    if owner is not None and (owner["instance_id"], owner["node"]) != (JOB, NODE):
        return {**item, "status": "WRONG_NODE", "owner": owner}
    if terminal is not None:
        item.update(status=terminal["status"], terminal=terminal)
    elif invalid is not None:
        item.update(status="INVALID", invalid=invalid)
    elif started is not None:
        item.update(status="RUNNING", started=started["time"], progress=progress)
    elif claim.is_dir():
        item.update(status="CLAIMED_NOT_STARTED")

    if owner is not None:
        item.update(owner=owner, log=str(claim / "output.log"))
    return item


def report(names, poll_seconds=None, timeout_seconds=None):
    last = None
    started = time.monotonic()
    while True:
        items = [status(name) for name in names]
        statuses = {item["status"] for item in items}
        if items != last:
            print(json.dumps({"time": datetime.now(timezone.utc).isoformat(), "tasks": items}), flush=True)
            last = items
        if statuses & ((TERMINAL - {"COMPLETE"}) | {"MISSING", "WRONG_NODE"}):
            return 2
        if statuses == {"COMPLETE"} or poll_seconds is None:
            return 0
        remaining = timeout_seconds - (time.monotonic() - started)
        if remaining <= 0:
            return 3
        time.sleep(min(poll_seconds, remaining))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    verbs = parser.add_subparsers(dest="verb", required=True)
    put = verbs.add_parser("submit")
    for kind in ("status", "watch"):
        inspect = verbs.add_parser(kind)
        inspect.add_argument("names", nargs="+", type=task_id)
        if kind == "watch":
            inspect.add_argument("--poll-seconds", type=float, default=30)
            inspect.add_argument("--timeout-seconds", type=float, required=True)
    put.add_argument("--name", type=task_id, required=True)
    put.add_argument("--gpus", type=int, choices=(0, 16), required=True)
    put.add_argument("--cpus", type=int, required=True)
    put.add_argument("--mem-gb", type=float, required=True)
    put.add_argument("--priority", type=int, default=15)
    put.add_argument("--timeout-seconds", type=float)
    put.add_argument("--stall-seconds", type=float)
    put.add_argument("--no-fill", action="store_true")
    put.add_argument("--dry-run", action="store_true")
    put.add_argument("--after", type=task_id, action="append", default=[])
    put.add_argument("--require-status", type=condition, action="append", default=[])
    for option in ("code", "env"):
        put.add_argument(f"--{option}", action="append", default=[])
    put.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.verb == "submit":
        return submit(args)
    if args.verb == "watch":
        if args.poll_seconds <= 0 or args.timeout_seconds <= 0:
            parser.error("Watch intervals must be positive")
        return report(args.names, args.poll_seconds, args.timeout_seconds)
    return report(args.names)


if __name__ == "__main__":
    raise SystemExit(main())
