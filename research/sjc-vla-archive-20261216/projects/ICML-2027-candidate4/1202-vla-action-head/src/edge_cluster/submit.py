"""Submit a new candidate4 task to the authorized edge DLC workers."""

import argparse
import json
import subprocess
import sys

from node import JOBS, MARKERS, TASK, publish


def pool_command(args, command):
    node = TASK / "src" / "edge_cluster" / "node.py"
    pool = TASK.parents[1] / "compute-pool" / "bin" / "pool"
    argv = [str(pool), "submit", "--id", args.id, "--group", args.group,
            "--gpus", str(args.gpus), "--cpus", str(args.cpus), "--mem-gb", str(args.mem_gb),
            "--priority", str(args.priority), "--cwd", str(TASK), "--label", "mode=production",
            "--require-path", str(MARKERS / "admitted"), "--code", str(node)]
    for dependency in args.after:
        argv.extend(["--after", dependency])
    for path in args.code:
        argv.extend(["--code", path])
    for path in args.require_input:
        location = (TASK / path).resolve()
        if not location.is_relative_to(TASK):
            raise ValueError("A project input receipt must belong to this task")
        argv.extend(["--require-path", str(location)])
    if args.job:
        argv.extend(["--require-path", str(MARKERS / args.job)])
    argv.extend(["--", "{python}", "-B", str(node), "run"])
    if args.job:
        argv.extend(["--job", args.job])
    return [*argv, "--", *command]


def main():
    parser = argparse.ArgumentParser(description=__doc__, usage="%(prog)s ID [options] -- COMMAND [ARG ...]")
    parser.add_argument("id")
    parser.add_argument("--group", default="c4-vla1202-edge")
    parser.add_argument("--job", choices=JOBS)
    parser.add_argument("--gpus", type=int, choices=(0, 16), required=True)
    parser.add_argument("--cpus", type=int, required=True)
    parser.add_argument("--mem-gb", "--mem", type=float, required=True)
    parser.add_argument("--priority", type=int, default=10)
    parser.add_argument("--after", action="append", default=[])
    parser.add_argument("--code", action="append", default=[], help="Additional source file relative to the task directory")
    parser.add_argument("--require-input", action="append", default=[], help="Wait in the public queue for a task-local input receipt")
    options, separator, command = split_command(sys.argv[1:])
    args = parser.parse_args(options)
    if not separator or not command:
        parser.error("expected a command after --")
    output = subprocess.check_output(pool_command(args, command), text=True)
    submission = json.loads(output)
    folder = TASK / "records" / "edge-cluster" / "tasks"
    folder.mkdir(exist_ok=True, parents=True)
    publish(folder / f"{submission['id']}.json", output)
    print(output, end="")


def split_command(argv):
    if "--" not in argv:
        return argv, False, []
    separator = argv.index("--")
    return argv[:separator], True, argv[separator + 1:]


if __name__ == "__main__":
    main()
