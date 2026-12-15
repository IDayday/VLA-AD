"""Run the frozen World4Scorer evaluation on CPU alongside an owned GPU workload."""

import argparse
from contextlib import suppress
import json
import os
from pathlib import Path
import signal
import subprocess
import sys


HERE = Path(__file__).resolve().parent
TASK = HERE.parents[1]
OUT = TASK / "runtime/edge-proposal-transfer/full/evaluation-v1"
ENV = {"CUDA_VISIBLE_DEVICES": "", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
       "OMP_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1"}


def run_entry(script, *args):
    subprocess.run([sys.executable, "-B", str(script), *args], cwd=TASK,
                   env={**os.environ, **ENV}, check=True)


def run_pipeline():
    evaluator = HERE / "full_eval.py"
    bone = "sft-g2"
    design = OUT / "design" / bone / "complete.json"
    if not design.exists():
        run_entry(evaluator, "panel", bone, "--role", "design")
    run_entry(evaluator, "freeze")
    decision = json.loads((OUT / "confirmation-lock.json").read_text())
    selected = decision["nomination"]["bone"]
    edge = TASK / "runtime/edge_backbone"
    official = OUT / "TEST" / selected / "complete.json"
    if not official.exists():
        run_entry(evaluator, "benchmark", selected, "--role", "TEST", "--features",
                  str(edge / f"{selected}-formal/TEST"), "--plan",
                  str(edge / f"{selected}-formal-priority-plans/TEST/plan.json"))

def command_on(cpus, command):
    return ["taskset", "--cpu-list", ",".join(map(str, cpus)), *command]


def interrupted(signum, _frame):
    raise SystemExit(128 + signum)


def co_run(lanes, gpu_command):
    available = sorted(os.sched_getaffinity(0))
    devices = [value for value in os.getenv("CUDA_VISIBLE_DEVICES", "").split(",") if value]
    if not 2 <= lanes < len(available) or len(devices) != 16 or len(set(devices)) != 16:
        raise ValueError("Combined work needs 16 allocated GPU devices and dedicated CPU affinity for both commands")
    OUT.mkdir(parents=True, exist_ok=True)
    for sig in (signal.SIGHUP, signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, interrupted)
    cpu_command = [sys.executable, "-u", "-B", __file__, "pipeline"]
    with (OUT / "priority-cpu.log").open("ab", buffering=0) as log:
        gpu = subprocess.Popen(command_on(available[:-lanes], gpu_command), cwd=TASK)
        cpu = None
        try:
            try:
                cpu = subprocess.Popen(command_on(available[-lanes:], cpu_command), cwd=TASK,
                                       env={**os.environ, **ENV}, stdout=log, stderr=subprocess.STDOUT,
                                       start_new_session=True)
            except OSError as error:
                print(f"Companion launch failed: {error}", flush=True)
            return gpu.wait()
        finally:
            if cpu is not None and cpu.poll() is None:
                with suppress(ProcessLookupError):
                    os.killpg(cpu.pid, signal.SIGTERM)
                try:
                    cpu.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    with suppress(ProcessLookupError):
                        os.killpg(cpu.pid, signal.SIGKILL)
                    cpu.wait()
            release = {"status": "WORLD_CPU_COWINDOW_RELEASED", "gpu_returncode": gpu.poll(),
                       "companion_cpu_returncode": cpu.poll() if cpu else None,
                       "companion_cpu_lanes": lanes, "companion_log": str(OUT / "priority-cpu.log")}
            marker = OUT / "priority-cpu-window-released.json"
            pending = marker.with_suffix(f".{os.getpid()}.tmp")
            pending.write_text(json.dumps(release, sort_keys=True) + "\n")
            pending.replace(marker)
            print(json.dumps(release, sort_keys=True), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("pipeline", "co-run"))
    parser.add_argument("--cpu-lanes", type=int)
    arguments = sys.argv[1:]
    separator = arguments.index("--") if "--" in arguments else len(arguments)
    args = parser.parse_args(arguments[:separator])
    command = arguments[separator + 1:]
    if args.phase == "pipeline" and not command:
        run_pipeline()
    elif args.phase == "co-run" and command and args.cpu_lanes:
        sys.exit(co_run(args.cpu_lanes, command))
    else:
        parser.error("use pipeline or co-run --cpu-lanes N -- GPU_COMMAND")
