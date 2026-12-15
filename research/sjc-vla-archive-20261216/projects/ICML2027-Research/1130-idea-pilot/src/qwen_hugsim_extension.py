"""Repeat the frozen HUGSIM forks with RL in the continuation only."""

import argparse
import fcntl
from multiprocessing.connection import Connection
from pathlib import Path
import signal
import socket
import subprocess
import sys
from time import monotonic
import traceback
from unittest.mock import patch

from qwen_cohort import PILOT, digest, read, write_local
import qwen_hugsim as core
from qwen_hugsim_protocol import MANIFEST as ORIGINAL, PREFIX, WINDOW, schedule as original_schedule
from qwen_hugsim_replay import ROOT as REPLAY_ROOT, anchor, run as run_replay, with_replay

EXTENSION = PILOT / "inputs/qwen-hugsim-forks-rl-continuation.json"
ROOT = PILOT / "results/qwen-hugsim-forks-rl-continuation"


def freeze():
    original = read(ORIGINAL)
    value = {**original, "source_fork_manifest": str(ORIGINAL), "source_fork_sha256": digest(ORIGINAL),
             "continuation_head": "rl", "paired_original_continuation_head": "il",
             "run_order": "First continuation seed across all four scenes and both window heads, then the second seed",
             "study_total_expected_arms": original["episodes_expected"] * 2,
             "arms": [{**arm, "continuation_head": "rl"} for arm in original["arms"]]}
    if EXTENSION.is_file():
        if read(EXTENSION) != value:
            raise ValueError("Preserve the frozen HUGSIM extension manifest")
    else:
        write_local(EXTENSION, value)
    print(f"Frozen {len(value['cases'])} scenes / {value['episodes_expected']} RL continuation arms", flush=True)


def extended_schedule(case, arm, step):
    phase, head, noise_seed = original_schedule(case, arm, step)
    if phase == "continuation":
        head = arm["continuation_head"]
    return phase, head, noise_seed


class ExtensionActor(core.Actor):
    def __init__(self, log):
        parent, child = socket.socketpair()
        self.pipe = Connection(parent.detach())
        command = ["bash", str(PILOT / "src/qwen_run.sh"), str(Path(__file__).resolve()), "actor", str(child.fileno())]
        try:
            with child, log.open("x") as output:
                self.worker = subprocess.Popen(command, pass_fds=(child.fileno(),), stdout=output, stderr=subprocess.STDOUT)
            self.device = self.receive("READY", 420)
        except BaseException:
            self.close()
            raise


def run_actor(fd):
    import qwen_hugsim_actor as worker

    with Connection(fd) as pipe, patch.object(worker, "schedule", extended_schedule):
        try:
            worker.serve(pipe, "fork")
        except EOFError:
            pass
        except Exception:
            pipe.send({"status": "FAILED", "error": traceback.format_exc()})
            raise


def run():
    original_receipt = REPLAY_ROOT / "acceptance.json"
    baseline = read(original_receipt)
    manifest = read(EXTENSION)
    if (manifest["source_fork_sha256"] != digest(ORIGINAL) or not baseline["native_identity"]
            or baseline["completed"] != manifest["episodes_expected"]
            or not all(result["passed"] for pairs in baseline["prefix"].values() for result in pairs.values())):
        raise ValueError("The original fork panel must pass its identity and coverage checks")
    original_arms = {(row["case"]["scenario_id"], row["arm"]["arm_id"]): row for row in baseline["episodes"]}
    continuation_seeds = list(dict.fromkeys(arm["continuation_seed"] for arm in manifest["arms"]))
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for interrupt in (signal.SIGINT, signal.SIGTERM):
            signal.signal(interrupt, core.simulator.stop)
        config = {"source_manifest_sha256": digest(ORIGINAL), "original_acceptance_sha256": digest(original_receipt),
                  "extension_manifest_sha256": digest(EXTENSION), "extension_code_sha256": digest(Path(__file__))}
        target = ROOT / "extension-binding.json"
        if target.is_file() and read(target) != config:
            raise ValueError("The extension input or schedule changed")
        write_local(target, config)
        core.configure()
        logs = ROOT / "actor-logs"
        logs.mkdir(exist_ok=True)
        actor = ExtensionActor(logs / f"fork-{len(list(logs.glob('*.log'))):03}.log")
        results = []
        matched = []
        started = monotonic()
        try:
            with patch.object(core, "ROOT", ROOT), patch.object(core, "MANIFEST", EXTENSION), patch.object(core, "schedule", extended_schedule):
                core.binding()
                for tail in continuation_seeds:
                    arms = [arm for arm in manifest["arms"] if arm["continuation_seed"] == tail]
                    for case in manifest["cases"]:
                        for arm in arms:
                            original = original_arms[case["scenario_id"], arm["arm_id"]]
                            with with_replay(actor, [anchor(original, PREFIX + WINDOW)]):
                                row = core.roll(actor, case, arm)
                            with patch.object(core, "PREFIX", PREFIX + WINDOW):
                                gate = core.compare_prefix(original, row)
                            evidence = {"scenario": case["scenario_id"], "arm_id": arm["arm_id"],
                                        "original": original["episode_path"], "extension": row["episode_path"], **gate}
                            pair_root = ROOT / "matched" / case["scenario_id"]
                            write_local(pair_root / (arm["arm_id"] + ".json"), evidence)
                            if not gate["passed"]:
                                raise RuntimeError(f"The original and extension differed before the tail switch: {case['scenario_id']} {arm['arm_id']}")
                            results.append(row)
                            matched.append(evidence)
                            write_local(ROOT / "progress.json", {"completed": len(results), "expected": manifest["episodes_expected"],
                                        "elapsed_s": monotonic() - started, "last_tail_seed": tail, "matched_control": True})
        finally:
            actor.close()
        write_local(ROOT / "acceptance.json", {"completed": len(results), "expected": manifest["episodes_expected"],
                    "matched_original_arms": len(matched), "started_from_original": str(original_receipt),
                    "episodes": results, "matching_prefix_and_window": matched, "elapsed_s": monotonic() - started})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("freeze")
    commands.add_parser("base-replay")
    commands.add_parser("run").add_argument("--resume-after-dsw-window", action="store_true")
    commands.add_parser("actor").add_argument("fd", type=int)
    args = parser.parse_args()
    if args.command == "freeze":
        freeze()
    elif args.command == "base-replay":
        run_replay()
    elif args.command == "actor":
        run_actor(args.fd)
    else:
        if not args.resume_after_dsw_window:
            print("RL continuation is gated before GPU allocation for the main experiment's DSW window.", flush=True)
            raise SystemExit(75)
        run()
