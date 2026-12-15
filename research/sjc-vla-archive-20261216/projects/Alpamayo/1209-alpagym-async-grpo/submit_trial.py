"""Submit one coordinated three-node experiment to the public pool."""

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path


PACKAGE = Path(__file__).resolve().parent
POOL = PACKAGE.parents[1] / "compute-pool/bin/pool"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    parser.add_argument("--inventory", type=Path, default=PACKAGE / "evidence/nodes.json")
    parser.add_argument("--after", help="Run name of the preceding three-node job")
    parser.add_argument("--sync", action="store_true")
    parser.add_argument("--local", action="store_true", help="Use one authorized node for an asynchronous diagnostic")
    parser.add_argument("--async-pipeline", action="store_true", help="Enable native replay overlap and frozen prefix reuse")
    parser.add_argument("--async-clip-affinity", action="store_true", help="Enable the clip-affine rollout queue")
    parser.add_argument("--timeout-seconds", type=int, default=2400)
    argv = sys.argv[1:]
    boundary = argv.index("--") if "--" in argv else len(argv)
    a = parser.parse_args(argv[:boundary])
    options = argv[boundary + 1:]
    if not re.fullmatch(r"[a-z0-9_-]+", a.run):
        parser.error("Use a unique lowercase run name")
    if a.timeout_seconds < 1:
        parser.error("Time budget must be positive")
    if a.sync and (a.async_pipeline or a.async_clip_affinity or a.local):
        parser.error("These switches configure asynchronous training")
    if a.async_clip_affinity:
        for flag in ("--shared-rollout-queue", "--rollout-clip-affinity"):
            if flag not in options:
                options.append(flag)
    nodes = json.loads(a.inventory.read_text())
    count = 1 if a.local else 3
    if len(nodes) != count or len({row["pod"] for row in nodes}) != count:
        raise ValueError(f"Provide exactly {count} authorized pod names")
    if any(not re.fullmatch(r"dlc[a-z0-9]+-master-0", row["pod"]) for row in nodes):
        raise ValueError("Invalid pod in inventory")
    members = ",".join(row["pod"] for row in nodes)
    gate = PACKAGE / "work" / f"{a.run}-gate.json"
    code = ["scenes-192.json", "evidence/sync-release.sha256"] if a.sync else [
        "src/run", "src/async_main.py", "src/async_trainer.py", "src/expert_batch.py",
        "src/rollout_layout.py", "src/rollout_dispatch.py", "src/profiles.json",
    ]
    batched = (a.sync and len(options) > 3 and options[3] != "0") or (
        not a.sync and "--rollout-batch-size" in options)
    shared = (a.sync and len(options) > 5 and options[5] == "shared") or (
        not a.sync and "--shared-rollout-queue" in options)
    sync_pipeline = a.sync and len(options) > 9 and options[9] in ("pipeline", "prefix")
    if a.sync and (batched or shared or sync_pipeline):
        code.extend(("src/run-sync", "src/sync_rollout.patch", "src/sync_replay_update.patch",
                     "src/sync_expert_batch.py", "src/expert_batch.py", "src/rollout_layout.py", "src/rollout_dispatch.py"))
    if batched:
        code.append("src/rollout_driver.py")
    lane_options = {"--driver-cpu-threads", "--pin-role-numa", "--renderer-workers", "--profile-rollout-rpc",
                    "--reuse-nonlinear-controller", "--force-gt-frame-cache"}
    if batched or shared or sync_pipeline or a.async_pipeline or lane_options.intersection(options):
        code.append("src/rollout_lane.py")
    if "--reuse-nonlinear-controller" in options:
        code.append("src/warm_controller.py")
    if "--renderer-workers" in options:
        code.extend(("src/render-shared-parallel", "src/parallel_renderer.py"))
    if sync_pipeline or a.async_pipeline or "--batched-replay-overlap" in options:
        code.extend(("src/stream_driver.py", "src/rollout_prefill.py"))
    if "--batch-driver-vision" in options or "--driver-vision-cache-frames" in options:
        code.append("src/vision_batch.py")
    if a.sync and len(options) > 4:
        code.append(options[4])
    if not a.sync:
        manifest = Path(options[options.index("--scenario-file") + 1])
        code.append(str(manifest))
        if "--l3-manifest" in options:
            code.append(options[options.index("--l3-manifest") + 1])
    prerequisite = []
    if a.after:
        prerequisite = [item for i in range(count) for item in ("--after", f"{a.after}-r{i}")]
    environment = ["--env", "ALPAGYM_OVERLAP_REPLAY_WRITE=1", "--env", "ALPAGYM_PREFIX_CACHE_ENTRIES=2"] if a.async_pipeline else []
    for rank, row in enumerate(nodes):
        ident = f"{a.run}-r{rank}"
        script = "sync_baseline.sh" if a.sync else "async_node.sh"
        tail = options if a.sync else [members, *options]
        command = [
            POOL, "submit", "--id", ident, "--group", "alpagym-async-grpo",
            "--priority", "1", "--exclusive", "--gpus", "16", "--cpus", "160",
            "--mem-gb", "1250", "--timeout-seconds", str(a.timeout_seconds),
            "--stall-seconds", str(min(a.timeout_seconds, 1400)),
            "--require-path", f"/tmp/alpagym-1209-allocation/{row['pod']}",
            "--require-status", f"{gate}=START", *prerequisite, *environment,
        ]
        for source in (*code, script, "collect_accelerators.py"):
            command += ["--code", PACKAGE / source]
        subprocess.run([
            *command, "--", "/bin/bash", PACKAGE / script, str(rank), row["pod"], nodes[0]["net0"], a.run,
            *tail,
        ], check=True, stdout=subprocess.DEVNULL)
        print(ident, flush=True)
    with gate.open("x") as stream:
        json.dump({"status": "START"}, stream)


if __name__ == "__main__":
    main()
