"""Submit the two priority lanes and admit the user-authorized DLC workers."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from prepare_annotations import B4, PROJECT, STAGE, write


ROOT = PROJECT.parent
PHASE1 = STAGE.parent
FACILITY = ROOT / "compute-pool"
POOL = FACILITY / "pools/main"
CLI = FACILITY / "bin/pool"
CONNECT = ROOT / "bin/dlc-connect"
RECORDS = STAGE / "records"
GROUPS = {"coc": "edge1210-coc", "plain": "edge1210-plain-resume", "probe": "edge1210-node-probe"}
CANDIDATES = ("dlc19z22h7q4016k", "dlc1jonuvfsbuhmc")
ORIGINAL = "dlc1eyurd7t0qa1g"
MARKER = "/dev/shm/alpamayo-1210-campaign-eligible"
PAUSED = PHASE1 / "records/phase1-paused.json"
COC_COMPLETE = RECORDS / "complete.json"
PLAIN_ADMISSION = RECORDS / "plain-admission.json"
FIXED_PROTOCOL = STAGE / "configs/fixed-epochs.json"

sys.path.insert(0, str(FACILITY))
from poollib.common import age, read


def submit(task, group, priority, action, epoch, requires, *, node=None, marker=MARKER, variant="coc", fixed=False):
    definition = POOL / "tasks" / f"{task}.json"
    if definition.exists():
        return task
    files = [STAGE / "code" / name for name in ("stage2_job.py", "run.sh", "train.sh", "environment.sh",
             "configure.py", "coc_checks.py", "coc_data.py", "prepare_annotations.py", "verify_devices.py", "continuation.py")]
    files += [PHASE1 / "code" / name for name in ("campaign.py", "environment.sh", "joint.py", "evaluate.py",
             "generation.py", "score_stream.py", "verify_frozen.py")]
    files += [STAGE / "data" / name for name in ("train-coc.json", "tune-coc-holdout.json")]
    files += [STAGE / "configs/coc.yaml", PHASE1 / "configs/joint.yaml", B4 / "selection/index/accepted.json"]
    if fixed:
        files += [FIXED_PROTOCOL, STAGE / "code/fixed_job.py", STAGE / "code/run_fixed.sh"]
    cmd = [CLI, "submit", "--id", task, "--group", group, "--priority", str(priority), "--exclusive",
           "--gpus", "16", "--cpus", "160", "--mem-gb", "1380", "--cwd", STAGE,
           "--require-path", marker, "--label", "mode=production", "--stall-seconds", "1800"]
    for path, state in requires:
        cmd += ["--require-status", f"{path}={state}"]
    for file in files:
        cmd += ["--code", file]
    launcher = "run_fixed.sh" if fixed else "run.sh"
    cmd += ["--", "/bin/bash", STAGE / "code" / launcher, action, str(epoch), "--variant", variant]
    if node:
        cmd += ["--node", node]
    result = subprocess.run(list(map(str, cmd)), check=True, capture_output=True, text=True)
    folder = RECORDS / "queue"
    folder.mkdir(parents=True, exist_ok=True)
    write(folder / f"{task}.json", json.loads(result.stdout))
    print(json.dumps({"submission": task, "priority": priority, "action": action, "epoch": epoch}), flush=True)
    return task


def queue_fixed(variant):
    root = STAGE if variant == "coc" else PHASE1
    records = root / "records"
    group = GROUPS[variant]
    plan = read(FIXED_PROTOCOL)
    intake = [(PAUSED, "PAUSED"), (records / "dsw-accepted.json", "PASS")]
    train_priority, eval_priority = (2, 1) if variant == "coc" else (20, 21)
    if variant == "plain":
        intake.append((PLAIN_ADMISSION, "OPEN"))
    for epoch in range(plan["legacy_through"][variant] + 1, plan["epochs"] + 1):
        submit(f"{group}-fixed-train-e{epoch:02}", group, train_priority, "train", epoch,
               intake + [(records / f"train-ready-{epoch - 1:02}.json", "PASS")], variant=variant, fixed=True)
        submit(f"{group}-fixed-navtest-e{epoch:02}", group, eval_priority, "navtest", epoch,
               intake + [(records / f"train-ready-{epoch:02}.json", "PASS")], variant=variant, fixed=True)


def queue_plain():
    queue_fixed("plain")


def pod_marker(job, marker):
    pod = f"{job}-master-0"
    command = [CONNECT, "exec", job, "-o", "json", "--pod", pod, "--timeout", "30s", "--",
               "/bin/sh", "-c", 'set -eu; test "$(hostname)" = "$1"; umask 022; touch "$2"; test -r "$2"',
               "mark-node", pod, marker]
    response = json.loads(subprocess.check_output(list(map(str, command)), text=True))
    if response["Code"] != "Success" or response["RemoteExitCode"] != 0:
        raise RuntimeError(f"Node {job} could not be marked: {response['Code']} {response.get('Message')}")
    return response


def adopt(job):
    task = f"{GROUPS['probe']}-{job}"
    if (POOL / "tasks" / f"{task}.json").is_file():
        return
    sys.path.insert(0, str(ROOT / "dlc-job-monitor"))
    from wait_for_jobs import get_job

    cloud = get_job(os.environ["REGION"], job, 10)
    if cloud["JobId"] != job or cloud["Status"] != "Running":
        return
    pod = f"{job}-master-0"
    folder = POOL / "nodes" / pod
    if not (folder / "HELLO.json").is_file() or not (folder / "LIVE.json").is_file():
        print(json.dumps({"waiting_worker_preflight": pod}), flush=True)
        return
    hello, live = (read(folder / name) for name in ("HELLO.json", "LIVE.json"))
    if hello["node"] != pod or hello["instance_id"] != job or live["instance_id"] != job or age(live["time"]) > 120:
        raise RuntimeError(f"Wrong identity or stale heartbeat for {job}")
    if len(hello["devices"]) != 16 or hello["cpu_count"] < 161 or hello["memory_gb"] < 1381:
        raise RuntimeError(f"The available resource size does not support the requested watermarks: {job}")
    parent = read(PHASE1 / "records/cloud-config.json")
    worker, = [spec for spec in cloud["JobSpecs"] if spec["Type"] == "Worker"]
    image_matches_reference = worker["Image"] == parent["JobSpecs"][0]["Image"]
    mounts = {item["MountPath"] for item in cloud["DataSources"]}
    if not {"/mnt/workspace", "/mnt/LLM_weight", "/mnt/data"}.issubset(mounts):
        raise RuntimeError(f"Missing project mounts on {job}")
    marker = f"/dev/shm/alpamayo-1210-probe-{job}"
    pod_marker(job, marker)
    binding = POOL / "bindings" / f"{pod}.json"
    existing = read(binding) if binding.is_file() else None
    if not existing or existing["status"] != "BOUND" or existing["fingerprint"] != hello["fingerprint"]:
        subprocess.run([CLI, "bind", "--job-id", job, "--node", pod,
                        "--reserve-cpus", "1", "--reserve-mem-gb", "1"], check=True, capture_output=True)
        existing = read(binding)
    if existing["instance_id"] != job or existing["fingerprint"] != hello["fingerprint"]:
        raise RuntimeError(f"Unexpected binding for {job}")
    write(RECORDS / f"node-bound-{job}.json", dict(status="BOUND", job=job, pod=pod, image=worker["Image"],
                   image_matches_reference=image_matches_reference,
                   mounts=sorted(mounts), live_time=live["time"], binding=existing))
    submit(task, GROUPS["probe"], 0, "probe", 0, [(RECORDS / "dsw-accepted.json", "PASS")],
           node=job, marker=marker)


def finalize_coc():
    if COC_COMPLETE.is_file():
        return
    through = read(FIXED_PROTOCOL)["epochs"]
    required = [RECORDS / f"navtest-epoch-{epoch:02}.json" for epoch in range(1, through + 1)]
    if not all(path.is_file() for path in required):
        return
    results = [read(path) for path in required]
    for epoch, row in enumerate(results, start=1):
        if (row["epoch"], row["status"], row["coverage"], row["seed"]) != (epoch, "PASS", 12146, 20261121):
            raise RuntimeError(f"Unexpected CoC NAVTEST receipt for epoch {epoch}")
    group = GROUPS["coc"]
    submit(f"{group}-fixed-native-e{through:02}", group, 3, "coc", through,
           [(PAUSED, "PAUSED"), (RECORDS / f"navtest-epoch-{through:02}.json", "PASS")])
    groups = [RECORDS / "native-coc-release.json", RECORDS / f"native-coc-epoch-{through:02}.json"]
    if not all(path.is_file() for path in groups):
        return
    native = [read(path) for path in groups]
    if any(row["holdout_count"] != 28 or row["status"] not in ("PASS", "NO_VALID_COC") for row in native):
        raise RuntimeError("CoC held-out diagnostics have incorrect coverage")
    write(COC_COMPLETE, dict(status="PASS", completed_at=datetime.now(timezone.utc).isoformat(),
                             terminal_epoch=through, protocol=str(FIXED_PROTOCOL), navtest=results,
                             diagnostic=[str(path) for path in groups]))
    print(json.dumps({"coc": "PASS", "terminal_epoch": through, "plain_gate": str(COC_COMPLETE)}), flush=True)


def admitted_nodes():
    eligible = []
    for job in (ORIGINAL, *CANDIDATES):
        acceptance = (RECORDS / "original-node-admission.json" if job == ORIGINAL else
                      RECORDS / f"node-acceptance-{job}.json")
        pod = f"{job}-master-0"
        try:
            proof = read(acceptance)
            binding = read(POOL / "bindings" / f"{pod}.json")
            hello = read(POOL / "nodes" / pod / "HELLO.json")
            live = read(POOL / "nodes" / pod / "LIVE.json")
        except FileNotFoundError:
            continue
        expected = "READY" if job == ORIGINAL else "PASS"
        if (proof["status"] == expected and binding["status"] == "BOUND"
                and binding["instance_id"] == hello["instance_id"] == live["instance_id"] == job
                and binding["fingerprint"] == hello["fingerprint"] and len(hello["devices"]) == 16
                and live["status"] in ("READY_IDLE", "COMPUTING") and age(live["time"]) <= 120):
            eligible.append(job)
    return eligible


def admission(paused, coc_complete, nodes):
    if not paused:
        return "WAITING", "checkpoint_pending"
    if coc_complete:
        return "OPEN", "coc_complete"
    if len(nodes) >= 2:
        return "OPEN", "multiple_accepted_nodes"
    return "WAITING", "single_node_prioritizes_coc"


def refresh_plain_gate():
    ready = admitted_nodes()
    finished = COC_COMPLETE.is_file() and read(COC_COMPLETE)["status"] == "PASS"
    state, reason = admission(PAUSED.is_file(), finished, ready)
    result = dict(status=state, reason=reason, eligible_jobs=ready)
    try:
        previous = read(PLAIN_ADMISSION)
    except FileNotFoundError:
        previous = {}
    if any(previous.get(key) != value for key, value in result.items()):
        write(PLAIN_ADMISSION, dict(**result, checked_at=datetime.now(timezone.utc).isoformat()))
        print(json.dumps({"plain_admission": result}), flush=True)


def watch_handoff():
    from publish_report import BENCHMARKS, NATIVE, render

    queue_fixed("coc")
    queue_plain()
    vit = PHASE1 / "stage3"
    last = None
    while True:
        if PAUSED.is_file():
            queue_plain()
        for job in CANDIDATES:
            if (POOL / "nodes" / f"{job}-master-0" / "HELLO.json").is_file():
                try:
                    adopt(job)
                except (OSError, RuntimeError, subprocess.SubprocessError) as error:
                    print(json.dumps({"node_adoption_attention": job, "error": str(error)}), flush=True)
        finalize_coc()
        refresh_plain_gate()
        vit_complete = not vit.is_dir() or (vit / "records/complete.json").is_file()
        native_complete = not NATIVE.is_dir() or (NATIVE / "records/complete.json").is_file()
        bench_complete = not BENCHMARKS.is_dir() or (BENCHMARKS / "records/complete.json").is_file()
        state = tuple(p.name for p in sorted((PHASE1 / "records").glob("navtest-epoch-*.json"))) + (
            "coc", *[p.name for p in sorted(RECORDS.glob("navtest-epoch-*.json"))],
            *[p.name for p in sorted(RECORDS.glob("native-coc-*.json"))],
            COC_COMPLETE.is_file(), vit_complete, native_complete, bench_complete,
        )
        if state != last:
            counts = render()
            print(json.dumps({"plain_epochs": counts[0], "coc_epochs": counts[1], "native_receipts": counts[2]}), flush=True)
            last = state
            if (counts[0] == read(FIXED_PROTOCOL)["epochs"] and COC_COMPLETE.is_file() and counts[2] == 2
                    and vit_complete and native_complete and bench_complete):
                return
        time.sleep(60)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("watch", "arm-original", "adopt", "queue-coc", "queue-plain", "finalize-coc"))
    parser.add_argument("--node", choices=CANDIDATES)
    args = parser.parse_args()
    if args.operation == "adopt":
        if not args.node:
            parser.error("--node is required for adopt")
        adopt(args.node)
    elif args.operation == "arm-original":
        result = pod_marker(ORIGINAL, MARKER)
        write(RECORDS / "original-node-admission.json", dict(status="READY", job=ORIGINAL, marker=MARKER,
              time=datetime.now(timezone.utc).isoformat(), target=result["Target"]))
    else:
        {"watch": watch_handoff, "queue-coc": lambda: queue_fixed("coc"), "queue-plain": queue_plain,
         "finalize-coc": finalize_coc}[args.operation]()


if __name__ == "__main__":
    main()
