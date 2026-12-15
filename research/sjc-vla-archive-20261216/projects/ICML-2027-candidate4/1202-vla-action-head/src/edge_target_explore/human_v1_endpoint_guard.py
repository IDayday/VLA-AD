"""Continue the single qualified A window experiment after this conversation ends."""

import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys
from time import sleep

from anchor_explore import read, unchanged
from bc_expand import bind
from human_a_v1_hug_dispatch import native_hug
from human_final_shared_release import freeze as freeze_final
from human_v1_endpoint_closure import AUTHORITY, HOME, NARROW_A, SMOKE, TASK, WOD, gate, maintain, waymo
from human_v1_endpoint_transfer import CANDIDATE

PROGRAM = Path(__file__).resolve()
MAIN = TASK.parents[1] / "compute-pool/pools/main"
POOL_CLI = TASK.parents[1] / "compute-pool/bin/pool"
NODE = "dlc1y655hnd6ohva"
BASE = "c4-e4-human-v1-endpoint-closure"
NARROW_TASK = "c4-e4-human-a-narrow-hug436"
CLOSURE = PROGRAM.with_name("human_v1_endpoint_closure.py")
RELEASE = PROGRAM.with_name("human_final_shared_release.py")
DISPOSITION = HOME / "after-narrow-native-disposition.json"
WATCH = TASK / "runtime/evening-monitor/human-v1-endpoint-operator"


def relative(path):
    return str(path.relative_to(TASK))


def submit(name, group, program, args, cpus, memory, priority, *, depends=(), needs=(), code=(), gpu=False):
    path = MAIN / "tasks" / (name + ".json")
    if path.is_file():
        return
    command = [sys.executable, "-B", "src/edge_cluster/submit.py", name, "--group", group, "--gpus", "16" if gpu else "0",
               "--cpus", str(cpus), "--mem", str(memory), "--priority", str(priority)]
    if gpu:
        command += ["--job", NODE]
    for key in depends:
        command += ["--after", key]
    for key in needs:
        command += ["--require-input", str(key)]
    for key in (program, *code):
        command += ["--code", str(key)]
    command += ["--", "{python}", "-Bu", relative(program), *args]
    subprocess.run(command, cwd=TASK, check=True)


def monitor(label, group, names):
    folder = WATCH / label
    folder.mkdir(parents=True, exist_ok=True)
    reference = TASK / "runtime/evening-monitor/human-shared-anchor-transfer-all"
    for n in ("POOL.json", "bindings", "claims", "invalid", "results", "nodes"):
        link = folder / n
        if not link.is_symlink():
            link.symlink_to(reference / n)
    for n in ("tasks", "events"):
        (folder / n).mkdir(exist_ok=True)
    for task in names:
        name = task + ".json"
        link = folder / "tasks" / name
        if not link.is_symlink():
            link.symlink_to(MAIN / "tasks" / name)
    with (folder / "public-watch.jsonl").open("a") as stream:
        result = subprocess.run([str(POOL_CLI), "--pool", str(folder), "watch", "--group", group, "--poll-seconds", "12",
                                 "--heartbeat-seconds", "240", "--timeout-seconds", "14400"], cwd=TASK, stdout=stream, stderr=subprocess.STDOUT)
    terminal = [read(MAIN / "results" / (task + ".json")) for task in names if (MAIN / "results" / (task + ".json")).is_file()]
    if result.returncode or len(terminal) != len(names) or any(rec["status"] != "COMPLETE" for rec in terminal):
        raise RuntimeError(f"Public facility reported incomplete or failed work for {label}; see {folder}")
    return terminal


def cpu_after_narrow():
    state = gate()
    if state["action"].startswith("stop"):
        unchanged(DISPOSITION, {"predeclared_gate": state, "window_A_external_action": "not_run_by_preregistration"})
        return
    if state["action"] != "admit_one_endpoint_A":
        raise ValueError("The finished prior public job did not leave its complete native scientific proof")
    waymo()
    unchanged(DISPOSITION, {"predeclared_gate": state, "window_A_external_action": "needed_and_WOD_complete", "same_A_waymo": bind(WOD)})


def wait_for_idle_dsw():
    while True:
        usage = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                               text=True, capture_output=True, check=True).stdout
        if not any(line.strip() for line in usage.splitlines()):
            return
        sleep(30)


def final_pair(version, after=None):
    if version == "narrow-A":
        actual = native_hug(NARROW_A)
    else:
        actual = native_hug(CANDIDATE)
    if actual["HD"] < .45:
        return
    freeze_final(version)
    group = BASE + "-delivery-" + version.lower()
    ids = []
    for stage in ("TEST", "NAVHARD", "WOD"):
        job = group + "-" + stage.lower()
        submit(job, group, RELEASE, (version, stage), 9, 88, -19, depends=(after,) if after else (),
               code=(PROGRAM.with_name("human_final_shared_runtime.py"), PROGRAM.with_name("human_time_window_shared_runtime.py")))
        ids.append(job)
    accept = group + "-accept"
    submit(accept, group, RELEASE, (version, "accept"), 4, 26, -19, depends=tuple(ids))
    monitor("exact-" + version.lower(), group, tuple(ids) + (accept,))


def run_guard():
    prefix = BASE + "-predecessor"
    monitor("predecessor-waymo", prefix, (prefix,))
    choice = read(DISPOSITION)
    if choice["window_A_external_action"] == "not_run_by_preregistration":
        narrow = TASK / "runtime/edge-evening/hugsim/corrected_heading_v1" / NARROW_A / "full/complete.json"
        if narrow.is_file() and native_hug(NARROW_A)["HD"] >= .45:
            final_pair("narrow-A")
        return
    if choice["window_A_external_action"] != "needed_and_WOD_complete" or choice["same_A_waymo"] != bind(WOD):
        raise ValueError("The same physical role did not finish the required Waymo scoring")
    now = gate()
    if now["action"].startswith("stop"):
        unchanged(HOME / "HUG-skipped.json", now)
        return
    if now["action"] != "admit_one_endpoint_A":
        raise ValueError("The held external gates are unresolved")
    if not SMOKE.is_file():
        with (HOME / "operator-dsw-device.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            wait_for_idle_dsw()
            with (HOME / "conditional-dsw-engineering.log").open("ab") as log:
                subprocess.run([sys.executable, "-Bu", relative(CLOSURE), "smoke"], cwd=TASK, check=True,
                               env={**os.environ, "CUDA_VISIBLE_DEVICES": "0"}, stdout=log, stderr=subprocess.STDOUT)
    condition = gate()
    if condition["action"].startswith("stop"):
        unchanged(HOME / "HUG-skipped.json", condition)
        return
    if condition["action"] != "admit_one_endpoint_A" or not SMOKE.is_file():
        raise ValueError("No verified real same-A one-card rollout is available")
    ids = (BASE + "-hug436", BASE + "-paired")
    submit(ids[0], BASE, CLOSURE, ("full", "--node", NODE), 80, 345, -15, depends=(prefix, NARROW_TASK),
           needs=(AUTHORITY, WOD, SMOKE), code=(PROGRAM, CLOSURE.with_name("human_endpoint_actor.py"),
                    TASK / "src/edge_evening/hug.py", TASK / "src/edge_hugsim/run.py"), gpu=True)
    submit(ids[1], BASE, CLOSURE, ("report",), 10, 38, -22, depends=(ids[0],),
           code=(PROGRAM, CLOSURE.with_name("human_a_v1_hug_dispatch.py")))
    unchanged(HOME / "guard-formal-registration.json", {"same_physical_policy": bind(AUTHORITY),
              "native_dependencies_and_jobs": ids, "guard": bind(PROGRAM), "node": NODE})
    monitor("window-HUG", BASE, ids)
    if not (HOME / "HUG-skipped.json").is_file():
        final_pair("window-A", ids[1])


def register():
    maintain()
    prefix = BASE + "-predecessor"
    submit(prefix, prefix, PROGRAM, ("cpu-predecessor",), 10, 55, -24, depends=(NARROW_TASK,),
           needs=(AUTHORITY,), code=(CLOSURE, CLOSURE.with_name("human_endpoint_actor.py"), TASK / "src/edge_waymo/run_extension.sh"))
    unchanged(HOME / "guard-registration.json", {"first_public_dependency": prefix, "narrow_native_dependency": NARROW_TASK,
              "public_monitor": str(WATCH), "guard_program": bind(PROGRAM), "single_real_A": CANDIDATE,
              "official_hug_only_after_prior_native_miss_and_dsw_and_Waymo": True})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("register", "cpu-predecessor", "watch-guard"))
    option = parser.parse_args().stage
    if option == "watch-guard":
        with (HOME / "public-operator.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run_guard()
    else:
        {"register": register, "cpu-predecessor": cpu_after_narrow}[option]()
