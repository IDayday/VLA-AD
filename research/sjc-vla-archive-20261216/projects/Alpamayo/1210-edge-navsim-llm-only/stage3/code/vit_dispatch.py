"""Release the ViT campaign when either existing group has finished NAVTEST."""

import json
import os
from pathlib import Path
import subprocess
import time

from dispatch import CLI, MARKER, POOL, STAGE
from prepare_annotations import B4, write
from poollib.common import Pool, read, stamp
from poollib.monitor import snapshot
from vit_job import CONFIG, EPOCHS, GROUP, RECORDS, ROOT, SEED, STEPS_PER_EPOCH


READY = RECORDS / "group-ready.json"
COMPLETE = RECORDS / "complete.json"
EVALUATION = ROOT / "native-eval.json"
FOLLOWUP_ADMISSION = ROOT.parent / "stage4/records/g2-evaluation-admission.json"
PAUSE = RECORDS / "paused-training-handoff/manifest.json"
PAUSED = RECORDS / "paused-training-handoff/checkpoint-accepted.json"


def scores(records, limit):
    rows = []
    for epoch in range(1, limit + 1):
        path = records / f"navtest-epoch-{epoch:02}.json"
        if not path.is_file():
            return None
        row = read(path)
        if (row["status"], row["epoch"], row["coverage"], row["seed"]) != ("PASS", epoch, 12146, SEED):
            raise RuntimeError(f"Unexpected NAVTEST receipt: {path}")
        rows.append(row)
    return rows


def release():
    if READY.is_file():
        return
    completed = []
    for name, records in (("plain", STAGE.parent / "records"), ("coc", STAGE / "records")):
        if scores(records, 8) is not None:
            completed.append(name)
    if completed:
        write(READY, dict(status="PASS", completed_groups=completed, checked_at=stamp()))


def submit(task, priority, action, epoch, requires):
    if (POOL / "tasks" / f"{task}.json").is_file():
        return
    sources = [CONFIG, *(ROOT / "code" / name for name in ("run.sh", "environment.sh", "vit_job.py", "vit_joint.py"))]
    sources += [STAGE / "code" / name for name in ("stage2_job.py", "environment.sh", "coc_data.py", "coc_checks.py",
                                                   "continuation.py", "prepare_annotations.py")]
    sources += [STAGE.parent / "code" / name for name in ("environment.sh", "campaign.py", "joint.py", "evaluate.py",
                                                          "generation.py", "score_stream.py", "verify_frozen.py")]
    sources += [STAGE / "configs/coc.yaml", STAGE / "data/train-coc.json", STAGE / "data/tune-coc-holdout.json",
                B4 / "selection/index/accepted.json"]
    if action == "native-navtest":
        sources += [EVALUATION, ROOT / "code/run_native_navtest.sh", ROOT / "code/g2_native_navtest.py",
                    STAGE / "native-navtest/code/reeval_job.py", STAGE / "native-navtest/code/generation.py"]
        sources += [B4 / "selection/code" / name for name in ("generation.py", "run_evaluation.py", "visuals.py")]
    command = [CLI, "submit", "--id", task, "--group", GROUP, "--priority", str(priority), "--exclusive",
               "--gpus", "16", "--cpus", "160", "--mem-gb", "1380", "--cwd", ROOT,
               "--require-path", MARKER, "--label", "mode=production", "--stall-seconds", "1800"]
    for path in requires:
        command += ["--require-status", f"{path}=PASS"]
    for path in sources:
        command += ["--code", path]
    if action == "native-navtest":
        command += ["--", "/bin/bash", ROOT / "code/run_native_navtest.sh", str(epoch)]
    else:
        command += ["--", "/bin/bash", ROOT / "code/run.sh", action, str(epoch)]
    result = subprocess.run(list(map(str, command)), check=True, capture_output=True, text=True)
    directory = RECORDS / "queue"
    directory.mkdir(parents=True, exist_ok=True)
    write(directory / f"{task}.json", json.loads(result.stdout))


def queue():
    protocol = read(CONFIG)
    smoke = ROOT / protocol["dsw_receipt"]
    if protocol["epochs"] != EPOCHS or read(smoke)["train_projector"] != protocol["train_projector"]:
        raise RuntimeError("The DSW receipt does not match the chosen training scope")
    native_smoke = RECORDS / "dsw-native-epoch-01.json"
    native_protocol = read(EVALUATION)
    smoke_score = read(native_smoke)
    if (smoke_score["status"], smoke_score["coverage"], smoke_score["protocol"]) != ("PASS", 3, native_protocol["protocol"]):
        raise RuntimeError("The G2 native CoC NAVTEST smoke has not passed")
    required = [READY, smoke]
    pause_at = read(PAUSE)["stop_after_epoch"] if PAUSE.is_file() else EPOCHS
    eval_priority = read(PAUSED)["resume_priority"] - 1 if PAUSED.is_file() else 20
    for epoch in range(1, EPOCHS + 1):
        previous = [RECORDS / f"train-ready-{epoch - 1:02}.json"] if epoch > 1 else []
        if epoch <= pause_at:
            submit(f"{GROUP}-train-e{epoch:02}", 5, "train", epoch, required + previous)
        scoring = required + [RECORDS / f"dsw-native-epoch-{epoch:02}.json", RECORDS / f"train-ready-{epoch:02}.json"]
        if epoch > 1 and FOLLOWUP_ADMISSION.is_file():
            submit(f"{GROUP}-native-navtest-released-e{epoch:02}", eval_priority, "native-navtest", epoch,
                   scoring + [FOLLOWUP_ADMISSION])
        else:
            submit(f"{GROUP}-native-navtest-e{epoch:02}", 4, "native-navtest", epoch, scoring)
    submit(f"{GROUP}-holdout-e{EPOCHS:02}", 6, "coc", EPOCHS,
           required + [RECORDS / f"navtest-epoch-{EPOCHS:02}.json"])


def resume_after_checkpoint():
    if not PAUSE.is_file():
        return
    instruction = read(PAUSE)
    epoch = instruction["stop_after_epoch"]
    previous = RECORDS / f"train-ready-{epoch:02}.json"
    result = POOL / "results" / f"{instruction['running']}.json"
    if not previous.is_file() or not result.is_file() or read(result)["status"] != "COMPLETE":
        return
    if not PAUSED.is_file():
        readiness = read(previous)
        dest = Path(readiness["checkpoint"])
        state = read(dest / "trainer_state.json")
        if (readiness["status"], state["epoch"], state["global_step"], state["max_steps"]) != (
                "PASS", epoch, epoch * STEPS_PER_EPOCH, EPOCHS * STEPS_PER_EPOCH):
            raise RuntimeError(f"Unexpected G2 pause checkpoint: {dest}")
        files = ["model.safetensors", "optimizer.pt", "scheduler.pt", "trainer_state.json", "config.json", "tokenizer.json",
                 *(f"rng_state_{rank}.pth" for rank in range(16))]
        sizes = {}
        for name in files:
            with (dest / name).open("rb") as stream:
                sizes[name] = os.fstat(stream.fileno()).st_size
        if not all(sizes.values()):
            raise RuntimeError(f"Incomplete optimizer or model state for pause: {dest}")
        tasks = snapshot(Pool(POOL), None, 180)["tasks"]
        priorities = [task["priority"] for task in tasks if task["status"] in {
            "QUEUED", "WAITING_DEPENDENCY", "RUNNING", "CLAIMED_NOT_STARTED"
        }]
        priority = max(1000, max(priorities, default=0) + 1)
        write(PAUSED, dict(status="PASS", phase="PAUSED", epoch=epoch, step=state["global_step"],
                           checkpoint=str(dest), resume_priority=priority, file_sizes=sizes, completed_at=stamp(),
                           original_result=str(result)))

    smoke = ROOT / read(CONFIG)["dsw_receipt"]
    submit(f"{GROUP}-train-resume-low-e{epoch + 1:02}", read(PAUSED)["resume_priority"], "train", epoch + 1,
           [READY, smoke, previous, PAUSED])


def finish():
    rows = scores(RECORDS, EPOCHS)
    native = RECORDS / f"native-coc-epoch-{EPOCHS:02}.json"
    if rows is None or not native.is_file():
        return
    protocol = read(EVALUATION)["protocol"]
    if any(row["protocol"] != protocol for row in rows):
        raise RuntimeError("The G2 NAVTEST results must use native CoC inference")
    data = read(native)
    if data["holdout_count"] != 28 or data["status"] not in ("PASS", "NO_VALID_COC"):
        raise RuntimeError("Unexpected ViT campaign CoC holdout receipt")
    if not COMPLETE.is_file():
        write(COMPLETE, dict(status="PASS", protocol=protocol, navtest=rows, native=str(native), completed_at=stamp()))


def start_generation_smoke(attempted):
    for epoch in range(2, EPOCHS + 1):
        trained = RECORDS / f"train-ready-{epoch:02}.json"
        accepted = RECORDS / f"dsw-native-epoch-{epoch:02}.json"
        if epoch in attempted or accepted.is_file() or not trained.is_file() or read(trained)["status"] != "PASS":
            continue
        log = RECORDS / f"dsw-native-epoch-{epoch:02}.log"
        command = ["/bin/bash", ROOT / "code/run_native_navtest.sh", str(epoch), "--smoke"]
        with log.open("ab") as stream:
            process = subprocess.Popen(list(map(str, command)), stdout=stream, stderr=subprocess.STDOUT)
        attempted.add(epoch)
        return epoch, process
    return None


def main():
    if COMPLETE.is_file() and read(COMPLETE).get("status") == "CANCELLED":
        return
    from publish_report import render

    pool = Pool(POOL)
    queue()
    last_state = None
    last_report = None
    attempted = set()
    running_smoke = None
    while True:
        release()
        resume_after_checkpoint()
        if running_smoke is not None:
            epoch, process = running_smoke
            status = process.poll()
            if status is not None:
                if status != 0:
                    print(json.dumps(dict(dsw_coc_smoke_failed=epoch, returncode=status)), flush=True)
                running_smoke = None
        if running_smoke is None:
            running_smoke = start_generation_smoke(attempted)
        finish()
        state = snapshot(pool, GROUP, 180)
        tasks = state["tasks"]
        owned = {row["id"] for row in tasks} | {row["node"] for row in tasks if row.get("node")}
        active = [(row["id"], row["status"], row.get("node"), row.get("progress")) for row in tasks]
        alerts = [row for row in state["alerts"] if row["subject"] in owned]
        if (active, alerts) != last_state:
            print(json.dumps(dict(time=stamp(), tasks=active, alerts=alerts)), flush=True)
            last_state = (active, alerts)
        report_state = (READY.is_file(), len(list(RECORDS.glob("navtest-epoch-*.json"))), COMPLETE.is_file())
        if report_state != last_report:
            render()
            last_report = report_state
        if COMPLETE.is_file() and state["all_complete"]:
            return
        time.sleep(60)


if __name__ == "__main__":
    main()
