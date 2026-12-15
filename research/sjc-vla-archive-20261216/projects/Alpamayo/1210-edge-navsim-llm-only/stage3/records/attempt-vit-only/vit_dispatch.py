"""Release the ViT campaign when either existing group has finished NAVTEST."""

import json
import subprocess
import time

from dispatch import CLI, MARKER, POOL, STAGE
from prepare_annotations import B4, write
from poollib.common import Pool, read, stamp
from poollib.monitor import snapshot
from vit_job import CONFIG, EPOCHS, RECORDS, ROOT, SEED


GROUP = "edge1210-coc-vit"
READY = RECORDS / "group-ready.json"
COMPLETE = RECORDS / "complete.json"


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
    command = [CLI, "submit", "--id", task, "--group", GROUP, "--priority", str(priority), "--exclusive",
               "--gpus", "16", "--cpus", "160", "--mem-gb", "1380", "--cwd", ROOT,
               "--require-path", MARKER, "--label", "mode=production", "--stall-seconds", "1800"]
    for path in requires:
        command += ["--require-status", f"{path}=PASS"]
    for path in sources:
        command += ["--code", path]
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
    required = [READY, smoke]
    for epoch in range(1, EPOCHS + 1):
        previous = [RECORDS / f"train-ready-{epoch - 1:02}.json"] if epoch > 1 else []
        submit(f"{GROUP}-train-e{epoch:02}", 5, "train", epoch, required + previous)
        submit(f"{GROUP}-navtest-e{epoch:02}", 4, "navtest", epoch,
               required + [RECORDS / f"train-ready-{epoch:02}.json"])
    submit(f"{GROUP}-native-e{EPOCHS:02}", 6, "coc", EPOCHS,
           required + [RECORDS / f"navtest-epoch-{EPOCHS:02}.json"])


def finish():
    rows = scores(RECORDS, EPOCHS)
    native = RECORDS / f"native-coc-epoch-{EPOCHS:02}.json"
    if rows is None or not native.is_file():
        return
    data = read(native)
    if data["holdout_count"] != 28 or data["status"] not in ("PASS", "NO_VALID_COC"):
        raise RuntimeError("Unexpected ViT campaign CoC holdout receipt")
    if not COMPLETE.is_file():
        write(COMPLETE, dict(status="PASS", navtest=rows, native=str(native), completed_at=stamp()))


def main():
    from publish_report import render

    pool = Pool(POOL)
    queue()
    last_state = None
    last_report = None
    while True:
        release()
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
