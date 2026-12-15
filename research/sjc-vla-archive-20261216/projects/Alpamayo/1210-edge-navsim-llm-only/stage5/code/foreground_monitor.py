"""Watch the formal run using scoped public-pool records and project progress."""

import argparse
import json
from pathlib import Path
import sys
import time

from screen import PROJECT, read, write
from stage5_state import checkpoint_files, checkpoint_receipt

sys.path.insert(0, str(PROJECT.parent / "compute-pool"))
from poollib.common import Pool, age, stamp
from poollib.queue import unmet


def optional(path):
    try:
        return read(path)
    except FileNotFoundError:
        return None


def task_state(pool, task):
    ident = task["id"]
    result = optional(pool.path / "results" / f"{ident}.json")
    if result is not None:
        return dict(id=ident, status=result["status"])
    invalid = optional(pool.path / "invalid" / f"{ident}.json")
    if invalid is not None:
        return dict(id=ident, status="INVALID", reason=invalid.get("error"))
    claim = pool.path / "claims" / ident
    started = optional(claim / "STARTED.json")
    if started is not None:
        return dict(id=ident, status="RUNNING", node=started["owner"]["node"],
                    elapsed_seconds=age(started["time"]))
    owner = optional(claim / "OWNER.json")
    if owner is not None:
        return dict(id=ident, status="CLAIMED_NOT_STARTED", node=owner["node"], elapsed_seconds=age(owner["time"]))
    reasons = unmet(pool, task)
    return dict(id=ident, status="WAITING_DEPENDENCY" if reasons else "QUEUED", reasons=reasons)


def monitor(run, waiter, *, training_attempt=None, once=False):
    pool = Pool(PROJECT.parent / "compute-pool/pools/main")
    group = f"edge1210-mixed-{run.name}"
    cluster = read(run / "cluster.json")
    train_group = group
    train_nodes = cluster["pods"]
    if training_attempt is not None:
        attempt_cluster = read(training_attempt / "cluster.json")
        if Path(attempt_cluster["canonical_run"]) != run:
            raise ValueError("The training attempt belongs to another run")
        train_group = f"edge1210-mixed-{training_attempt.name}"
        train_nodes = attempt_cluster["pods"]
    epochs = cluster["layout"]["epochs"]
    steps = read(run / "roster-accepted.json")["total_optimizer_steps"]
    train_ids = [f"{train_group}-r{i}" for i in range(3)]
    cutover = optional(run / "epoch04-primary-benchmark-queue.json")
    if cutover:
        evaluations = {row["id"]: row for row in cutover["tasks"]}
    else:
        evaluations = {f"{group}-navtest-e{i:02}": dict(kind="navtest", epoch=i, seed=20261121)
                       for i in range(1, epochs + 1)}
    definitions = {name: read(pool.path / "tasks" / f"{name}.json") for name in [*train_ids, *evaluations]}
    last_states = {}
    last_eval_progress = {}
    last_checkpoint = None
    last_cloud_event = None
    last_alerts = set()
    prior_alerts = set()

    def emit(event, **fields):
        row = dict(time=stamp(), event=event, **fields)
        line = json.dumps(row, ensure_ascii=False)
        print(line, flush=True)
        with (run / "foreground-events.jsonl").open("a") as stream:
            stream.write(line + "\n")

    while True:
        try:
            now = time.time()
            tasks = {name: task_state(pool, task) for name, task in definitions.items()}
            nodes = set(train_nodes) | {row["node"] for row in tasks.values() if "node" in row}
            paused = optional(run / "train/epoch-04-paused.json") if cutover else None
            alerts = {}

            def flag(code, subject, **details):
                alerts[code, subject] = dict(code=code, subject=subject, **details)

            for node in nodes:
                live = optional(pool.path / "nodes" / node / "LIVE.json")
                if live is None or age(live["time"]) > 180:
                    flag("NODE_HEARTBEAT_STALE", node)
                elif live["status"] in ("RECOVERY_REQUIRED", "STOPPED"):
                    flag(live["status"], node)
            for name, row in tasks.items():
                status = row["status"]
                elapsed = row.get("elapsed_seconds", 0)
                stopped_intentionally = paused and name in train_ids and status in ("FAILED", "COMPLETE")
                if status in ("FAILED", "LOST", "EXPIRED", "INVALID") and not stopped_intentionally:
                    flag(f"TASK_{status}", name)
                elif status == "CLAIMED_NOT_STARTED" and elapsed > 180:
                    flag("CLAIM_NOT_STARTED", name)
                elif status == "RUNNING" and elapsed > definitions[name]["timeout_seconds"]:
                    flag("TASK_RUNTIME_EXCEEDED", name)

            train = optional(run / "train/progress.json")
            if all(tasks[name]["status"] == "RUNNING" for name in train_ids):
                elapsed = min(tasks[name]["elapsed_seconds"] for name in train_ids)
                if elapsed > 600 and (train is None or now - train["timestamp"] > elapsed):
                    flag("TRAIN_PROGRESS_MISSING", train_group)
                elif train and min(elapsed, now - train["timestamp"]) > 360:
                    flag("TRAIN_PROGRESS_STALE", train_group, step=train["step"])

            evaluation = {}
            navhard = {}
            for name, spec in evaluations.items():
                kind, epoch, seed = spec["kind"], spec["epoch"], spec["seed"]
                row = tasks[name]
                status = row["status"]
                if status in ("QUEUED", "RUNNING", "COMPLETE") and last_states.get(name) != status:
                    emit(f"{kind.upper()}_STATE", epoch=epoch, seed=seed, status=status, node=row.get("node"))
                last_states[name] = status
                if status != "RUNNING":
                    continue
                folder = run / kind / f"epoch-{epoch:02}"
                if kind == "navhard":
                    folder /= str(seed)
                progress = optional(folder / "progress.json")
                if progress is None:
                    if row["elapsed_seconds"] > 600:
                        flag(f"{kind.upper()}_PROGRESS_MISSING", name)
                    continue
                counts = progress["blocks"] if kind == "navtest" else progress["counts"]
                if kind == "navtest":
                    evaluation[epoch] = counts
                else:
                    navhard[seed] = counts
                previous, advanced = last_eval_progress.get(name, (None, now))
                if counts != previous:
                    advanced = now
                last_eval_progress[name] = (counts, advanced)
                if now - advanced > 1800:
                    flag(f"{kind.upper()}_PROGRESS_STALE", name, blocks=counts)

            checkpoint = optional(run / "train/resume-ready.json")
            if checkpoint and checkpoint["step"] != last_checkpoint:
                last_checkpoint = checkpoint["step"]
                emit("CHECKPOINT_READY", step=checkpoint["step"], epoch=checkpoint["epoch"],
                     checkpoint=checkpoint["checkpoint"])

            cloud = optional(waiter)
            if cloud and cloud.get("triggers") and cloud["checked_at_utc"] != last_cloud_event:
                last_cloud_event = cloud["checked_at_utc"]
                emit("DLC_EVENT", triggers=cloud["triggers"])
            if cloud and cloud.get("event") == "waiting" and age(cloud["checked_at_utc"]) > 120:
                flag("DLC_WAITER_STALE", str(waiter))

            confirmed = set(alerts) & prior_alerts
            if confirmed - last_alerts:
                emit("ATTENTION_REQUIRED", alerts=[alerts[key] for key in sorted(confirmed - last_alerts)])
            prior_alerts, last_alerts = set(alerts), confirmed
            write(run / "foreground-watch.json", dict(time=stamp(), train=train,
                  training_group=train_group, checkpoint_step=last_checkpoint, tasks=tasks, evaluation_blocks=evaluation,
                  navhard_blocks=navhard, training_paused=bool(paused),
                  cloud=[{"job_id": x["job_id"], "status": x["status"]} for x in (cloud or {}).get("jobs", [])],
                  alerts=[alerts[key] for key in sorted(confirmed)]))

            training_done = bool(paused) if cutover else all(tasks[name]["status"] == "COMPLETE" for name in train_ids)
            if training_done and all(tasks[name]["status"] == "COMPLETE" for name in evaluations):
                final = paused if cutover else read(run / "train/final-checkpoint.json")
                files = checkpoint_receipt(Path(final["checkpoint"]), 48)
                expected_step = cutover["checkpoint_step"] if cutover else steps
                if final["step"] != expected_step or files != final["files"] or set(files) != set(checkpoint_files(48)):
                    raise ValueError("The final checkpoint is incomplete")
                scores = [read(run / f"navtest-epoch-{row['epoch']:02}.json")
                          for row in evaluations.values() if row["kind"] == "navtest"]
                if any((row["status"], row["coverage"], row["seed"]) != ("PASS", 12146, 20261121) for row in scores):
                    raise ValueError("Missing accepted NAVTEST scores")
                hard = [read(run / f"navhard-epoch-{row['epoch']:02}-{row['seed']}.json")
                        for row in evaluations.values() if row["kind"] == "navhard"]
                matched_checkpoints = {row["epoch"]: row["checkpoint"] for row in scores}
                if any((row["status"], row["coverage"], row["pairs"], row["seed"], row["checkpoint"]) != (
                        "PASS", 5912, 225, 20261121, matched_checkpoints[row["epoch"]]) for row in hard):
                    raise ValueError("Missing accepted NAVHARD scores")
                emit("COMPLETE", checkpoint=final["checkpoint"], scores=scores, navhard=hard)
                return
            if once:
                return
        except (OSError, ValueError, KeyError) as error:
            emit("MONITOR_READ_RETRY", error=repr(error))
            if once:
                raise
        time.sleep(30)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("waiter", type=Path)
    parser.add_argument("--training-attempt", type=Path)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    attempt = args.training_attempt.resolve() if args.training_attempt else None
    monitor(args.run.resolve(), args.waiter.resolve(), training_attempt=attempt, once=args.once)
