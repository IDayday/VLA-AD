"""Complete the eight-round second-seed NAVTEST and supervise the extension."""
import argparse
import time

from campaign import (
    BASE_EPOCH, END_EPOCH, FORMAL, GROUP, POOL, PRIORITY, RECORDS, ROOT, RUN, SEED,
    STAGE, STEPS, checkpoint, eval_key, queue_eval,
)
from poollib.common import atomic, read
from poollib.monitor import snapshot
from poollib.queue import submit

SECOND_SEED = SEED + 1
SECOND_PRIORITY = PRIORITY + 1


def queue_second_seed(epoch, retry=0):
    from evaluation import eval_dependencies
    key = eval_key(epoch, SECOND_SEED)
    ident = f"{GROUP}-{key}" + (f"-retry{retry}" if retry else "")
    path = POOL.path / "tasks" / f"{ident}.json"
    if not path.exists():
        source = RUN if epoch <= BASE_EPOCH else FORMAL
        receipt = source/"train"/f"epoch-{epoch:02}.json"
        try:
            submit(POOL, ["/bin/bash", str(ROOT/"seed22.sh"), "eval", str(epoch)],
                   cwd=ROOT, gpus=16, cpus=160, memory_gb=1250, exclusive=True,
                   ident=ident, group=GROUP, priority=SECOND_PRIORITY, labels={"mode": "production"},
                   requires_status=[dict(path=POOL.portable(receipt), status="PASS")],
                   code_files=[*eval_dependencies(), ROOT/"seed22.py", ROOT/"campaign.py",
                               STAGE/"code/environment.sh", STAGE/"code/campaign_stage7_v2.py"],
                   timeout_seconds=3600)
        except FileExistsError:
            pass
    task = read(path)
    assert task["priority"] == SECOND_PRIORITY
    suffix = f"-retry{retry}" if retry else ""
    atomic(RECORDS/f"queue-{key}{suffix}.json", task)
    print(ident, task["priority"], flush=True)


def submit_all():
    prior = read(RECORDS/f"{eval_key(BASE_EPOCH,SECOND_SEED)}.json")
    assert (prior["status"], prior["seed"], prior["epoch"],prior["coverage"]) == ("PASS",SECOND_SEED,BASE_EPOCH,12146)
    for epoch in (1,2,3,4,5,7,8):
        queue_second_seed(epoch)


def evaluate(epoch):
    import evaluation
    if epoch < BASE_EPOCH:
        evaluation.source = lambda requested: checkpoint(RUN, requested, STEPS, BASE_EPOCH * STEPS, 16)
    evaluation.evaluate(epoch, SECOND_SEED)


def watch(ignored):
    previous = None
    while True:
        state = snapshot(POOL, GROUP, heartbeat_seconds=180)
        tasks = [t for t in state["tasks"] if t["id"] not in ignored]
        ids = {t["id"] for t in tasks}
        nodes = {t.get("node") for t in tasks if t["status"] == "RUNNING"}
        alerts = [a for a in state["alerts"] if a["subject"] in ids | nodes]
        scores = {(r["epoch"],r["seed"]):r for r in
                  [read(p) for p in sorted(RECORDS.glob("navtest-e*.json"))]}
        needed = {(e,SECOND_SEED) for e in range(1,END_EPOCH+1)} | {
            (BASE_EPOCH,SEED+2), (7,SEED), (8,SEED),
        }
        if (7,SEED) in scores and (8,SEED) in scores:
            candidate = max((scores[e,SEED] for e in (7,8)),
                            key=lambda r: (r["epdms"],r["pdms"],r["epoch"]))["epoch"]
            marker = RECORDS/"candidate.json"
            if not marker.exists():
                atomic(marker, dict(status="PASS", epoch=candidate))
            else:
                assert read(marker)["epoch"] == candidate
            if (candidate,SEED+2) not in scores:
                queue_eval(candidate, SEED+2)
            needed.add((candidate,SEED+2))
        status = dict(time=state["time"], alerts=alerts, tasks=tasks, scores=list(scores.values()))
        if (FORMAL/"train/progress.json").exists():
            status["train"] = read(FORMAL/"train/progress.json")
        atomic(RECORDS/"live.json", status)
        brief = ([(t["id"].removeprefix(GROUP+"-"),t["status"],t.get("node")) for t in tasks], len(scores), alerts)
        if brief != previous:
            print(state["time"], brief, flush=True)
            previous = brief
        if alerts:
            return 2
        if needed <= scores.keys() and (RECORDS/"train-complete.json").exists() and all(
                t["status"] == "COMPLETE" for t in tasks):
            return 0
        time.sleep(35)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["submit", "eval", "retry", "watch"])
    parser.add_argument("epoch", type=int, nargs="?", choices=[1,2,3,4,5,7,8])
    parser.add_argument("--retry", type=int, default=1)
    parser.add_argument("--ignore-terminal", action="append", default=[])
    args = parser.parse_args()
    if args.action == "submit":
        submit_all()
    elif args.action == "eval":
        evaluate(args.epoch)
    elif args.action == "retry":
        queue_second_seed(args.epoch, args.retry)
    else:
        raise SystemExit(watch(set(args.ignore_terminal)))
