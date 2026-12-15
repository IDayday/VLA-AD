"""Continue the sixth checkpoint and schedule its fixed NAVTEST comparisons."""
import argparse
import math
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

from campaign_stage7_v2 import POOL, PRIORITY, RUN, SEED, STAGE, STEPS, TASK
from campaign_stage7_v2 import checkpoint, require_node
from poollib.common import atomic, read, sha
from poollib.monitor import snapshot
from poollib.queue import submit

ROOT = STAGE / "extension"
FORMAL = ROOT / "formal"
RECORDS = ROOT / "records"
GROUP = "edge1210-s7-extension"
SEEDS = (SEED, SEED + 1, SEED + 2)
BASE_EPOCH = 6
END_EPOCH = 8


def queue(suffix, argv, *, after=(), receipts=(), timeout=3600, stall=None, extra=()):
    ident = f"{GROUP}-{suffix}"
    path = POOL.path / "tasks" / f"{ident}.json"
    command = ["/bin/bash", str(ROOT / "entry.sh"), *map(str, argv)]
    if not path.exists():
        try:
            submit(POOL, command, cpus=160, memory_gb=1250, gpus=16, ident=ident, group=GROUP,
                   priority=PRIORITY, cwd=ROOT, exclusive=True, labels={"mode": "production"},
                   after=after, requires_status=[dict(path=POOL.portable(p), status="PASS") for p in receipts],
                   code_files=[ROOT/"campaign.py", STAGE/"code/environment.sh", *extra],
                   timeout_seconds=timeout, stall_seconds=stall)
        except FileExistsError:
            pass
    task = read(path)
    assert task["priority"] == PRIORITY and task["argv"] == [*command[:1], POOL.portable(ROOT/"entry.sh"), *command[2:]]
    atomic(RECORDS / f"queue-{suffix}.json", task)
    return task


def source(epoch):
    if epoch == BASE_EPOCH:
        return checkpoint(RUN, epoch, STEPS, BASE_EPOCH * STEPS, 16)
    return checkpoint(FORMAL, epoch, STEPS, END_EPOCH * STEPS, 16)


def launch(run, config, resume, *, base, end, stop, steps, warmup, world):
    env = dict(os.environ, EDGE_EXT_START=str(base * steps), EDGE_EXT_WARMUP=str(warmup),
               EDGE_EXT_FLOOR="3.5e-8")
    command = [sys.executable, "-B"]
    if world > 1:
        command += ["-m", "torch.distributed.run", "--standalone", "--nproc-per-node", str(world)]
    command += [str(ROOT / "train_extension.py"), "--config-path", str(config), "--config-name", "config",
                f"hydra.run.dir={run/'hydra'}", "hydra.output_subdir=null", f"paths.output_dir={run/'train'}",
                f"trainer.resume_from_checkpoint={resume}", f"trainer.num_train_epochs={end}",
                "trainer.learning_rate=3e-7", "model.audit_isolation=false", f"trainer.run_name={GROUP}-{run.name}",
                f"callbacks.audit.expected_total={end * steps}", f"callbacks.audit.stop_after_epoch={stop}"]
    return subprocess.Popen(command, env=env)


def check_training(path, start, steps, total, warmup, resume_step):
    from train_extension import multiplier

    log = read(path / "trainer_state.json")["log_history"]
    rows = [r for r in log if "learning_rate" in r and r["step"] > start]
    assert [r["step"] for r in rows] == list(range(start + 1, start + steps + 1))
    for row in rows:
        expected = 3e-7 * multiplier(row["step"]-1, start, total, warmup, 3.5e-8/3e-7)
        assert math.isclose(row["learning_rate"], expected, rel_tol=1e-9)
        assert all(math.isfinite(row[k]) for k in ("loss", "future_traj_ce", "expert_diffusion", "grad_norm"))
    restored = read(path.parent / f"optimizer-resume-{resume_step}.json")
    assert restored["status"] == "PASS" and set(restored["adam_steps"].values()) == {resume_step}
    return dict(first=rows[0]["learning_rate"], peak=max(r["learning_rate"] for r in rows),
                last=rows[-1]["learning_rate"], restored=restored)


def smoke(world):
    if world == 16:
        require_node()
        config = STAGE / "runs/smoke16"
        run = ROOT / "smoke16"
        base = 2
    else:
        config = STAGE / "runs/dsw"
        run = ROOT / "dsw"
        base = 1
    end = base + 2
    resume = checkpoint(config, base, 2, base * 2, world)
    for stop in (base + 1, end):
        with launch(run, config, resume, base=base, end=end, stop=stop, steps=2, warmup=2, world=world) as child:
            if child.wait() != 0:
                raise RuntimeError(f"Smoke epoch {stop} failed")
        resume = checkpoint(run, stop, 2, end * 2, world)
    checked = check_training(resume, base * 2, 4, end * 2, 2, (base + 1) * 2)
    assert read(run/"train/layout.json")["resumed_at"] == (base + 1) * 2
    atomic(RECORDS / f"smoke-{world}.json", dict(status="PASS", node=socket.gethostname(),
           checkpoint=str(resume), result=checked))


def eval_key(epoch, seed):
    return f"navtest-e{epoch:02}-s{seed}"


def queue_eval(epoch, seed, retry=0):
    home = RUN if epoch == BASE_EPOCH else FORMAL
    suffix = eval_key(epoch, seed)
    if retry:
        suffix += f"-retry{retry}"
    from evaluation import eval_dependencies
    return queue(suffix, ["eval", epoch, seed], timeout=5400,
                 receipts=[home/"train"/f"epoch-{epoch:02}.json"],
                 extra=eval_dependencies())


def train(attempt):
    require_node()
    assert read(STAGE/"records/data.json")["sha256"] == sha(STAGE/"data/NAVTRAIN.json")
    resume = BASE_EPOCH
    for epoch in (7, 8):
        if (FORMAL/"train"/f"epoch-{epoch:02}.json").exists():
            source(epoch)
            resume = epoch
        else:
            break
    checkpoint_dir = source(resume)
    for item in (FORMAL/"train").glob("checkpoint-*"):
        if int(item.name.split("-")[-1]) > resume * STEPS:
            item.rename(item.with_name(f"incomplete-{item.name}-{time.time_ns()}"))
    queued = set()

    def dispatch():
        for epoch in (7, 8):
            if epoch not in queued and (FORMAL/"train"/f"epoch-{epoch:02}.json").exists():
                source(epoch)
                queue_eval(epoch, SEED)
                queued.add(epoch)

    atomic(RECORDS/f"started-{attempt}.json", dict(status="RUNNING", node=socket.gethostname(),
           resumed_at=resume*STEPS, total=END_EPOCH*STEPS))
    if resume < END_EPOCH:
        with launch(FORMAL, RUN, checkpoint_dir, base=BASE_EPOCH, end=END_EPOCH,
                    stop=END_EPOCH, steps=STEPS, warmup=100, world=16) as child:
            try:
                while child.poll() is None:
                    try:
                        dispatch()
                    except OSError as exc:
                        print(f"Retrying evaluation dispatch: {exc!r}", flush=True)
                    time.sleep(8)
                if child.returncode:
                    raise RuntimeError(f"torchrun exited with {child.returncode}")
            finally:
                if child.poll() is None:
                    child.terminate()
    dispatch()
    assert queued == {7, 8}
    final = source(END_EPOCH)
    checked = check_training(final, BASE_EPOCH*STEPS, 2*STEPS, END_EPOCH*STEPS, 100,
                             min(resume, 7)*STEPS)
    atomic(RECORDS/"train-complete.json", dict(status="PASS", checkpoint=str(final), **checked))


def submit_training(attempt):
    files = [ROOT/"train_extension.py", STAGE/"code/audit_stage7.py", TASK/"code/joint.py"]
    if attempt == 1:
        queue("smoke16", ["smoke16"], timeout=2700, receipts=[RECORDS/"smoke-1.json"],
              extra=[*files, STAGE/"runs/smoke16/config.yaml"])
    queue(f"train-a{attempt}", ["train", attempt], timeout=21600, stall=1200,
          after=[f"{GROUP}-smoke16"], receipts=[RECORDS/"smoke-16.json"], extra=[*files, RUN/"config.yaml"])


def watch():
    last = None
    while True:
        state = snapshot(POOL, GROUP, heartbeat_seconds=180)
        ids = {t["id"] for t in state["tasks"]}
        nodes = {t.get("node") for t in state["tasks"] if t["status"] == "RUNNING"}
        alerts = [a for a in state["alerts"] if a["subject"] in ids | nodes]
        receipt = RECORDS/"train-complete.json"
        metrics = [read(p) for p in sorted(RECORDS.glob("navtest-e*.json"))]
        if len([r for r in metrics if r["epoch"] in (7, 8) and r["seed"] == SEED]) == 2:
            selected = max((r for r in metrics if r["epoch"] in (7, 8) and r["seed"] == SEED),
                           key=lambda r: (r["epdms"], r["pdms"], r["epoch"]))["epoch"]
            if not (RECORDS/"candidate.json").exists():
                atomic(RECORDS/"candidate.json", dict(status="PASS", epoch=selected))
            for seed in SEEDS[1:]:
                queue_eval(selected, seed)
        status = dict(time=state["time"], alerts=alerts, tasks=state["tasks"], scores=metrics)
        if (FORMAL/"train/progress.json").exists():
            status["train"] = read(FORMAL/"train/progress.json")
        atomic(RECORDS/"live.json", status)
        brief = ([(t["id"], t["status"], t.get("node")) for t in state["tasks"]], len(metrics), alerts)
        if brief != last:
            print(state["time"], brief, flush=True)
            last = brief
        if alerts:
            return 2
        if len(metrics) == 6 and receipt.exists() and state["all_complete"]:
            return 0
        time.sleep(35)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["dsw", "smoke16", "train", "eval", "queue", "queue-eval", "watch"])
    parser.add_argument("first", type=int, nargs="?", default=1)
    parser.add_argument("second", type=int, nargs="?", default=SEED)
    parser.add_argument("--retry", type=int, default=0)
    args = parser.parse_args()
    if args.action == "dsw":
        smoke(1)
    elif args.action == "smoke16":
        smoke(16)
    elif args.action == "train":
        train(args.first)
    elif args.action == "queue":
        submit_training(args.first)
    elif args.action == "queue-eval":
        queue_eval(args.first, args.second, args.retry)
    elif args.action == "eval":
        from evaluation import evaluate
        evaluate(args.first, args.second)
    else:
        raise SystemExit(watch())


if __name__ == "__main__":
    main()
