"""Run one continuous SFT and submit NAVTEST as each epoch is saved."""
import argparse
import math
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

from poollib.common import Pool, atomic, read, sha
from poollib.queue import submit
from stage5_state import checkpoint_files, checkpoint_receipt

STAGE = Path(__file__).resolve().parents[1]
TASK = STAGE.parent
POOL = Pool(TASK.parents[1] / "compute-pool/pools/main")
RUN = STAGE / "runs/navtrain-b64-e06"
GROUP = "edge1210-s7-navtrain-b64-v2"
PRIORITY = -1200
EPOCHS = 6
STEPS = 1585
SEED = 20261121


def checkpoint(run, epoch, steps, total, world):
    receipt = read(run / "train" / f"epoch-{epoch:02}.json")
    step = steps * epoch
    target = run / "train" / f"checkpoint-{step}"
    assert (receipt["status"], receipt["epoch"], receipt["step"], receipt["max_steps"],
            receipt["world_size"], receipt["checkpoint"]) == ("PASS", epoch, step, total, world, str(target))
    files = checkpoint_receipt(target, world)
    assert files == receipt["files"] and set(files) == set(checkpoint_files(world))
    state = read(target / "trainer_state.json")
    assert (state["global_step"], state["max_steps"]) == (step, total)
    assert math.isclose(state["epoch"], epoch, abs_tol=1e-6)
    return target


def check_schedule(target, total):
    state = read(target / "trainer_state.json")
    learning_rates = [x["learning_rate"] for x in state["log_history"] if "learning_rate" in x]
    warmup = math.ceil(total * .04)
    assert len(learning_rates) == state["global_step"]
    assert all(math.isfinite(lr) for lr in learning_rates)
    assert all(y <= x + 1e-14 for x, y in zip(learning_rates[warmup:], learning_rates[warmup + 1:]))
    return learning_rates


def queue(suffix, args, *, timeout, stall=None, dependencies=(), after=()):
    task_id = f"{GROUP}-{suffix}"
    argv = ["/bin/bash", str(STAGE / "code/entry_v2.sh"), *args]
    path = POOL.path / "tasks" / f"{task_id}.json"
    hashes = [STAGE / "code" / name for name in ("campaign_stage7_v2.py", "audit_stage7.py", "environment.sh")]
    if args[0] in ("smoke16", "train"):
        hashes += [STAGE / "runs" / ("smoke16-v2" if args[0] == "smoke16" else RUN.name) / "config.yaml",
                   TASK / "code/joint.py"]
    if args[0] == "eval":
        hashes += [TASK / "code" / name for name in ("evaluate.py", "score_stream.py", "generation.py")]
    kwargs = dict(cpus=160, memory_gb=1250, gpus=16, ident=task_id, group=GROUP, priority=PRIORITY,
                  cwd=STAGE, requires_status=dependencies, after=after, exclusive=True,
                  labels={"mode": "production"}, code_files=hashes,
                  required_paths=[str(TASK.parent / "public/models/Alpamayo2-Edge/config.json"),
                                  str(TASK.parent / "1127-batch4-edge-navsim-posttraining/work/ppu-venv/bin/python")],
                  timeout_seconds=timeout, stall_seconds=stall)
    try:
        task = read(path) if path.exists() else submit(POOL, argv, **kwargs)
    except FileExistsError:
        task = read(path)
    assert task["argv"] == [POOL.portable(Path(x)) if Path(x).is_absolute() and Path(x).is_relative_to(POOL.workspace)
                            else x for x in argv]
    atomic(STAGE / "records" / f"queue-v2-{suffix}.json", task)
    return task


def queue_evaluation(epoch, retry=0):
    checkpoint(RUN, epoch, STEPS, EPOCHS * STEPS, 16)
    suffix = f"navtest-e{epoch:02}" + (f"-retry{retry:02}" if retry else "")
    return queue(suffix, ["eval", str(epoch)], timeout=3600,
                 dependencies=[{"path": POOL.portable(RUN / "train" / f"epoch-{epoch:02}.json"),
                                "status": "PASS"}])


def launch_training(run, stop=None, resume=None):
    command = [sys.executable, "-B", "-m", "torch.distributed.run", "--standalone",
               "--nproc-per-node", "16", "--module", "alpamayo2edge_sft.train_hf",
               "--config-path", str(run), "--config-name", "config",
               f"hydra.run.dir={run / 'hydra'}", "hydra.output_subdir=null"]
    if stop is not None:
        command.append(f"callbacks.audit.stop_after_epoch={stop}")
    if resume is not None:
        command.append(f"trainer.resume_from_checkpoint={resume}")
    return command


def require_node():
    node = socket.gethostname()
    owner = read(Path(os.environ["COMPUTE_POOL_RUN_DIR"]) / "OWNER.json")
    binding = read(POOL.path / "bindings" / f"{node}.json")
    assert owner["node"] == node and binding["status"] == "BOUND"
    assert owner["instance_id"] == binding["instance_id"]
    assert len(owner["allocation"]["devices"]) == 16


def smoke16():
    require_node()
    run = STAGE / "runs/smoke16"
    subprocess.run(launch_training(run, stop=1), check=True)
    first = checkpoint(run, 1, 2, 4, 16)
    subprocess.run(launch_training(run, resume=first), check=True)
    final = checkpoint(run, 2, 2, 4, 16)
    check_schedule(final, 4)
    layout = read(run / "train/layout.json")
    assert layout["resumed_at"] == 2 and layout["batches_per_rank"] == 6
    audit = read(run / "train/training-audit-02.json")
    assert audit["optimizer_step"] > 2
    atomic(STAGE / "records/smoke16-v2.json", dict(status="PASS", node=socket.gethostname(),
           first=str(first), resumed=str(final), layout=layout, update=audit))


def train(attempt):
    require_node()
    assert read(STAGE / "records/data.json")["sha256"] == sha(STAGE / "data/NAVTRAIN.json")
    resume = None
    for epoch in range(1, EPOCHS + 1):
        if (RUN / "train" / f"epoch-{epoch:02}.json").exists():
            resume = checkpoint(RUN, epoch, STEPS, EPOCHS * STEPS, 16)
        else:
            break
    completed_steps = read(resume / "trainer_state.json")["global_step"] if resume else 0
    for path in (RUN / "train").glob("checkpoint-*"):
        suffix = path.name.removeprefix("checkpoint-")
        if suffix.isdecimal() and int(suffix) > completed_steps:
            path.rename(path.with_name(f"incomplete-{path.name}-{time.time_ns()}"))
    queued = set()

    def dispatch_ready():
        for epoch in range(1, EPOCHS + 1):
            if epoch in queued or not (RUN / "train" / f"epoch-{epoch:02}.json").is_file():
                continue
            queue_evaluation(epoch)
            queued.add(epoch)
            print(f"Epoch {epoch} NAVTEST submitted", flush=True)

    atomic(STAGE / "records" / f"started-{attempt}.json", dict(status="RUNNING",
           node=socket.gethostname(), resumed_at=completed_steps, total=EPOCHS * STEPS))
    if completed_steps < EPOCHS * STEPS:
        with subprocess.Popen(launch_training(RUN, resume=resume)) as child:
            try:
                while child.poll() is None:
                    try:
                        dispatch_ready()
                    except (OSError, ValueError, AssertionError) as exc:
                        print(f"Checkpoint dispatch will retry: {exc!r}", flush=True)
                    time.sleep(10)
                if child.returncode != 0:
                    raise subprocess.CalledProcessError(child.returncode, child.args)
            finally:
                if child.poll() is None:
                    child.terminate()
    dispatch_ready()
    assert queued == set(range(1, EPOCHS + 1))
    final = checkpoint(RUN, EPOCHS, STEPS, EPOCHS * STEPS, 16)
    lr = check_schedule(final, EPOCHS * STEPS)
    atomic(STAGE / "records/train-complete.json", dict(status="PASS", node=socket.gethostname(),
        checkpoint=str(final), steps=EPOCHS * STEPS, lr_at_epoch_end=[lr[e * STEPS - 1] for e in range(1, 7)]))


def evaluate_epoch(epoch, smoke=False):
    from evaluate import evaluate
    from verify_frozen import verify

    if smoke:
        run = STAGE / "runs/dsw"
        target = checkpoint(run, 1, 2, 2, 1)
        output = run / "navtest"
    else:
        require_node()
        run = RUN
        target = checkpoint(run, epoch, STEPS, EPOCHS * STEPS, 16)
        output = run / "navtest" / f"epoch-{epoch:02}"
    frozen = verify(TASK.parent / "public/models/Alpamayo2-Edge", target)
    audit = read(run / "train" / f"training-audit-{1 if smoke else EPOCHS:02}.json")
    if smoke:
        assert audit["isolated_expert_backward"] == dict(llm_grad=False, lm_head_grad=False, expert_grad=True)
    scores = evaluate(target, epoch, output, smoke=smoke)
    expected = 3 if smoke else 12146
    for version, metric in (("v1", "PDMS"), ("v2", "ePDMS")):
        row = scores[version]
        assert (row["coverage"], row["seed"], row["metric"]) == (expected, SEED, metric)
        assert 0 <= row["value"] <= 100
    atomic(STAGE / "records" / ("dsw.json" if smoke else f"navtest-e{epoch:02}.json"),
           dict(status="PASS", epoch=epoch, step=scores["identity"]["optimizer_step"],
                pdms=scores["v1"]["value"], epdms=scores["v2"]["value"], coverage=expected,
                seed=SEED, frozen=frozen, seconds=scores["seconds"], acceptance=str(output / "accepted.json")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("dsw-eval", "smoke16", "train", "eval",
                                         "submit-smoke", "submit-train", "submit-eval"))
    parser.add_argument("number", type=int, nargs="?", default=1)
    parser.add_argument("--retry", type=int, default=0)
    args = parser.parse_args()
    if args.mode == "dsw-eval":
        evaluate_epoch(1, smoke=True)
    elif args.mode == "smoke16":
        smoke16()
    elif args.mode == "train":
        train(args.number)
    elif args.mode == "eval":
        evaluate_epoch(args.number)
    elif args.mode == "submit-smoke":
        queue("smoke16", ["smoke16"], timeout=1800, dependencies=[
            {"path": POOL.portable(STAGE / "records/dsw.json"), "status": "PASS"}])
    elif args.mode == "submit-train":
        queue(f"train-a{args.number}", ["train", str(args.number)], timeout=72000, stall=1200,
              after=[f"{GROUP}-smoke16"], dependencies=[
                  {"path": POOL.portable(STAGE / "records/smoke16-v2.json"), "status": "PASS"}])
    elif args.mode == "submit-eval":
        queue_evaluation(args.number, retry=args.retry)


if __name__ == "__main__":
    main()
