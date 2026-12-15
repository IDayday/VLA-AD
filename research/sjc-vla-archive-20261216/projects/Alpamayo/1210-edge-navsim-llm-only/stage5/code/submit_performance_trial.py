"""Submit a bounded checkpoint-resume timing run on the production rank map."""

import argparse
import json
import math
from pathlib import Path
import subprocess

import torch

from configure_stage5 import configure
from cutover_performance import MAIN, RUN, check_checkpoint
from node_entry import TRANSPORTS
from screen import STAGE, digest, read, write
from submit import CLI


def rebase_checkpoint(source, root, step, batch):
    updated_step, remainder = divmod(step * 96, batch)
    if remainder or step >= 6182:
        raise ValueError("The epoch-one sample offset must divide evenly into the new batch")
    steps_per_epoch = math.ceil(593430 / batch)
    target = root / "resume" / f"checkpoint-{updated_step}"
    target.mkdir(parents=True, exist_ok=True)
    state_path = source / "trainer_state.json"
    scheduler_path = source / "scheduler.pt"
    old_state = read(state_path)
    scheduler = torch.load(scheduler_path, map_location="cpu", weights_only=True)
    if old_state["global_step"] != step or scheduler["last_epoch"] != step:
        raise ValueError("Trainer and scheduler disagree with the requested checkpoint step")
    for original in source.iterdir():
        if original.is_file() and original.name not in ("trainer_state.json", "scheduler.pt"):
            linked = target / original.name
            if not linked.is_symlink():
                linked.symlink_to(original)
            if linked.resolve() != original.resolve():
                raise ValueError(f"The isolated checkpoint links to a different input: {linked}")
    write(target / "trainer_state.json", dict(old_state, global_step=updated_step,
                                               max_steps=8 * steps_per_epoch, log_history=[]))
    scheduler["last_epoch"] = updated_step
    scheduler["_step_count"] -= step - updated_step
    temp_scheduler = target / ".scheduler.tmp"
    torch.save(scheduler, temp_scheduler)
    temp_scheduler.replace(target / "scheduler.pt")
    write(root / "checkpoint-rebase.json", dict(status="PASS", original=str(source), isolated=str(target),
          original_step=step, isolated_step=updated_step, original_global_batch=96, isolated_global_batch=batch,
          sample_offset=step * 96, isolated_max_steps=8 * steps_per_epoch, isolated_steps_per_epoch=steps_per_epoch,
          saved_learning_rates=scheduler["_last_lr"], original_trainer_sha256=digest(state_path),
          original_scheduler_sha256=digest(scheduler_path), optimizer=str((target / "optimizer.pt").resolve())))
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    layouts = {"rdma-b192": (192, 1), "rdma-b192-m2": (192, 2), "rdma-b384-m1": (384, 1),
               "rdma-b384-m2": (384, 2)}
    parser.add_argument("trial", choices=("baseline-a2", "candidate-a2", "candidate-fallback-a2",
                                          "rdma-chunked", "rdma-staged", "rdma-ring", "rdma-ring-chunked", "rdma-packed",
                                          *layouts))
    parser.add_argument("transport", choices=TRANSPORTS)
    parser.add_argument("--step", type=int, default=2048)
    parser.add_argument("--submit", action="store_true")
    args = parser.parse_args()

    root = STAGE / "work/performance" / f"real32-{args.trial}"
    gate = root / "start.json"
    if gate.exists():
        raise ValueError(f"Timing run has already been released: {root}")
    cluster = read(RUN / "cluster.json")
    roster = read(RUN / "roster-accepted.json")
    checkpoint = RUN / "train" / f"checkpoint-{args.step}"
    batch, micro = layouts.get(args.trial, (96, 1))
    if args.trial in layouts:
        if args.transport != "rdma-host":
            raise ValueError("The batch layout trials use the verified host-staged RDMA setup")
        check_checkpoint(args.step)
        checkpoint = rebase_checkpoint(checkpoint, root, args.step, batch)
    write(root / "cluster.json", cluster)
    roster_path = root / "roster.json"
    if not roster_path.is_symlink():
        roster_path.symlink_to(roster["roster"])
    if roster_path.resolve() != Path(roster["roster"]).resolve():
        raise ValueError("The benchmark roster points to a different training dataset")
    write(root / "roster-accepted.json", dict(roster, roster=str(roster_path)))
    candidate = not args.trial.startswith("baseline")
    config = configure("formal", roster_path, root / "train", root / "config",
                       resume=checkpoint, all_parameters_used=candidate, global_batch=batch, micro_batch=micro)
    sources = [STAGE / "code" / name for name in (
        "node_entry.py", "evaluate.sh", "train.sh", "environment.sh", "mixed_data.py", "sampling.py",
        "partial_joint.py", "stage5_audit.py", "stage5_state.py", "screen.py", "formal_audit.py", "profiled_train.py",
    )]
    sources += [STAGE.parent / "code/joint.py", root / "cluster.json", root / "roster-accepted.json", config]
    if args.trial in layouts:
        sources += [root / "checkpoint-rebase.json", checkpoint / "trainer_state.json", checkpoint / "scheduler.pt"]
    if micro == 2:
        sources.append(STAGE / "code/batched_joint.py")
    audited = [item for source in sources for item in ("--code", str(source))]
    group = f"edge1210-stage5-real32-{args.trial}"
    env = ["--env", f"STAGE5_TRANSPORT={args.transport}", "--env", f"STAGE5_PROFILE_DIR={root / 'timing'}",
           "--env", "STAGE5_BENCHMARK_STEPS=32", "--env", f"STAGE5_FUSE_LOG_METRICS={int(candidate)}",
           "--env", "PCCL_DEBUG=INFO", "--env", "PCCL_DEBUG_SUBSYS=INIT,NET"]
    if args.trial in ("rdma-chunked", "rdma-ring-chunked"):
        env += ["--env", "STAGE5_CHUNK_ALLREDUCE=1"]
    if args.trial in ("rdma-staged", "rdma-packed", *layouts):
        env += ["--env", "STAGE5_STAGED_ALLREDUCE=1"]
    if args.trial == "rdma-packed":
        env += ["--env", "STAGE5_PACK_ALLREDUCE=1"]
    if args.trial in ("rdma-staged", "rdma-ring", "rdma-ring-chunked", "rdma-packed", *layouts):
        env += ["--env", "PCCL_ALGO=Ring", "--env", "PCCL_PROTO=Simple"]
    commands = {}
    for rank, pod in enumerate(cluster["pods"]):
        task = f"{group}-r{rank}"
        commands[task] = [str(CLI), "submit", "--id", task, "--group", group, "--exclusive", "--gpus", "16",
                          "--cpus", "160", "--mem-gb", "1250", "--priority", "1", "--label", "mode=production",
                          "--cwd", str(STAGE), "--require-path", cluster["rank_marker"][pod],
                          "--require-status", f"{gate}=START", "--stall-seconds", "720", "--timeout-seconds", "1200",
                          *env, *audited, "--", "/bin/bash", str(STAGE / "code/evaluate.sh"),
                          "train", "formal", str(root), str(rank)]
    write(root / "queue-preview.json", dict(commands=commands, transport=args.transport, checkpoint=str(checkpoint)))
    if args.submit:
        check_checkpoint(args.step)
        for task, command in commands.items():
            result = subprocess.run(command, capture_output=True, text=True, check=True)
            write(root / "queue" / f"{task}.json", json.loads(result.stdout))
        write(gate, dict(status="START", checkpoint_step=args.step, transport=args.transport, global_batch=batch,
                         micro_batch=micro))
    print(root)


if __name__ == "__main__":
    main()
