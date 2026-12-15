"""Continue the two runs to a fixed eighth epoch and score each checkpoint."""

import argparse
import json
from pathlib import Path
import os
import socket
import subprocess
import time

from stage2_job import (ELIGIBILITY, NODES, RELEASE, STAGE, STEPS_PER_EPOCH, checkpoint,
                        complete_checkpoint, evaluate, read, stamp, supervise, verify, write)


PROTOCOL = STAGE / "configs/fixed-epochs.json"


def check(root, variant, epoch, plan):
    path = checkpoint(root, epoch)
    if epoch <= plan["legacy_through"][variant]:
        return complete_checkpoint(root, path, epoch)
    names = ("model.safetensors", "optimizer.pt", "scheduler.pt", "trainer_state.json", "config.json",
             "tokenizer.json", *(f"rng_state_{rank}.pth" for rank in range(16)))
    if not all((path / name).is_file() and (path / name).stat().st_size for name in names):
        return False
    state = read(path / "trainer_state.json")
    return ((state["global_step"], state["epoch"], state["max_steps"]) ==
            (epoch * STEPS_PER_EPOCH, float(epoch), plan["epochs"] * STEPS_PER_EPOCH))


def train(root, variant, epoch, plan):
    records = root / "records"
    receipt = records / f"train-ready-{epoch:02}.json"
    dest = checkpoint(root, epoch)
    if not check(root, variant, epoch, plan):
        if read(records / f"train-ready-{epoch - 1:02}.json")["status"] != "PASS" or not check(root, variant, epoch - 1, plan):
            raise RuntimeError("The preceding checkpoint is incomplete")
        if dest.exists():
            dest.rename(dest.with_name(f"{dest.name}.incomplete-{time.time_ns()}"))
        command = ["bash", str(STAGE / "code/train.sh"), "formal" if variant == "coc" else "plain",
                   f"callbacks.audit.stop_after_epoch={epoch}", f"trainer.num_train_epochs={plan['epochs']}",
                   f"trainer.resume_from_checkpoint={checkpoint(root, epoch - 1)}"]

        def run():
            with (records / f"train-epoch-{epoch:02}.log").open("ab") as log:
                subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)

        def steps():
            return read(dest.parent / "progress.json")["step"] - (epoch - 1) * STEPS_PER_EPOCH

        supervise(f"train-e{epoch:02}", STEPS_PER_EPOCH, steps, run)
    if not check(root, variant, epoch, plan):
        raise RuntimeError(f"Incomplete fixed-budget DDP checkpoint at epoch {epoch}")
    audit = read(dest.parent / f"training-audit-{epoch:02}.json")
    if audit["status"] != "PASS" or audit["world_size"] != 16 or audit["frozen_gradients"] != 0:
        raise RuntimeError(f"Unexpected training audit at epoch {epoch}")
    frozen = verify(RELEASE, dest)
    result = dict(status="PASS", epoch=epoch, step=epoch * STEPS_PER_EPOCH, checkpoint=str(dest),
                  node=socket.gethostname(), accepted_at=stamp(), audit=audit, frozen=frozen, scheduled_epochs=plan["epochs"])
    write(receipt, result)
    return result


def score(root, variant, epoch, plan):
    records = root / "records"
    dest = checkpoint(root, epoch)
    upstream = read(records / f"train-ready-{epoch:02}.json")
    if upstream["status"] != "PASS" or not check(root, variant, epoch, plan):
        raise RuntimeError(f"Cannot score an incomplete checkpoint from epoch {epoch}")
    receipt = records / f"navtest-epoch-{epoch:02}.json"
    if receipt.is_file():
        return read(receipt)
    out = root / "runs/navtest" / f"epoch-{epoch:02}"
    scores = supervise(f"navtest-e{epoch:02}", 3 * 380,
                       lambda: sum(read(out / "progress.json")["blocks"].values()),
                       lambda: evaluate(dest, epoch, out))
    if (scores["gpu_processes_per_card"] != 4 or scores["cpu_scorers_total"] != 32
            or any(scores[key]["coverage"] != 12146 or scores[key]["seed"] != 20261121 for key in ("v1", "v2"))):
        raise RuntimeError(f"Wrong NAVTEST protocol at epoch {epoch}")
    row = dict(status="PASS", epoch=epoch, step=upstream["step"], checkpoint=str(dest), eval_node=socket.gethostname(),
               coverage=12146, seed=20261121, pdms=scores["v1"]["value"], epdms=scores["v2"]["value"],
               eval_seconds=scores["seconds"], observed_scoring_overlap=scores["observed_scoring_overlap"],
               acceptance=str(out / "accepted.json"))
    write(receipt, row)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "navtest"))
    parser.add_argument("epoch", type=int)
    parser.add_argument("--variant", required=True, choices=("coc", "plain"))
    args = parser.parse_args()
    plan = read(PROTOCOL)
    host = socket.gethostname()
    if (host not in {f"{job}-master-0" for job in NODES} or not ELIGIBILITY.is_file()
            or len(os.environ["CUDA_VISIBLE_DEVICES"].split(",")) != 16):
        raise RuntimeError("This worker lacks the authorized and accepted 16-card allocation")
    if not plan["legacy_through"][args.variant] < args.epoch <= plan["epochs"]:
        parser.error("Epoch is outside the fixed-budget handoff range")
    root = STAGE if args.variant == "coc" else STAGE.parent
    result = (train if args.action == "train" else score)(root, args.variant, args.epoch, plan)
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
