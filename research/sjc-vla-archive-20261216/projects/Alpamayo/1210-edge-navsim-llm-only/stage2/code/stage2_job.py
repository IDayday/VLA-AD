"""Public-pool entry points for CoC training, NAVTEST, and node acceptance."""

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time

from campaign import EPOCHS, STEPS_PER_EPOCH, training_complete
from continuation import horizon
from evaluate import evaluate
from prepare_annotations import PROJECT, STAGE, write
from verify_frozen import verify


NODES = {"dlc19z22h7q4016k", "dlc1jonuvfsbuhmc", "dlc1eyurd7t0qa1g"}
ELIGIBILITY = Path("/dev/shm/alpamayo-1210-campaign-eligible")
RECORDS = STAGE / "records"
RELEASE = PROJECT / "public/models/Alpamayo2-Edge"
FACILITY = PROJECT.parent / "compute-pool"
sys.path.insert(0, str(FACILITY))
from poollib.common import read
from poollib.monitor import progress


def stamp():
    return datetime.now(timezone.utc).isoformat()


def checkpoint(root, epoch):
    return root / "runs/train" / f"checkpoint-{epoch * STEPS_PER_EPOCH}"


def complete_checkpoint(root, path, epoch):
    if root != STAGE:
        return training_complete(path, epoch)
    needed = ("model.safetensors", "config.json", "tokenizer.json", "optimizer.pt", "scheduler.pt",
              "trainer_state.json", *(f"rng_state_{i}.pth" for i in range(16)))
    if not all((path / name).is_file() and (path / name).stat().st_size for name in needed):
        return False
    state = read(path / "trainer_state.json")
    return (state["global_step"] == epoch * STEPS_PER_EPOCH and state["epoch"] == float(epoch)
            and state["max_steps"] == horizon(epoch) * STEPS_PER_EPOCH)


def supervise(phase, total, measure, action):
    finished = threading.Event()

    def update():
        last = 0
        while not finished.is_set():
            try:
                last = max(last, min(total, measure()))
                progress(last, total, phase)
            except (FileNotFoundError, OSError) as error:
                print(f"Progress read will retry for {phase}: {error!r}", file=sys.stderr, flush=True)
            finished.wait(30)

    observer = threading.Thread(target=update, name=phase)
    observer.start()
    try:
        output = action()
    finally:
        finished.set()
        observer.join()
    progress(total, total, phase)
    return output


def train(root, epoch):
    records = root / "records"
    if read(records / "dsw-accepted.json")["status"] != "PASS":
        raise RuntimeError("The DSW acceptance is missing")
    dest = checkpoint(root, epoch)
    receipt = records / f"train-ready-{epoch:02}.json"
    if receipt.is_file():
        if not complete_checkpoint(root, dest, epoch):
            raise RuntimeError(f"The accepted epoch {epoch} checkpoint changed")
        return read(receipt)
    if not complete_checkpoint(root, dest, epoch):
        previous = checkpoint(root, epoch - 1)
        mode = "formal" if root == STAGE else "plain"
        cmd = ["bash", str(STAGE / "code/train.sh"), mode, f"callbacks.audit.stop_after_epoch={epoch}"]
        if root == STAGE:
            cmd.append(f"trainer.num_train_epochs={horizon(epoch)}")
        if epoch > 1:
            predecessor = read(records / f"train-ready-{epoch - 1:02}.json")
            if predecessor["status"] != "PASS" or not complete_checkpoint(root, previous, epoch - 1):
                raise RuntimeError(f"Epoch {epoch - 1} is incomplete")
            cmd.append(f"trainer.resume_from_checkpoint={previous}")
        if dest.exists():
            dest.rename(dest.with_name(f"{dest.name}.incomplete-{time.time_ns()}"))
        path = records / f"train-epoch-{epoch:02}.log"

        def run():
            with path.open("ab") as log:
                subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)

        def steps():
            return read(dest.parent / "progress.json")["step"] - (epoch - 1) * STEPS_PER_EPOCH

        supervise(f"train-e{epoch:02}", STEPS_PER_EPOCH, steps, run)
    if not complete_checkpoint(root, dest, epoch):
        raise RuntimeError(f"Incomplete DDP checkpoint at epoch {epoch}")
    audit = read(dest.parent / f"training-audit-{epoch:02}.json")
    if audit["status"] != "PASS" or audit["world_size"] != 16 or audit["frozen_gradients"] != 0:
        raise RuntimeError(f"Unexpected training audit at epoch {epoch}")
    frozen = verify(RELEASE, dest)
    result = dict(status="PASS", epoch=epoch, step=epoch * STEPS_PER_EPOCH, checkpoint=str(dest),
                  node=socket.gethostname(), accepted_at=stamp(), audit=audit, frozen=frozen)
    write(receipt, result)
    return result


def score(root, epoch):
    records = root / "records"
    upstream = read(records / f"train-ready-{epoch:02}.json")
    dest = checkpoint(root, epoch)
    if upstream["status"] != "PASS" or not complete_checkpoint(root, dest, epoch):
        raise RuntimeError(f"Cannot score incomplete checkpoint for epoch {epoch}")
    result_path = records / f"navtest-epoch-{epoch:02}.json"
    if result_path.is_file():
        return read(result_path)
    out = root / "runs/navtest" / f"epoch-{epoch:02}"
    scores = supervise(f"navtest-e{epoch:02}", 3 * 380,
                       lambda: sum(read(out / "progress.json")["blocks"].values()),
                       lambda: evaluate(dest, epoch, out))
    if any(scores[v]["coverage"] != 12146 or scores[v]["seed"] != 20261121
           for v in ("v1", "v2")):
        raise RuntimeError(f"Wrong NAVTEST protocol at epoch {epoch}")
    if scores["gpu_processes_per_card"] != 4 or scores["cpu_scorers_total"] != 32:
        raise RuntimeError(f"Wrong NAVTEST concurrency at epoch {epoch}")
    row = dict(status="PASS", epoch=epoch, step=upstream["step"], checkpoint=str(dest),
               eval_node=socket.gethostname(), coverage=12146, seed=20261121,
               pdms=scores["v1"]["value"], epdms=scores["v2"]["value"],
               eval_seconds=scores["seconds"], observed_scoring_overlap=scores["observed_scoring_overlap"],
               acceptance=str(out / "accepted.json"))
    write(result_path, row)
    return row


def diagnose(epoch):
    path = RECORDS / (f"native-coc-epoch-{epoch:02}.json" if epoch else "native-coc-release.json")
    if not path.is_file():
        if epoch:
            read(RECORDS / f"navtest-epoch-{epoch:02}.json")
        with path.with_suffix(".log").open("ab") as log:
            subprocess.run([sys.executable, "-B", str(STAGE / "code/coc_checks.py"),
                            str(checkpoint(STAGE, epoch) if epoch else RELEASE), str(path)],
                           env=dict(os.environ, CUDA_VISIBLE_DEVICES=os.environ["CUDA_VISIBLE_DEVICES"].split(",")[0]),
                           stdout=log, stderr=subprocess.STDOUT, check=True)
    data = read(path)
    return dict(status=data["status"], holdout=data["holdout_count"], valid=data["valid_coc_and_trajectory"])


def probe(node):
    report = RECORDS / f"node-acceptance-{node}.json"
    command = [sys.executable, "-B", "-m", "torch.distributed.run", "--standalone", "--nproc-per-node", "16",
               str(STAGE / "code/verify_devices.py")]
    with report.with_suffix(".log").open("ab") as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    root = STAGE / "runs/dsw-smoke-a1/checkpoint-2"
    out = STAGE / "runs/node-probe" / node
    mask = os.environ["CUDA_VISIBLE_DEVICES"]
    os.environ["CUDA_VISIBLE_DEVICES"] = mask.split(",")[0]
    try:
        scores = evaluate(root, 0, out, smoke=True)
    finally:
        os.environ["CUDA_VISIBLE_DEVICES"] = mask
    reference = read(STAGE / "runs/dsw-smoke-a1/navtest/accepted.json")
    for key in ("v1", "v2"):
        if scores[key]["coverage"] != 3 or abs(scores[key]["value"] - reference[key]["value"]) > 1e-4:
            raise RuntimeError(f"Score parity failed on {node}: {key}")
    result = dict(status="PASS", node=node, device_count=16, num_scenes=3, checked_at=stamp(), scores=scores)
    write(report, result)
    ELIGIBILITY.touch()
    return {k: v for k, v in result.items() if k != "scores"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "navtest", "coc", "probe"))
    parser.add_argument("epoch", type=int)
    parser.add_argument("--node", choices=sorted(NODES))
    parser.add_argument("--variant", choices=("coc", "plain"), default="coc")
    args = parser.parse_args()
    if args.epoch < 0 or (args.variant == "plain" and args.epoch > EPOCHS):
        parser.error("Invalid epoch for the requested variant")
    actual_node = socket.gethostname().removesuffix("-master-0")
    allowed = (actual_node in NODES and socket.gethostname() == f"{actual_node}-master-0"
               and len(os.environ["CUDA_VISIBLE_DEVICES"].split(",")) == 16)
    if not allowed or (args.node and actual_node != args.node):
        raise RuntimeError("Task did not receive its authorized node and 16-card allocation")
    if args.action in ("train", "navtest") and args.epoch == 0:
        parser.error("Training and NAVTEST require a positive epoch")
    if args.action == "probe":
        if not args.node:
            parser.error("A probe must be pinned to its target JobId")
        output = probe(actual_node)
    elif args.action == "coc":
        if not ELIGIBILITY.is_file():
            raise RuntimeError("The node lacks the research acceptance marker")
        output = diagnose(args.epoch)
    else:
        if not ELIGIBILITY.is_file():
            raise RuntimeError("The node lacks the research acceptance marker")
        root = STAGE if args.variant == "coc" else STAGE.parent
        output = {"train": train, "navtest": score}[args.action](root, args.epoch)
    import json
    print(json.dumps(output, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
