"""Run the four-epoch ViT and CoT SFT campaign on an accepted public worker."""

import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time

from campaign import STEPS_PER_EPOCH, training_complete
import run_evaluation
from stage2_job import ELIGIBILITY, NODES, RELEASE, STAGE, read, stamp, supervise, write
from verify_frozen import index


ROOT = Path(__file__).resolve().parents[1]
RECORDS = ROOT / "records"
GROUP = "edge1210-coc-g2"
RUNS = ROOT / "runs/g2"
TRAIN = RUNS / "train"
CONFIG = ROOT / "protocol.json"
EPOCHS = 4
SEED = 20261121
VIT_WEIGHT = "vlm.model.visual.embeddings.patch_embedding.weight"
PROJECTOR_WEIGHT = "vlm.model.projector.linear_fc2.weight"


def checkpoint(epoch):
    return TRAIN / f"checkpoint-{epoch * STEPS_PER_EPOCH}"


def evaluate(dest, epoch, output, smoke=False):
    run_evaluation.SEL = ROOT.parent / "work/evaluation"
    return run_evaluation.run(GROUP, epoch, dest, "TEST", output,
                              workers_per_card=1 if smoke else 4, smoke=smoke, seed=SEED)


def audit_saved_weights(dest, train_projector):
    import torch
    from safetensors import safe_open

    original = index(RELEASE)
    saved = index(dest)
    if original.keys() != saved.keys():
        raise RuntimeError("Saved visual weights differ in structure from the release")
    names = [VIT_WEIGHT, PROJECTOR_WEIGHT] if train_projector else [
        VIT_WEIGHT, *(name for name in original if name.startswith("vlm.model.projector."))
    ]
    changed = []
    for name in names:
        with safe_open(str(original[name][0]), framework="pt") as before, safe_open(str(saved[name][0]), framework="pt") as after:
            actual = after.get_tensor(name)
            if not torch.equal(before.get_tensor(name).to(actual.dtype), actual):
                changed.append(name)
    if set(changed) != ({VIT_WEIGHT, PROJECTOR_WEIGHT} if train_projector else {VIT_WEIGHT}):
        raise RuntimeError(f"Unexpected saved visual weight changes at {dest}: {changed}")
    return dict(checked_tensors=names, changed_tensors=changed)


def run_training(output, epoch, train_projector, log_path, *, previous=None, smoke=False):
    command = [sys.executable, "-B"]
    if not smoke:
        command += ["-m", "torch.distributed.run", "--standalone", "--nproc-per-node", "16", "--module"]
    else:
        command += ["-m"]
    command += ["alpamayo2edge_sft.train_hf", "--config-path", str(STAGE / "configs"), "--config-name", "coc",
                "model._target_=vit_joint.VisualJointModel.from_pretrained", f"+model.train_projector={str(train_projector).lower()}",
                "callbacks.audit._target_=vit_joint.VisualAudit", f"callbacks.audit.stop_after_epoch={epoch}",
                f"paths.output_dir={output}", f"trainer.num_train_epochs={EPOCHS}",
                "trainer.run_name=edge-navsim-vit-autovla-coc", f"hydra.run.dir={ROOT / 'work/hydra'}",
                "hydra.output_subdir=null"]
    if previous is not None:
        command.append(f"trainer.resume_from_checkpoint={previous}")
    if smoke:
        command += ["model.audit_isolation=true", "trainer.max_steps=2", "trainer.warmup_steps=0",
                    "trainer.gradient_accumulation_steps=1", "trainer.dataloader_num_workers=0",
                    "trainer.save_strategy=steps", "trainer.save_steps=2", "data.train_dataset.limit=16"]
    with tempfile.TemporaryDirectory(prefix="edge1210-vit-", dir="/dev/shm") as tmp, log_path.open("ab") as log:
        subprocess.run(command, env=dict(os.environ, TMPDIR=tmp), stdout=log, stderr=subprocess.STDOUT, check=True)


def smoke(train_projector):
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    out = ROOT / "runs" / ("dsw-vit-projector" if train_projector else "dsw-vit-only")
    train_log = RECORDS / (out.name + ".log")
    dest = out / "checkpoint-2"
    audit_path = out / "training-audit-04.json"
    if not (audit_path.is_file() and (dest / "trainer_state.json").is_file()):
        run_training(out, EPOCHS, train_projector, train_log, smoke=True)
    audit = read(audit_path)
    isolated = audit["isolated_expert_backward"]
    if (audit["status"], audit["world_size"], audit["train_projector"], audit["frozen_gradients"]) != (
            "PASS", 1, train_projector, 0):
        raise RuntimeError("Unexpected DSW audit")
    if isolated != dict(llm_grad=False, lm_head_grad=False, expert_grad=True, vit_grad=False, projector_grad=False):
        raise RuntimeError("The isolated action loss crossed into the VLM")
    weights = audit_saved_weights(dest, train_projector)
    navtest = evaluate(dest, 0, out / "navtest-vit", smoke=True)
    if any(navtest[version]["coverage"] != 3 for version in ("v1", "v2")):
        raise RuntimeError("DSW NAVTEST smoke lacks complete coverage")
    result = dict(status="PASS", accepted_at=stamp(), train_projector=train_projector,
                  audit=audit, checkpoint=str(dest), weights=weights, navtest=navtest)
    write(RECORDS / (out.name + "-accepted.json"), result)
    return result


def train(epoch, train_projector):
    dest = checkpoint(epoch)
    if not training_complete(dest, epoch):
        previous = checkpoint(epoch - 1) if epoch > 1 else None
        if previous is not None and not training_complete(previous, epoch - 1):
            raise RuntimeError(f"Incomplete previous checkpoint: {previous}")
        if dest.exists():
            dest.rename(dest.with_name(f"{dest.name}.incomplete-{time.time_ns()}"))
        supervise(f"train-e{epoch:02}", STEPS_PER_EPOCH,
                  lambda: read(TRAIN / "progress.json")["step"] - (epoch - 1) * STEPS_PER_EPOCH,
                  lambda: run_training(TRAIN, epoch, train_projector, RECORDS / f"train-epoch-{epoch:02}.log",
                                       previous=previous))
    if not training_complete(dest, epoch):
        raise RuntimeError(f"Incomplete ViT checkpoint: {dest}")
    audit = read(TRAIN / f"training-audit-{epoch:02}.json")
    if (audit["status"], audit["world_size"], audit["train_projector"], audit["frozen_gradients"]) != (
            "PASS", 16, train_projector, 0):
        raise RuntimeError(f"Unexpected ViT training audit at epoch {epoch}")
    row = dict(status="PASS", epoch=epoch, step=epoch * STEPS_PER_EPOCH, checkpoint=str(dest),
               node=socket.gethostname(), accepted_at=stamp(), audit=audit,
               weights=audit_saved_weights(dest, train_projector))
    write(RECORDS / f"train-ready-{epoch:02}.json", row)
    return row


def score(epoch):
    dest = checkpoint(epoch)
    if not training_complete(dest, epoch) or read(RECORDS / f"train-ready-{epoch:02}.json")["status"] != "PASS":
        raise RuntimeError(f"Cannot score an incomplete ViT checkpoint: {dest}")
    output = RUNS / "navtest" / f"epoch-{epoch:02}"
    scores = supervise(f"navtest-e{epoch:02}", 3 * 380,
                       lambda: sum(read(output / "progress.json")["blocks"].values()),
                       lambda: evaluate(dest, epoch, output))
    if (scores["gpu_processes_per_card"] != 4 or scores["cpu_scorers_total"] != 32
            or any((scores[key]["coverage"], scores[key]["seed"]) != (12146, SEED) for key in ("v1", "v2"))):
        raise RuntimeError(f"Unexpected ViT NAVTEST protocol at epoch {epoch}")
    row = dict(status="PASS", epoch=epoch, step=epoch * STEPS_PER_EPOCH, checkpoint=str(dest),
               eval_node=socket.gethostname(), coverage=12146, seed=SEED, pdms=scores["v1"]["value"],
               epdms=scores["v2"]["value"], eval_seconds=scores["seconds"],
               observed_scoring_overlap=scores["observed_scoring_overlap"], acceptance=str(output / "accepted.json"))
    write(RECORDS / f"navtest-epoch-{epoch:02}.json", row)
    return row


def native(epoch):
    path = RECORDS / f"native-coc-epoch-{epoch:02}.json"
    if not path.is_file():
        with path.with_suffix(".log").open("ab") as log:
            subprocess.run([sys.executable, "-B", str(STAGE / "code/coc_checks.py"), str(checkpoint(epoch)), str(path)],
                           env=dict(os.environ, CUDA_VISIBLE_DEVICES=os.environ["CUDA_VISIBLE_DEVICES"].split(",")[0]),
                           stdout=log, stderr=subprocess.STDOUT, check=True)
    return read(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("smoke", "train", "navtest", "coc"))
    parser.add_argument("epoch", nargs="?", type=int, choices=range(1, EPOCHS + 1))
    parser.add_argument("--train-projector", action="store_true")
    args = parser.parse_args()
    RECORDS.mkdir(parents=True, exist_ok=True)
    if args.action == "smoke":
        output = smoke(args.train_projector)
    else:
        if args.epoch is None:
            parser.error("An epoch is required for production")
        host = socket.gethostname()
        if (host not in {f"{node}-master-0" for node in NODES} or not ELIGIBILITY.is_file()
                or len(os.environ["CUDA_VISIBLE_DEVICES"].split(",")) != 16):
            raise RuntimeError("The task did not receive an accepted 16-card worker")
        if args.action == "train":
            output = train(args.epoch, read(CONFIG)["train_projector"])
        else:
            output = {"navtest": score, "coc": native}[args.action](args.epoch)
    print(json.dumps(output, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
