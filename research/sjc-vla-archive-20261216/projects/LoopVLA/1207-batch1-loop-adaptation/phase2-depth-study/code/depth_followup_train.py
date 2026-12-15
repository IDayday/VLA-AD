"""Resume the two- and three-pass runs from their own epoch-two Trainer states."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from transformers import TrainerCallback, set_seed

from depth_followup import END_EPOCH, EPOCH_STEPS, GROUPS, RUNS, START_HALF, shallow_checkpoint, start_run
from training import Alpamayo2EdgeTrainer, HalfEpochCheckpoints, LoopEdge, SOURCE, TRAIN_ROWS, publish, training_arguments


class ResumeReceipt(TrainerCallback):
    def __init__(self, directory, initial_step, checkpoint):
        self.directory = directory
        self.initial_step = initial_step
        self.checkpoint = checkpoint

    def on_train_begin(self, args, state, control, optimizer=None, lr_scheduler=None, **kwargs):
        if state.global_step != self.initial_step or state.max_steps != END_EPOCH * EPOCH_STEPS:
            raise RuntimeError(f"Unexpected resume step or horizon: {state.global_step}/{state.max_steps}")
        if lr_scheduler.state_dict()["last_epoch"] != self.initial_step or not optimizer.state:
            raise RuntimeError("Optimizer or scheduler did not restore the checkpoint state")
        if state.is_world_process_zero:
            publish(self.directory / "resume.json", {
                "status": "PASS", "checkpoint": str(self.checkpoint), "step": state.global_step,
                "max_steps": state.max_steps, "warmup_steps": args.warmup_steps,
                "restored_learning_rates": [group["lr"] for group in optimizer.param_groups],
            })

    def on_log(self, args, state, control, logs=None, optimizer=None, **kwargs):
        if state.is_world_process_zero and state.global_step == self.initial_step + 1 and logs and "loss" in logs:
            if not math.isfinite(logs["loss"]):
                raise RuntimeError("The initial resumed training step had a nonfinite loss")
            publish(self.directory / "first-step.json", {
                "status": "PASS", "step": state.global_step, "loss": logs["loss"],
                "next_step_learning_rates": [group["lr"] for group in optimizer.param_groups],
            })


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("group", type=int, choices=GROUPS)
    parser.add_argument("--from-half", type=int, default=START_HALF, choices=range(START_HALF, 2 * END_EPOCH))
    args = parser.parse_args()
    run = RUNS / f"g{args.group}"
    original = start_run(args.group)
    receipt = shallow_checkpoint(args.group, args.from_half)
    checkpoint = Path(receipt["checkpoint"])
    cfg = OmegaConf.load(SOURCE / "configs/g2.yaml")
    cfg.paths.output_dir = str(run)
    cfg.trainer.num_train_epochs = END_EPOCH
    cfg.trainer.warmup_steps = math.ceil(2 * EPOCH_STEPS * 0.04)
    cfg.trainer.eval_strategy = "no"
    cfg.trainer.save_strategy = "no"
    cfg.trainer.ddp_find_unused_parameters = False
    set_seed(cfg.seed)
    train_args = training_arguments(cfg)
    if train_args.world_size != 16 or train_args.ignore_data_skip:
        raise ValueError("Checkpoint resumption requires 16 ranks and restoration of data position")
    torch.cuda.set_device(train_args.device)
    model = LoopEdge.from_pretrained(
        str(checkpoint), loop_group=args.group, dtype=torch.float32,
        attn_implementation="sdpa", require_complete_weights=True,
    )
    dataset = instantiate(cfg.data.train_dataset, _partial_=True, _convert_="partial")(
        model_config=model.config
    )
    collator = instantiate(cfg.data.collator, _partial_=True, _convert_="partial")(
        model_config=model.config
    )
    if len(dataset) != TRAIN_ROWS:
        raise ValueError(f"TRAIN manifest has {len(dataset)} rows")
    trainer = Alpamayo2EdgeTrainer(
        model=model, args=train_args, train_dataset=dataset, data_collator=collator,
        processing_class=collator.data_processor.processor,
        callbacks=[HalfEpochCheckpoints(run / "published", len(dataset), 64),
                   ResumeReceipt(run, receipt["global_step"], checkpoint)],
    )
    if trainer.is_world_process_zero():
        with (original / "training-identity.json").open() as source:
            identity = json.load(source)
        manifest = Path(cfg.data.train_dataset.index_dir) / "TRAIN.json"
        parameters = dict(model.named_parameters())
        if (identity["train_manifest_sha256"] != hashlib.sha256(manifest.read_bytes()).hexdigest()
                or identity["total_parameters"] != sum(value.numel() for value in parameters.values())
                or identity["trainable"] != {name: value.numel() for name, value in parameters.items()
                                             if value.requires_grad}):
            raise RuntimeError("TRAIN manifest or parameter scope changed from the two-epoch run")
    result = trainer.train(resume_from_checkpoint=str(checkpoint))
    if trainer.is_world_process_zero():
        if trainer.state.global_step != END_EPOCH * EPOCH_STEPS:
            raise RuntimeError("Training ended before the final continuation checkpoint")
        shallow_checkpoint(args.group, 2 * END_EPOCH)
        publish(run / f"end-{END_EPOCH:03}.json", {
            "status": "PASS", "group": args.group, "metrics": result.metrics,
            "step": trainer.state.global_step, "checkpoint_epoch": trainer.state.epoch,
            "memory_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        })
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
