"""Run one interval of Edge flow matching and publish durable half-epoch receipts."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from transformers import TrainerCallback, set_seed

from alpamayo2edge_sft.train_hf import Alpamayo2EdgeTrainer, training_arguments
from loop_depth import DepthLoopEdge as LoopEdge

ROOT = Path(os.environ["LOOP_TASK"])
SOURCE = Path(os.environ["UPSTREAM"])
START = SOURCE / "runs/g2-through-epoch-006/checkpoint-5268"
TRAIN_ROWS = 84225


def publish(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2) + "\n")
    temp.replace(path)


class HalfEpochCheckpoints(TrainerCallback):
    def __init__(self, groups_dir, num_samples, batch):
        self.groups_dir = groups_dir
        self.epoch_steps = math.ceil(num_samples / batch)
        self.midpoint_step = math.ceil(num_samples / (2 * batch))

    def on_step_end(self, args, state, control, **kwargs):
        within = (state.global_step - 1) % self.epoch_steps + 1
        control.should_save |= within in (self.midpoint_step, self.epoch_steps)
        return control

    def on_save(self, args, state, control, **kwargs):
        if torch.distributed.is_initialized():
            torch.distributed.barrier()
        if not state.is_world_process_zero:
            return
        epoch, offset = divmod(state.global_step, self.epoch_steps)
        if offset not in (0, self.midpoint_step):
            return
        half = 2 * epoch + (offset != 0)
        directory = Path(args.output_dir) / f"checkpoint-{state.global_step}"
        files = ["model.safetensors", "optimizer.pt", "scheduler.pt", "trainer_state.json"]
        if args.world_size > 1:
            files.extend(f"rng_state_{rank}.pth" for rank in range(args.world_size))
        if any(not (directory / name).is_file() for name in files):
            raise RuntimeError(f"Incomplete checkpoint {directory}")
        publish(
            self.groups_dir / f"half-{half:03}.json",
            {"status": "PASS", "global_step": state.global_step, "half": half,
             "epoch": half / 2, "checkpoint": str(directory), "files": files},
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("group", type=int, choices=[5, 6, 7])
    parser.add_argument("end_epoch", type=int)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.end_epoch != 2:
        parser.error("the depth comparison trains for exactly 2 epochs")
    cfg = OmegaConf.load(SOURCE / "configs/g2.yaml")
    run = ROOT / ("work/train-smoke" if args.smoke else "runs") / f"g{args.group}"
    cfg.paths.output_dir = str(run)
    cfg.trainer.num_train_epochs = args.end_epoch
    cfg.trainer.warmup_steps = math.ceil(2 * math.ceil(TRAIN_ROWS / 64) * 0.04)
    cfg.trainer.eval_strategy = "no"
    cfg.trainer.save_strategy = "no"
    cfg.trainer.ddp_find_unused_parameters = False
    if args.smoke:
        cfg.data.train_dataset.limit = 100
        cfg.trainer.max_steps = 2
        cfg.trainer.warmup_steps = 0
    set_seed(cfg.seed)
    train_args = training_arguments(cfg)
    if train_args.world_size != 16:
        raise ValueError(f"Expected 16 ranks, received {train_args.world_size}")
    torch.cuda.set_device(train_args.device)
    model = LoopEdge.from_pretrained(
        str(args.resume or START), loop_group=args.group, dtype=torch.float32,
        attn_implementation="sdpa", require_complete_weights=True,
    )
    dataset = instantiate(cfg.data.train_dataset, _partial_=True, _convert_="partial")(
        model_config=model.config
    )
    collator = instantiate(cfg.data.collator, _partial_=True, _convert_="partial")(
        model_config=model.config
    )
    if not args.smoke and len(dataset) != TRAIN_ROWS:
        raise ValueError(f"TRAIN manifest has {len(dataset)} rows")
    callbacks = [] if args.smoke else [HalfEpochCheckpoints(run / "published", len(dataset), 64)]
    trainer = Alpamayo2EdgeTrainer(
        model=model, args=train_args, train_dataset=dataset, data_collator=collator,
        processing_class=collator.data_processor.processor, callbacks=callbacks,
    )
    if trainer.is_world_process_zero():
        parameters = dict(model.named_parameters())
        publish(run / "training-identity.json", {
            "group": args.group,
            "train_count": len(dataset),
            "train_manifest_sha256": hashlib.sha256(
                (Path(cfg.data.train_dataset.index_dir) / "TRAIN.json").read_bytes()
            ).hexdigest(),
            "initial_weights": str(START),
            "total_parameters": sum(x.numel() for x in parameters.values()),
            "trainable": {name: x.numel() for name, x in parameters.items() if x.requires_grad},
        })
    result = trainer.train(resume_from_checkpoint=str(args.resume) if args.resume else None)
    if trainer.is_world_process_zero():
        publish(run / f"end-{args.end_epoch:03}.json", {
            "status": "PASS", "group": args.group, "metrics": result.metrics,
            "step": trainer.state.global_step, "checkpoint_epoch": trainer.state.epoch,
            "memory_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        })
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
