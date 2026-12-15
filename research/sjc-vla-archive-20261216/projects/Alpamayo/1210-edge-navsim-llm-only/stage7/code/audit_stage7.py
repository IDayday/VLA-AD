"""Publish completed epoch checkpoints without interrupting the training schedule."""
from math import isclose
import os
from pathlib import Path

import torch

from joint import Audit, shared_status
from poollib.common import atomic
from poollib.monitor import progress
from stage5_state import wait_for_checkpoint


class EpochAudit(Audit):
    def __init__(self, stop_after_epoch, steps_per_epoch, expected_total, world_size):
        super().__init__(stop_after_epoch)
        self.steps = steps_per_epoch
        self.total = expected_total
        self.world = world_size

    def on_train_begin(self, args, state, control, train_dataloader, **kwargs):
        assert args.world_size == self.world and state.max_steps == self.total
        assert args.per_device_train_batch_size == 1 and not args.dataloader_drop_last
        accumulation = args.gradient_accumulation_steps
        assert accumulation == (4 if self.world == 16 else 1)
        batches = len(train_dataloader)
        assert (batches + accumulation - 1) // accumulation == self.steps
        super().on_train_begin(args, state, control, **kwargs)
        if state.is_world_process_zero:
            atomic(self.out / "layout.json", dict(status="PASS", world_size=self.world,
                batches_per_rank=batches, accumulation=accumulation,
                examples=len(train_dataloader.dataset), steps_per_epoch=self.steps,
                total=self.total, resumed_at=state.global_step,
                warmup_steps=args.get_warmup_steps(state.max_steps)))

    def on_step_end(self, args, state, control, **kwargs):
        super().on_step_end(args, state, control, **kwargs)
        if state.is_world_process_zero and os.environ.get("COMPUTE_POOL_RUN_DIR"):
            if state.global_step == 1 or state.global_step % 10 == 0:
                progress(state.global_step, state.max_steps, "training")

    def on_save(self, args, state, control, **kwargs):
        epoch = round(state.epoch)
        if not isclose(state.epoch, epoch, abs_tol=1e-6) or state.global_step != epoch * self.steps:
            raise ValueError(f"Unexpected checkpoint at epoch {state.epoch}, step {state.global_step}")
        status = 1
        if state.is_world_process_zero:
            checkpoint = Path(args.output_dir) / f"checkpoint-{state.global_step}"
            try:
                files = wait_for_checkpoint(checkpoint, self.world)
                atomic(checkpoint.parent / f"epoch-{epoch:02}.json", dict(status="PASS", epoch=epoch,
                    step=state.global_step, max_steps=state.max_steps, world_size=self.world,
                    checkpoint=str(checkpoint), files=files))
                if os.environ.get("COMPUTE_POOL_RUN_DIR"):
                    progress(state.global_step, state.max_steps, "training")
            except Exception:
                import traceback
                traceback.print_exc()
                status = 2
        shared_status(status, args.device)
