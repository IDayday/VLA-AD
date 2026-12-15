"""Record complete epoch checkpoints from rank zero before releasing their evaluations."""

import math
from pathlib import Path

import torch.distributed as dist

from joint import Audit, shared_status
from screen import retry, write

from stage5_state import wait_for_checkpoint

class CheckpointAudit(Audit):
    def on_save(self, args, state, control, **kwargs):
        if dist.is_initialized():
            dist.barrier()
        if state.is_world_process_zero:
            try:
                output = Path(args.output_dir)
                folder = output / f"checkpoint-{state.global_step}"
                files = wait_for_checkpoint(folder, args.world_size)
                self.record_checkpoint(args, state, output, folder, files)
            except Exception as error:
                try:
                    shared_status(2, args.device)
                finally:
                    raise error
        shared_status(1, args.device)

    def record_checkpoint(self, args, state, output, folder, files):
        if args.save_strategy == "epoch":
            epoch = round(state.epoch)
            if not math.isclose(epoch, state.epoch, abs_tol=1e-6):
                raise ValueError(f"Training checkpoint must be at an epoch boundary: {state.epoch}")
            retry(write, output / f"epoch-{epoch:02}.json",
                  dict(status="PASS", epoch=epoch, checkpoint=str(folder), step=state.global_step,
                       max_steps=state.max_steps, world_size=args.world_size, files=files))
