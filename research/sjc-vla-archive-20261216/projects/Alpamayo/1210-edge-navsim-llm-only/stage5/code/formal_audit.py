"""Save epoch results and recoverable checkpoints before the DLC lease ends."""

import math
from time import time

from joint import shared_status
from screen import retry, write
from stage5_audit import CheckpointAudit


def at_epoch_end(state):
    return math.isclose(state.epoch, round(state.epoch), abs_tol=1e-7)


class FormalCheckpointAudit(CheckpointAudit):
    def __init__(self, stop_after_epoch, checkpoint_deadline=0, resume_every=2048):
        super().__init__(stop_after_epoch)
        self.checkpoint_deadline = checkpoint_deadline
        self.resume_every = resume_every
        self.deadline_stop = False

    def on_step_end(self, args, state, control, **kwargs):
        super().on_step_end(args, state, control, **kwargs)
        step = state.global_step
        if self.checkpoint_deadline and step % 8 == 0:
            expiring = int(state.is_world_process_zero and time() >= self.checkpoint_deadline)
            self.deadline_stop = shared_status(expiring, args.device) == 1
            if self.deadline_stop:
                control.should_training_stop = True
        if not at_epoch_end(state) and (step == 128 or step % self.resume_every == 0 or self.deadline_stop):
            control.should_save = True
        return control

    def on_epoch_end(self, args, state, control, **kwargs):
        super().on_epoch_end(args, state, control, **kwargs)
        if not at_epoch_end(state):
            # DefaultFlowCallback also requests an epoch save on an early
            # exit inside an epoch. The step callback has saved that point.
            control.should_save = False
        return control

    def record_checkpoint(self, args, state, output, folder, files):
        epoch_end = at_epoch_end(state)
        epoch = round(state.epoch) if epoch_end else state.epoch
        receipt = dict(status="PASS", epoch=epoch, checkpoint=str(folder),
                       step=state.global_step, max_steps=state.max_steps,
                       world_size=args.world_size, files=files)
        if epoch_end:
            retry(write, output / f"epoch-{epoch:02}.json", receipt)
        retry(write, output / "resume-ready.json", receipt)
        if state.global_step == state.max_steps and epoch_end:
            retry(write, output / "final-checkpoint.json", receipt)
        if self.deadline_stop:
            retry(write, output / "lease-handoff.json", dict(
                status="PASS", reason="DLC lease nearing expiry", checkpoint=receipt,
                checkpoint_deadline=self.checkpoint_deadline,
            ))
