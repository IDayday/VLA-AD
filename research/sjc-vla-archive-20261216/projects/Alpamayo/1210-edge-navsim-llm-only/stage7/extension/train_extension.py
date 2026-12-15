"""Resume joint SFT with the two-epoch low-peak schedule."""
from math import cos, isclose, pi
import os
from pathlib import Path

import torch

from alpamayo2edge_sft import train_hf
from joint import UPDATE_PROBES
from poollib.common import atomic, read


def multiplier(completed, start, total, warmup, floor):
    # LambdaLR is indexed by the number of completed updates.
    t = min(max(completed - start + 1, 1), total - start)
    if t <= warmup:
        return floor + (1 - floor) * (t - 1) / (warmup - 1)
    phase = (t - warmup) / (total - start - warmup)
    return floor + (1 - floor) * (1 + cos(pi * phase)) / 2


class ExtensionTrainer(train_hf.Alpamayo2EdgeTrainer):
    def create_scheduler(self, num_training_steps, optimizer=None):
        if self.lr_scheduler is None:
            self.start = int(os.environ["EDGE_EXT_START"])
            self.total = num_training_steps
            self.warmup = int(os.environ["EDGE_EXT_WARMUP"])
            self.floor = float(os.environ["EDGE_EXT_FLOOR"]) / self.args.learning_rate
            assert 1 < self.warmup < self.total - self.start
            self.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer or self.optimizer, self.factor)
            self._created_lr_scheduler = True
        return self.lr_scheduler

    def factor(self, completed):
        return multiplier(completed, self.start, self.total, self.warmup, self.floor)

    def _load_optimizer_and_scheduler(self, checkpoint):
        scheduler = self.lr_scheduler
        peaks = scheduler.base_lrs.copy()
        super()._load_optimizer_and_scheduler(checkpoint)
        loaded = read(Path(checkpoint) / "trainer_state.json")["global_step"]
        assert self.start <= loaded < self.total and scheduler.last_epoch == loaded
        assert len(peaks) == 2 and isclose(peaks[1], peaks[0] * 4)
        if loaded == self.start:
            assert all(isclose(g["lr"], p * self.floor, rel_tol=1e-8)
                       for g, p in zip(self.optimizer.param_groups, peaks, strict=True))
        scheduler.base_lrs = peaks
        scheduler._last_lr = [peak * self.factor(loaded) for peak in peaks]
        for group, peak, lr in zip(self.optimizer.param_groups, peaks, scheduler._last_lr, strict=True):
            group["initial_lr"] = peak
            group["lr"] = lr
        if self.is_world_process_zero():
            named = dict(self.model.named_parameters())
            state = self.optimizer.state
            steps = {name: int(state[named[name]]["step"].item()) for name in UPDATE_PROBES}
            assert all(step == loaded for step in steps.values()), steps
            assert all(state[named[name]]["exp_avg"].view(-1).abs().max().item() > 0
                       and state[named[name]]["exp_avg_sq"].view(-1).max().item() > 0
                       for name in UPDATE_PROBES)
            atomic(Path(self.args.output_dir) / f"optimizer-resume-{loaded}.json",
                   dict(status="PASS", checkpoint=str(checkpoint), step=loaded, adam_steps=steps,
                        rates=scheduler.get_last_lr(), peaks=peaks, warmup=self.warmup, total=self.total))


if __name__ == "__main__":
    train_hf.Alpamayo2EdgeTrainer = ExtensionTrainer
    train_hf.train()
