"""Keep optimizer moments while starting an explicit, lower-peak extension schedule."""
import os
import math
from pathlib import Path
from screen import read
import torch
from profiled_train import TimedTrainer,train_hf


def multiplier(global_step,start,length,warmup=100,floor=.01):
    step=max(0,min(length,global_step-start))
    if step<warmup:
        return step/(warmup-1)
    phase=(step-warmup)/(length-warmup)
    return floor+(1-floor)*.5*(1+math.cos(math.pi*phase))


class AdaptiveTrainer(TimedTrainer):
    def create_scheduler(self,num_training_steps,optimizer=None):
        if "STAGE6_SCHEDULE_START_STEP" not in os.environ:
            return super().create_scheduler(num_training_steps,optimizer)
        if self.lr_scheduler is None:
            self.extension_start=int(os.environ["STAGE6_SCHEDULE_START_STEP"])
            self.extension_length=int(os.environ["STAGE6_SCHEDULE_STEPS"])
            self.lr_scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer or self.optimizer,
               lambda step:multiplier(step,self.extension_start,self.extension_length))
            self._created_lr_scheduler=True
        return self.lr_scheduler

    def _load_optimizer_and_scheduler(self,checkpoint):
        scheduler=getattr(self.lr_scheduler,"scheduler",self.lr_scheduler)
        peaks=list(scheduler.base_lrs) if hasattr(self,"extension_start") else None
        super()._load_optimizer_and_scheduler(checkpoint)
        if peaks is not None:
            loaded_step=int(read(Path(checkpoint)/"trainer_state.json")["global_step"])
            if not self.extension_start<=loaded_step<=self.extension_start+self.extension_length:
                raise ValueError("Resume checkpoint lies outside the configured extension schedule")
            scheduler.base_lrs=peaks
            scheduler.last_epoch=loaded_step
            scheduler._last_lr=[p*multiplier(loaded_step,self.extension_start,self.extension_length) for p in peaks]
            for group,peak,lr in zip(self.optimizer.param_groups,peaks,scheduler._last_lr,strict=True):
                group["initial_lr"]=peak
                group["lr"]=lr


if __name__=="__main__":
    train_hf.Alpamayo2EdgeTrainer=AdaptiveTrainer
    train_hf.train()
