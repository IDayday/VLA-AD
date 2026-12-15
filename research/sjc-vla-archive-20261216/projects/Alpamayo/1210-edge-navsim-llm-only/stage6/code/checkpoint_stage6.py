"""Save the sampler position with each complete, recoverable joint checkpoint."""
from pathlib import Path
import math
import torch
import torch.distributed as dist

from formal_audit import FormalCheckpointAudit
from screen import digest, read, retry, write


class WeightedAudit(FormalCheckpointAudit):
    def on_pre_optimizer_step(self, args, state, control, model, **kwargs):
        weights = getattr(model, "pending_sample_weights", [])
        expected = args.gradient_accumulation_steps
        if weights and len(weights) != expected:
            raise ValueError(f"Expected {expected} local microbatches, got {len(weights)}")
        roster = getattr(self, "roster_meta", None)
        if roster is None:
            self.roster_meta = read(Path(self.roster).parent / "roster-accepted.json")
            roster = self.roster_meta
        steps = roster["optimizer_steps_per_epoch"]
        if weights and (state.global_step == 0 or (state.global_step + 1) % steps == 0):
            count = torch.stack(weights).float().sum()
            if dist.is_initialized():
                dist.all_reduce(count)
            effective = float(count)
            target = expected * args.world_size
            if not math.isclose(effective, target, rel_tol=0, abs_tol=1e-3):
                raise ValueError(f"Actual sample weights sum to {effective}, expected {target}")
            if state.is_world_process_zero:
                retry(write, Path(args.output_dir) / f"weights-step-{state.global_step+1:05}.json",
                      dict(status="PASS",step=state.global_step+1,world_size=args.world_size,
                           accumulation=expected,normalized_weight_sum=effective,target=target))
        if weights:
            model.pending_sample_weights.clear()
        return super().on_pre_optimizer_step(args,state,control,model,**kwargs)

    def on_save(self, args, state, control, train_dataloader, **kwargs):
        dataset = train_dataloader.dataset
        epoch = math.floor(state.epoch or 0)
        at_end = math.isclose(state.epoch or 0, round(state.epoch or 0), abs_tol=1e-7)
        folder = Path(args.output_dir) / f"checkpoint-{state.global_step}"
        folder.mkdir(parents=True, exist_ok=True)
        retry(write, folder / f"sampler-state-{args.process_index:02}.json", dict(
            status="PASS",rank=args.process_index,world_size=args.world_size,data_seed=dataset.seed,
            next_epoch=epoch,completed_epoch=float(state.epoch or 0),epoch_complete=at_end,
            optimizer_step=state.global_step,global_batch=dataset.batch,
            roster_sha256=digest(Path(self.roster)),source_weights={"navsim":1.0,"simscale4":0.5}))
        return super().on_save(args, state, control, **kwargs)

    def __init__(self, stop_after_epoch, roster, checkpoint_deadline=0, resume_every=2048):
        super().__init__(stop_after_epoch, checkpoint_deadline, resume_every)
        self.roster = roster

    def record_checkpoint(self, args, state, output, folder, files):
        for rank in range(args.world_size):
            sampler = read(folder / f"sampler-state-{rank:02}.json")
            if sampler["optimizer_step"] != state.global_step or sampler["rank"] != rank:
                raise ValueError("Sampler state does not match the saved optimizer")
        super().record_checkpoint(args, state, output, folder, files)
