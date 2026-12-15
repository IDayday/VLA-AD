"""Use the existing trainer with bounded input and CUDA event measurements."""

from collections import defaultdict
from datetime import timedelta
import os
from pathlib import Path
from time import perf_counter

import torch
import torch.distributed as dist
from transformers import Trainer, TrainerCallback

from alpamayo2edge_sft import train_hf
from screen import write


def chunked_allreduce(group, bucket: dist.GradBucket) -> torch.futures.Future[torch.Tensor]:
    """Average FP32 gradients with communication chunks no larger than 25 MiB."""
    buffer = bucket.buffer()
    if buffer.dtype != torch.float32:
        raise ValueError("Expected FP32 gradient buckets in the Stage 5 DDP recipe")
    chunk_elements = (25 * 1024**2) // buffer.element_size()
    buffer.div_(dist.get_world_size(group))
    pending = [dist.all_reduce(chunk, group=group, async_op=True).get_future()
               for chunk in buffer.split(chunk_elements)]

    def complete(operations):
        for operation in operations.value():
            operation.value()
        return buffer

    return torch.futures.collect_all(pending).then(complete)


def staged_allreduce(state, bucket: dist.GradBucket) -> torch.futures.Future[torch.Tensor]:
    """Drain backward compute before launching host-staged RDMA collectives."""
    buffer = bucket.buffer()
    if buffer.dtype != torch.float32:
        raise ValueError("Expected FP32 gradient buckets in the Stage 5 DDP recipe")
    ready = torch.futures.Future()
    state["buckets"].append((buffer, ready))
    if bucket.is_last():
        gradients = [gradient for gradient, _ in state["buckets"]]
        ranks = dist.get_world_size(state["group"])
        for gradient in gradients:
            gradient.div_(ranks)
        packed = None
        if state.get("pack"):
            lengths = [gradient.numel() for gradient in gradients]
            if "buffer" not in state:
                state["buffer"] = buffer.new_empty(sum(lengths))
            packed = state["buffer"]
            views = packed.split(lengths)
            torch._foreach_copy_(views, gradients)
        payload = gradients if packed is None else [packed]
        chunk_mib = 25 if packed is None else 128
        chunk_elements = (chunk_mib * 1024**2) // buffer.element_size()
        if buffer.is_cuda:
            torch.cuda.synchronize(buffer.device)
        if group := state.pop("resume_group", None):
            # Let every rank drain its first resumed backward before submitting
            # the host-staged reductions. The checkpoint load can skew startup.
            dist.barrier(group=group)
        for gradient in payload:
            for chunk in gradient.split(chunk_elements):
                dist.all_reduce(chunk, group=state["group"])
        if packed is not None:
            torch._foreach_copy_(gradients, views)
        if buffer.is_cuda:
            torch.cuda.synchronize(buffer.device)
        for gradient, future in state["buckets"]:
            future.set_result(gradient)
        state["buckets"].clear()
    return ready


class ShortRun(TrainerCallback):
    def __init__(self, optimizer_steps):
        self.optimizer_steps = optimizer_steps

    def on_train_begin(self, args, state, control, **kwargs):
        self.stop_step = state.global_step + self.optimizer_steps

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step >= self.stop_step:
            control.should_training_stop = True
            control.should_save = False
        return control


class TimedTrainer(train_hf.Alpamayo2EdgeTrainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.timing_root = Path(os.environ["STAGE5_PROFILE_DIR"])
        self.first_profile_step = None
        self.timing_rows = defaultdict(lambda: dict(forward=[], backward=[], synchronized=[]))
        self.saved_profile = False
        self.fuse_log_metrics = os.environ.get("STAGE5_FUSE_LOG_METRICS", "1") == "1"
        self.enable_chunked_allreduce = os.environ.get("STAGE5_CHUNK_ALLREDUCE") == "1"
        self.enable_staged_allreduce = os.environ.get("STAGE5_STAGED_ALLREDUCE") == "1"
        self.pack_staged_allreduce = os.environ.get("STAGE5_PACK_ALLREDUCE") == "1"
        self.registered_allreduce = False
        if steps := os.environ.get("STAGE5_BENCHMARK_STEPS"):
            self.add_callback(ShortRun(int(steps)))
        backward = self.accelerator.backward

        def measure_backward(*arguments, **options):
            if not self._timing_active():
                return backward(*arguments, **options)
            sync = self.accelerator.sync_gradients
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            result = backward(*arguments, **options)
            end.record()
            row = self.timing_rows[self.state.global_step]
            row["backward"].append((start, end))
            row["synchronized"].append(bool(sync))
            return result

        self.accelerator.backward = measure_backward

    def training_step(self, model, inputs, num_items_in_batch=None):
        if (self.enable_chunked_allreduce or self.enable_staged_allreduce) and not self.registered_allreduce:
            if not isinstance(model, torch.nn.parallel.DistributedDataParallel):
                raise ValueError("Chunked communication requires the original DDP training wrapper")
            if self.enable_staged_allreduce:
                state = dict(group=model.process_group, buckets=[], pack=self.pack_staged_allreduce)
                if self.args.resume_from_checkpoint:
                    resume_group = dist.new_group(backend="gloo", timeout=timedelta(seconds=120))
                    torch.cuda.synchronize(self.args.device)
                    dist.barrier(group=resume_group)
                    state["resume_group"] = resume_group
                    if self.is_world_process_zero():
                        print(f"All ranks restored and ready at optimizer step {self.state.global_step}", flush=True)
                model.register_comm_hook(state, staged_allreduce)
            else:
                model.register_comm_hook(model.process_group, chunked_allreduce)
            self.registered_allreduce = True
        return super().training_step(model, inputs, num_items_in_batch)

    def _timing_active(self):
        return (self.first_profile_step is not None and not self.saved_profile
                and 4 <= self.state.global_step - self.first_profile_step < 28)

    def get_batch_samples(self, epoch_iterator, num_batches, device):
        if self.first_profile_step is None:
            self.first_profile_step = self.state.global_step
        if self.state.global_step >= self.first_profile_step + 28 and not self.saved_profile:
            self.save_profile()
        start = perf_counter()
        result = super().get_batch_samples(epoch_iterator, num_batches, device)
        if self._timing_active():
            self.timing_rows[self.state.global_step].update(
                start_monotonic=start, loader_ms=1e3 * (perf_counter() - start))
        return result

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if not self._timing_active():
            return super().compute_loss(model, inputs, return_outputs, num_items_in_batch)
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        result = super().compute_loss(model, inputs, return_outputs, num_items_in_batch)
        end.record()
        self.timing_rows[self.state.global_step]["forward"].append((start, end))
        return result

    def log(self, logs, start_time=None):
        if not self.fuse_log_metrics:
            return super().log(logs, start_time=start_time)
        # The upstream trainer reduces one two-scalar vector per metric. Batch
        # the same loss totals and counts into one collective and one host copy.
        phase = "eval" if "eval_loss" in logs else "train" if "loss" in logs else None
        totals = getattr(self, "_component_losses", {}).pop(phase, {})
        if totals:
            pairs = torch.stack([torch.stack((total, total.new_tensor(count)))
                                 for total, count in totals.values()])
            sums = self.accelerator.reduce(pairs, reduction="sum")
            means = (sums[:, 0] / sums[:, 1]).tolist()
            for name, mean in zip(totals, means, strict=True):
                key = f"eval_{name}" if phase == "eval" else name
                logs[key] = mean
        return Trainer.log(self, logs, start_time=start_time)

    def save_profile(self):
        # All events belong to previous completed optimizer steps. Synchronize
        # only once before reading the diagnostic window.
        torch.cuda.synchronize()
        complete = []
        for step, timing in sorted(self.timing_rows.items()):
            complete.append(dict(previous_completed_step=step, loader_ms=timing["loader_ms"],
                                 start_monotonic=timing["start_monotonic"],
                                 forward_ms=[a.elapsed_time(b) for a, b in timing["forward"]],
                                 backward_ms=[a.elapsed_time(b) for a, b in timing["backward"]],
                                 synchronized=timing["synchronized"]))
        write(self.timing_root / f"rank-{self.args.process_index:02}.json",
              dict(status="PASS", rank=self.args.process_index, world_size=self.args.world_size, rows=complete,
                   peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                   peak_reserved_bytes=torch.cuda.max_memory_reserved()))
        self.saved_profile = True
        self.timing_rows.clear()


if __name__ == "__main__":
    train_hf.Alpamayo2EdgeTrainer = TimedTrainer
    train_hf.train()
