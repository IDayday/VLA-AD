"""Reuse the original joint objective with a frozen visual encoder and projector."""

import hashlib
import json
import os
from pathlib import Path
import sys
import time

import torch
from transformers import TrainerCallback

from alpamayo2edge_sft.models.trainable_alpamayo2_edge import TrainableAlpamayo2Edge


FROZEN = ("vlm.model.visual.", "vlm.model.projector.")
TRAINABLE = ("vlm.model.language_model.", "vlm.lm_head.", "expert.")
UPDATE_PROBES = (
    "vlm.model.language_model.layers.0.input_layernorm.weight",
    "vlm.lm_head.weight",
    "expert.action_out_proj.weight",
)


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


class JointModel(TrainableAlpamayo2Edge):
    @classmethod
    def from_pretrained(cls, *args, audit_isolation=False, **kwargs):
        model = super().from_pretrained(*args, **kwargs)
        model.audit_isolation = audit_isolation
        model.isolation_receipt = None
        return model

    def set_training_stage(self, training_stage):
        if training_stage != "joint":
            raise ValueError("This task uses the joint objective")
        super().set_training_stage(training_stage)
        self.vlm.model.visual.requires_grad_(False)
        self.vlm.model.projector.requires_grad_(False)

    def train(self, mode=True):
        super().train(mode)
        self.vlm.model.visual.eval()
        self.vlm.model.projector.eval()
        return self

    def _run_expert_training(self, traj_data, vlm_outputs, *args, **kwargs):
        output = super()._run_expert_training(traj_data, vlm_outputs, *args, **kwargs)
        if self.training and self.audit_isolation and self.isolation_receipt is None:
            # The expert appends its own K/V to the cache during forward. Check the
            # actual graph by differentiating the expert loss in isolation.
            named = dict(self.named_parameters())
            names = (
                "vlm.model.language_model.embed_tokens.weight",
                "vlm.lm_head.weight",
                "expert.action_out_proj.weight",
            )
            language, head, expert = torch.autograd.grad(
                output.loss, [named[name] for name in names], allow_unused=True, retain_graph=True
            )
            if language is not None or head is not None or not usable(expert):
                raise RuntimeError("Expert-only backward failed the isolation check")
            self.isolation_receipt = dict(llm_grad=False, lm_head_grad=False, expert_grad=True)
        return output


def usable(gradient):
    return gradient is not None and bool(gradient.isfinite().all() & gradient.ne(0).any())


def digest(parameter):
    flat = parameter.detach().reshape(-1)
    stride = max(1, flat.numel() // 65536)
    probe = flat[::stride][:65536].float().cpu().numpy()
    return hashlib.sha256(probe.tobytes()).hexdigest()


class Audit(TrainerCallback):
    def __init__(self, stop_after_epoch=4):
        self.stop_after_epoch = stop_after_epoch
        self.gradients_checked = False
        self.update_checked = False

    def on_train_begin(self, args, state, control, model, optimizer, **kwargs):
        named = dict(model.named_parameters())
        expected = set()
        visual = set()
        counts = {prefix: 0 for prefix in (*TRAINABLE, *FROZEN)}
        for name, parameter in named.items():
            prefix = next((value for value in counts if name.startswith(value)), None)
            if prefix is None or parameter.requires_grad != (prefix in TRAINABLE):
                raise RuntimeError(f"Unexpected training scope: {name}")
            counts[prefix] += parameter.numel()
            (expected if prefix in TRAINABLE else visual).add(id(parameter))
        actual = [id(p) for group in optimizer.param_groups for p in group["params"]]
        if set(actual) != expected or len(actual) != len(expected) or visual.intersection(actual):
            raise RuntimeError("Optimizer parameter membership differs from the training scope")
        if not all(counts.values()):
            raise RuntimeError("A required parameter group is empty")
        if not state.is_world_process_zero:
            return
        self.out = Path(args.output_dir)
        self.start = time.monotonic()
        self.start_step = state.global_step
        self.probes = {name: named[name] for name in UPDATE_PROBES}
        self.initial = {name: digest(p) for name, p in self.probes.items()}
        self.scope = dict(parameter_counts=counts, optimizer_tensors=len(actual), world_size=args.world_size)

    def on_pre_optimizer_step(self, args, state, control, model, **kwargs):
        if self.gradients_checked:
            return
        status = 1
        if state.is_world_process_zero:
            try:
                if any(p.grad is not None for name, p in model.named_parameters() if name.startswith(FROZEN)):
                    raise RuntimeError("Frozen visual tensor received a gradient")
                if not all(usable(p.grad) for p in self.probes.values()):
                    raise RuntimeError("A required trainable probe has no finite nonzero gradient")
            except Exception as error:
                print(f"Gradient audit failed: {error!r}", file=sys.stderr, flush=True)
                status = 2
        self.gradients_checked = shared_status(status, args.device) == 1

    def on_step_end(self, args, state, control, model, **kwargs):
        if not self.update_checked:
            status = 0
            if state.is_world_process_zero:
                try:
                    changed = [name for name, p in self.probes.items() if self.initial[name] != digest(p)]
                    if len(changed) == len(self.probes):
                        receipt = dict(status="PASS", **self.scope, optimizer_step=state.global_step,
                                       changed=changed, isolated_expert_backward=model.isolation_receipt,
                                       frozen_gradients=0)
                        write_json(self.out / f"training-audit-{self.stop_after_epoch:02}.json", receipt)
                        status = 1
                    elif state.global_step - self.start_step >= 32:
                        raise RuntimeError(f"Missing updates after warmup began: {changed}")
                except Exception as error:
                    print(f"Parameter update audit failed: {error!r}", file=sys.stderr, flush=True)
                    status = 2
            self.update_checked = shared_status(status, args.device) == 1
        if state.is_world_process_zero and (state.global_step % 10 == 0 or state.global_step == self.start_step + 1):
            write_json(self.out / "progress.json", dict(step=state.global_step, total=state.max_steps,
                       epoch=state.epoch, timestamp=time.time(),
                       seconds_per_step=(time.monotonic() - self.start) / (state.global_step - self.start_step)))

    def on_epoch_end(self, args, state, control, **kwargs):
        # Keep the full four-epoch schedule when yielding the GPU for each NAVTEST.
        if state.epoch >= self.stop_after_epoch - 1e-6:
            control.should_training_stop = True


def shared_status(status, device):
    if torch.distributed.is_initialized():
        flag = torch.tensor(status, dtype=torch.int32, device=device)
        torch.distributed.broadcast(flag, src=0)
        status = flag.item()
    if status == 2:
        raise RuntimeError("Training audit failed on the rank-zero worker")
    return status
