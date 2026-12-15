"""Extend the detached joint objective to train the visual encoder."""

from pathlib import Path
import sys
import time

import torch

from joint import Audit, JointModel, TRAINABLE, UPDATE_PROBES, digest, shared_status, usable
from alpamayo2edge_sft.models.trainable_alpamayo2_edge import TrainableAlpamayo2Edge


VISION = "vlm.model.visual."
PROJECTOR = "vlm.model.projector."
VIT_PROBE = VISION + "embeddings.patch_embedding.weight"
PROJECTOR_PROBE = PROJECTOR + "linear_fc2.weight"


class VisualJointModel(JointModel):
    train_projector = False

    @classmethod
    def from_pretrained(cls, *args, train_projector=False, **kwargs):
        model = super().from_pretrained(*args, **kwargs)
        model.train_projector = train_projector
        model.set_training_stage(model.training_stage)
        return model

    def set_training_stage(self, training_stage):
        if training_stage != "joint":
            raise ValueError("ViT tuning uses the detached joint objective")
        TrainableAlpamayo2Edge.set_training_stage(self, training_stage)
        self.vlm.model.projector.requires_grad_(self.train_projector)

    def train(self, mode=True):
        TrainableAlpamayo2Edge.train(self, mode)
        if not self.train_projector:
            self.vlm.model.projector.eval()
        return self

    def _run_expert_training(self, traj_data, vlm_outputs, *args, **kwargs):
        isolated = self.training and self.audit_isolation and self.isolation_receipt is None
        output = super()._run_expert_training(traj_data, vlm_outputs, *args, **kwargs)
        if isolated:
            names = [VIT_PROBE] + ([PROJECTOR_PROBE] if self.train_projector else [])
            parameters = dict(self.named_parameters())
            gradients = torch.autograd.grad(output.loss, [parameters[name] for name in names],
                                            allow_unused=True, retain_graph=True)
            if any(gradient is not None for gradient in gradients):
                raise RuntimeError("Expert-only backward reached the visual branch")
            self.isolation_receipt.update(vit_grad=False, projector_grad=False)
        return output


class VisualAudit(Audit):
    def on_train_begin(self, args, state, control, model, optimizer, **kwargs):
        trainable = (*TRAINABLE, VISION, PROJECTOR) if model.train_projector else (*TRAINABLE, VISION)
        self.frozen = tuple(prefix for prefix in (PROJECTOR,) if prefix not in trainable)
        counts = dict.fromkeys((*trainable, *self.frozen), 0)
        parameters = dict(model.named_parameters())
        expected = set()
        for name, value in parameters.items():
            prefix = next((key for key in counts if name.startswith(key)), None)
            if prefix is None or value.requires_grad != (prefix in trainable):
                raise RuntimeError(f"Unexpected training scope for {name}")
            counts[prefix] += value.numel()
            if value.requires_grad:
                expected.add(id(value))
        members = [id(value) for group in optimizer.param_groups for value in group["params"]]
        if set(members) != expected or len(members) != len(expected) or not all(counts.values()):
            raise RuntimeError("Optimizer membership differs from the ViT training scope")
        if not state.is_world_process_zero:
            return
        names = (*UPDATE_PROBES, VIT_PROBE, PROJECTOR_PROBE) if model.train_projector else (*UPDATE_PROBES, VIT_PROBE)
        self.out = Path(args.output_dir)
        self.start = time.monotonic()
        self.start_step = state.global_step
        self.probes = {name: parameters[name] for name in names}
        self.initial = {name: digest(value) for name, value in self.probes.items()}
        self.scope = dict(parameter_counts=counts, optimizer_tensors=len(members), world_size=args.world_size,
                          train_projector=model.train_projector)

    def on_pre_optimizer_step(self, args, state, control, model, **kwargs):
        if self.gradients_checked:
            return
        status = 1
        if state.is_world_process_zero:
            try:
                if any(value.grad is not None for name, value in model.named_parameters() if name.startswith(self.frozen)):
                    raise RuntimeError("Frozen projector received a gradient")
                if not all(usable(value.grad) for value in self.probes.values()):
                    raise RuntimeError("A trainable probe has no finite nonzero gradient")
            except Exception as error:
                print(f"ViT gradient audit failed: {error!r}", file=sys.stderr, flush=True)
                status = 2
        self.gradients_checked = shared_status(status, args.device) == 1
