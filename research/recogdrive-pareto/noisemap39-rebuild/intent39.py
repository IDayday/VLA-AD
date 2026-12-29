"""Intent-conditioned Edge policy, with no learned trajectory/reward scorer.

The router sees the causal observation prefix before all future targets. Intent
conditions enter only the action expert, so a training request cannot leak into
the intent policy's observation. Input images remain on the trainable VLM path.
"""
from contextlib import contextmanager
from contextvars import ContextVar

import torch
from torch import nn

from joint39 import EndToEndEdge
from targets39 import PreparedTargets


# 5 observed topology choices plus auto, 4 longitudinal requests plus auto.
# Auto means an unspecified request, not an assertion that a label is unknown.
TOPOLOGIES = ("keep", "left_change", "right_change", "left_turn", "right_turn", "auto")
LONGITUDINAL = ("slow", "cruise", "accelerate", "decelerate", "auto")
REQUESTS = len(TOPOLOGIES) * len(LONGITUDINAL)
AUTO = REQUESTS - 1
_condition = ContextVar("r39_intent_condition", default=(None, None))


@contextmanager
def requested(ids, router_target=None):
    token = _condition.set((ids, router_target))
    try:
        yield
    finally:
        _condition.reset(token)


class MultiIntentEdge(PreparedTargets, EndToEndEdge):
    def __init__(self, config, *args, **kwargs):
        super().__init__(config, *args, **kwargs)
        if getattr(config, "r39_intent_policy", False):
            self.install_intents()

    def install_intents(self):
        """Call after loading the original release, before constructing optimizer.

        On R39 reload, config installs these modules before checkpoint tensors
        are loaded. Native action projection names remain untouched.
        """
        if hasattr(self, "intent_embedding"):
            return
        reference = next(self.expert.action_in_proj.parameters())
        width = self.expert.expert.config.hidden_size
        self.intent_embedding = nn.Embedding(REQUESTS, width, device=reference.device, dtype=reference.dtype)
        self.intent_policy = nn.Linear(self.config.vlm_config.text_config.hidden_size, REQUESTS,
                                       device=reference.device, dtype=reference.dtype)
        nn.init.zeros_(self.intent_embedding.weight)
        nn.init.zeros_(self.intent_policy.weight)
        nn.init.zeros_(self.intent_policy.bias)
        self.config.r39_intent_policy = True
        self.config.r39_request_topologies = list(TOPOLOGIES)
        self.config.r39_request_longitudinal = list(LONGITUDINAL)
        self.config.r39_intent_dropout = getattr(self.config, "r39_intent_dropout", .1)
        self.expert.action_in_proj.register_forward_hook(self._condition_action_tokens)

    def _condition_action_tokens(self, module, inputs, result):
        ids, _ = _condition.get()
        if ids is None:
            ids = torch.full((result.shape[0],), AUTO, dtype=torch.long, device=result.device)
        else:
            ids = ids.to(device=result.device, dtype=torch.long).reshape(-1)
            if len(ids) == 1:
                ids = ids.expand(result.shape[0])
        return result + self.intent_embedding(ids).to(result.dtype)[:, None]

    def save_pretrained(self, save_directory, *args, **kwargs):
        super().save_pretrained(save_directory, *args, **kwargs)
        if kwargs.get("is_main_process", True):
            self.config.architectures = ["MultiIntentEdge"]
            self.config.save_pretrained(save_directory)

    @torch.inference_mode()
    def sample_native(self, data, *, generator):
        """One causal VLM prefill, one predicted request, one native flow chain.

        The shared native helper consumes observation-only generation prompts.
        The hook obtains the request before any future action is sampled.
        """
        from alpamayo2edge_sft.models.public_inference import sample_anchored_trajectories
        selected = []

        def choose(module, inputs, output):
            request = self.intent_policy(output.last_hidden_state[:, -1]).argmax(-1)
            selected.append(request.detach())
            _condition.set((request, None))

        handle = self.vlm.model.register_forward_hook(choose)
        try:
            with requested(None):
                result = sample_anchored_trajectories(
                    self, data, num_traj_samples=1, num_traj_sets=1,
                    diffusion_kwargs=dict(generator=generator, inference_step=10))
        finally:
            handle.remove()
        return result, selected[-1]

    def _vlm_loss(self, outputs, tokenized_data, labels_mask, *, joint=False):
        language = super()._vlm_loss(outputs, tokenized_data, labels_mask, joint=joint)
        if not joint or not hasattr(self, "intent_policy"):
            return language
        _, target = _condition.get()
        ids = tokenized_data["input_ids"]
        valid = tokenized_data.get("attention_mask", torch.ones_like(ids)).bool()
        anchors = (ids.eq(self.config.traj_ids["future_start"]) & valid).long().argmax(1)
        rows = torch.arange(len(ids), device=ids.device)
        # This hidden state precedes future control tokens and contains no
        # requested intent: all intent conditioning is in the expert hook.
        logits = self.intent_policy(outputs.last_hidden_state[rows, anchors])
        if target is None:
            loss = logits.sum() * 0.
        else:
            target = target.to(device=logits.device, dtype=torch.float32)
            mass = target.sum(-1)
            weight = mass > 0
            target = target / mass[:, None].clamp_min(1)
            per_scene = -(target * logits.float().log_softmax(-1)).sum(-1)
            loss = (per_scene * weight).sum() / weight.sum().clamp_min(1)
        self.last_intent_loss = loss.detach()
        language.loss = language.loss + loss
        return language

    def forward(self, tokenized_data, traj_data=None, labels_mask=None, sample_weight=None, **kwargs):
        if isinstance(traj_data, dict):
            condition = traj_data.get("intent_ids")
            target = traj_data.get("router_target")
            trajectory = {k: v for k, v in traj_data.items() if k.startswith("ego_") or k == "r39_action"}
            if self.training and condition is not None:
                drop = torch.rand(condition.shape, device=condition.device) < self.config.r39_intent_dropout
                condition = torch.where(drop, torch.full_like(condition, AUTO), condition)
        else:
            condition, target, trajectory = None, None, traj_data
        with requested(condition, target):
            output = super().forward(tokenized_data, trajectory, labels_mask, **kwargs)
        if sample_weight is not None:
            if tokenized_data["input_ids"].shape[0] != 1:
                raise ValueError("Per-scene exposure weighting currently uses microbatch one.")
            output.loss = output.loss * sample_weight.reshape(()).to(output.loss.device)
        return output
