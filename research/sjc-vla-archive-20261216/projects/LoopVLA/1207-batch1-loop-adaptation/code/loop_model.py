"""Share the original Edge layers across two passes with distinct cache slots."""
from dataclasses import dataclass
from types import MethodType, SimpleNamespace

import torch
from transformers.cache_utils import DynamicCache
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.models.cosmos3_edge import modeling_cosmos3_edge as cosmos

from alpamayo2edge_sft.models.sft import (
    joint_sft_action_precision,
    joint_sft_vision_precision,
)
from alpamayo2edge_sft.models.trainable_alpamayo2_edge import TrainableAlpamayo2Edge

DEPTH = 28
LOOP_START = 9
LOOP_END = 19


@dataclass(frozen=True)
class LoopConfig:
    vlm: bool
    expert: bool
    pair_rounds: bool = False


GROUPS = {
    0: LoopConfig(False, False),
    1: LoopConfig(False, True),
    2: LoopConfig(True, False),
    3: LoopConfig(True, True, True),
    4: LoopConfig(True, True),
}


def second_slot(layer):
    return DEPTH + layer - LOOP_START


def execution(loop):
    slots = [(layer, layer) for layer in range(DEPTH)]
    if loop:
        slots[LOOP_END:LOOP_END] = [
            (layer, second_slot(layer)) for layer in range(LOOP_START, LOOP_END)
        ]
    return slots


def prefix_sources(group):
    cfg = GROUPS[group]
    sources = list(range(DEPTH))
    if cfg.vlm and not cfg.pair_rounds:
        sources[LOOP_START:LOOP_END] = [
            second_slot(layer) for layer in range(LOOP_START, LOOP_END)
        ]
    if cfg.expert:
        sources.extend(
            second_slot(layer) if cfg.vlm else layer
            for layer in range(LOOP_START, LOOP_END)
        )
    return sources


class LayerCache(DynamicCache):
    """The physical decoder layer writes to the current logical pass slot."""

    slot = None

    def update(self, key_states, value_states, layer_idx, *args, **kwargs):
        return super().update(
            key_states, value_states, layer_idx if self.slot is None else self.slot, *args, **kwargs
        )


def loop_forward(
    self, input_ids=None, attention_mask=None, position_ids=None, past_key_values=None,
    inputs_embeds=None, use_cache=True, **kwargs,
):
    """Cosmos3 Edge's text forward with explicit depth and cache traversal."""
    if (input_ids is None) == (inputs_embeds is None):
        raise ValueError("Supply exactly one of input_ids and inputs_embeds")
    if not use_cache:
        raise ValueError("Loop execution requires separate cache slots")
    cache = LayerCache() if past_key_values is None else past_key_values
    if not isinstance(cache, LayerCache):
        raise TypeError("Loop execution requires a layer-routed cache")
    hidden = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
    if position_ids is None:
        position_ids = (
            torch.arange(hidden.shape[1], device=hidden.device) + cache.get_seq_length()
        ).view(1, 1, -1)
    elif position_ids.ndim == 2:
        position_ids = position_ids.unsqueeze(0)
    if position_ids.shape[0] == 1:
        position_ids = position_ids.expand(3, hidden.shape[0], -1)
    mask = cosmos.create_causal_mask(
        config=self.config, inputs_embeds=hidden, attention_mask=attention_mask,
        past_key_values=cache, position_ids=position_ids[0],
    )
    embeddings = self.rotary_emb(hidden, position_ids)
    try:
        for layer, slot in self.loop_execution:
            cache.slot = slot
            hidden = self.layers[layer](
                hidden, attention_mask=mask, position_embeddings=embeddings,
                position_ids=position_ids[0], past_key_values=cache, use_cache=use_cache, **kwargs,
            )
    finally:
        cache.slot = None
    return BaseModelOutputWithPast(last_hidden_state=self.norm(hidden), past_key_values=cache)


class LoopEdge(TrainableAlpamayo2Edge):
    """Edge with a flow matching objective and the same routing at train and test time."""

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *args, loop_group=None, **kwargs):
        model = super().from_pretrained(pretrained_model_name_or_path, *args, **kwargs)
        saved_group = getattr(model.config, "loop_group", 0)
        model.set_loop_group(saved_group if loop_group is None else loop_group)
        return model

    def set_loop_group(self, group):
        group = int(group)
        cfg = GROUPS[group]
        self.config.loop_group = group
        self.config.cotrain_detach_expert_kv = group == 1
        self.requires_grad_(False)
        for text, enabled, train in (
            (self.vlm.model.language_model, cfg.vlm, cfg.vlm),
            (self.expert.expert, cfg.expert, cfg.expert),
        ):
            if len(text.layers) != DEPTH:
                raise ValueError(f"Expected {DEPTH} physical decoder layers")
            text.loop_execution = execution(enabled)
            text.forward = MethodType(
                loop_forward if enabled else cosmos.Cosmos3EdgeTextModel.forward, text
            )
            if train:
                for layer in text.layers[LOOP_START:LOOP_END]:
                    layer.requires_grad_(True)

    def expert_cache(self, cache, length):
        layers = []
        for source in prefix_sources(self.config.loop_group):
            layer = cache.layers[source]
            layers.append((layer.keys[..., :length, :], layer.values[..., :length, :]))
        return LayerCache(layers)

    def forward(self, tokenized_data, traj_data=None, labels_mask=None, **kwargs):
        del labels_mask, kwargs
        if not isinstance(traj_data, dict):
            raise ValueError("Every training sample needs a continuous expert trajectory")
        with joint_sft_vision_precision(self.vlm), joint_sft_action_precision(self.expert.action_in_proj):
            return self.action_training_forward(tokenized_data, traj_data)

    def action_training_forward(self, tokenized_data, traj_data):
        tokens = self._prepare_vlm_inputs(tokenized_data)
        ids = tokens["input_ids"]
        valid = tokens.get("attention_mask", torch.ones_like(ids)).bool()
        anchors = ids.eq(self.config.traj_ids["future_start"]) & valid
        if not bool(anchors.sum(dim=1).eq(1).all()):
            raise ValueError("Expected one future-start anchor per sample")
        anchor_columns = anchors.long().argmax(dim=1)
        length = int(anchor_columns.max()) + 1
        visible = valid[:, :length] & (
            torch.arange(length, device=ids.device)[None, :] <= anchor_columns[:, None]
        )
        history = {key: traj_data[key] for key in ("ego_history_xyz", "ego_history_rot")}
        tokens["input_ids"] = self._fuse_training_trajectories(
            ids[:, :length].masked_fill(~visible, self.config.pad_token_id), history,
        )
        tokens["attention_mask"] = visible
        if tokens.get("mm_token_type_ids") is not None:
            tokens["mm_token_type_ids"] = tokens["mm_token_type_ids"][:, :length].masked_fill(~visible, 0)
        if tokens.get("position_ids") is None:
            positions, self.vlm.model.rope_deltas = self.vlm.model.get_rope_index(
                input_ids=tokens["input_ids"],
                mm_token_type_ids=tokens.get("mm_token_type_ids", torch.zeros_like(tokens["input_ids"])),
                image_grid_thw=tokens.get("image_grid_thw"),
                video_grid_thw=tokens.get("video_grid_thw"),
                attention_mask=visible,
            )
        else:
            positions = tokens["position_ids"][..., :length]
            if positions.ndim == 2:
                positions = positions.unsqueeze(0).expand(3, -1, -1)
        tokens["position_ids"] = positions
        output = self.vlm.model(**tokens, use_cache=True)
        cache = self.expert_cache(output.past_key_values, length)
        rows = torch.arange(ids.shape[0], device=ids.device)
        expert_start = positions[:, rows, anchor_columns].amax(dim=0) + 1
        expert = self._run_expert_training(
            traj_data, SimpleNamespace(past_key_values=cache), visible, expert_start_positions=expert_start
        )
        expert.expert_diffusion = expert.loss.detach()
        return expert

    def _sample_actions(self, cache, prefix_length, *args, **kwargs):
        return super()._sample_actions(
            self.expert_cache(cache, prefix_length), prefix_length, *args, **kwargs
        )
