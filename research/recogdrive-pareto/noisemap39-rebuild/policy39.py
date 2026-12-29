# SPDX-License-Identifier: Apache-2.0
# Native prompt/attention handling adapted from NVIDIA Alpamayo recipes.
"""Shared observation prefill and expert velocity for collection and replay."""
from dataclasses import dataclass

import torch
from transformers.cache_utils import DynamicCache
from alpamayo2_edge.models.expert_utils import build_expert_pos_ids_and_attn_mask
from alpamayo2edge_sft.models.utils import fuse_traj_tokens

from intent39 import requested


@dataclass
class Context:
    keys: tuple
    mask: torch.Tensor
    delta: torch.Tensor
    length: int
    logits: torch.Tensor
    history_xyz: torch.Tensor
    history_rot: torch.Tensor


def prefill(model, data, counter=None):
    """Call under no_grad for collection; retain the full VLM graph for updates."""
    tokenized = dict(data["tokenized_data"])
    history = {name: data[name].float() for name in ("ego_history_xyz", "ego_history_rot")}
    tokenized["input_ids"] = fuse_traj_tokens(
        model.history_traj_tokenizer, model.future_traj_tokenizer,
        tokenized["input_ids"].clone(), history, model.config.traj_ids)
    ids = tokenized["input_ids"]
    mask = tokenized["attention_mask"]
    has_vision = any(tokenized.get(key) is not None for key in ("image_grid_thw", "video_grid_thw"))
    if has_vision and "mm_token_type_ids" not in tokenized:
        types = torch.zeros_like(ids)
        types[ids == model.config.vlm_config.image_token_id] = 1
        types[ids == model.config.vlm_config.video_token_id] = 2
        tokenized["mm_token_type_ids"] = types
    if not has_vision:
        positions = mask.long().cumsum(-1) - 1
        tokenized["position_ids"] = positions.masked_fill(mask == 0, 0)
        model.vlm.model.rope_deltas = ids.new_zeros((len(ids), 1))
    output = model.vlm.model(**tokenized, use_cache=True)
    if counter is not None:
        counter.add(vlm_prefills=1)
    cache = tuple((layer.keys, layer.values) for layer in output.past_key_values.layers)
    delta = model.vlm.model.rope_deltas - mask.eq(0).sum(-1, keepdim=True)
    logits = model.intent_policy(output.last_hidden_state[:, -1])
    return Context(cache, mask, delta, ids.shape[1], logits,
                   history["ego_history_xyz"], history["ego_history_rot"])


def velocity(model, context, action, time, intents, counter=None):
    """Fresh native KV view per call, so checkpoint recomputation is immutable."""
    n = len(action)
    if counter is not None:
        counter.add(expert_forward_entries=1, velocity_sample_evaluations=n)
    if context.logits.shape[0] != 1:
        raise ValueError("RL currently shares one scene prefix across its conditional samples.")
    cache = DynamicCache([(k.expand(n, -1, -1, -1), v.expand(n, -1, -1, -1))
                          for k, v in context.keys])
    positions, mask = build_expert_pos_ids_and_attn_mask(
        offset=torch.full((n,), context.length, device=action.device, dtype=torch.long),
        rope_deltas=context.delta.expand(n, -1), kv_cache_seq_len=context.length,
        n_diffusion_tokens=40, b_star=n, device=action.device, prefix_mask=context.mask.expand(n, -1))
    if isinstance(time, torch.Tensor):
        times = time.float().reshape(1, 1, 1).expand(n, -1, -1)
    else:
        times = torch.full((n, 1, 1), time, device=action.device, dtype=torch.float32)
    with requested(intents):
        embeds = model.expert.action_in_proj(action, times)
        output = model.expert.expert(inputs_embeds=embeds, position_ids=positions,
                                     past_key_values=cache, attention_mask=mask,
                                     use_cache=True, is_causal=False)
        return model.expert.action_out_proj(output.last_hidden_state).reshape(-1, 40, 2)


@torch.no_grad()
def decode(model, context, actions):
    n = len(actions)
    xyz, rot = model.expert.action_space.action_to_traj(
        actions, context.history_xyz[:, -1].expand(n, -1, -1),
        context.history_rot[:, -1].expand(n, -1, -1, -1))
    yaw = torch.atan2(rot[..., 1, 0], rot[..., 0, 0])
    return torch.cat((xyz[..., :2], yaw[..., None]), -1)[:, 4::5].float().cpu().numpy()


@torch.no_grad()
def native_anchor(model, context, generator, counter=None):
    intent = context.logits.argmax(-1)
    value = torch.randn((1, 40, 2), device=context.logits.device, generator=generator)
    times = torch.linspace(0, 1, 11, device=value.device)
    for step in range(10):
        value = value + (times[step + 1] - times[step]) * velocity(
            model, context, value, times[step], intent, counter)
    return decode(model, context, value)[0]
