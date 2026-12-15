"""Extend phase one's paired VLM/expert cache routing to three through five passes."""
from types import MethodType

from loop_model import (
    DEPTH,
    LOOP_END,
    LOOP_START,
    LayerCache,
    LoopEdge,
    loop_forward,
    prefix_sources,
)

DEPTH_BY_GROUP = {5: 3, 6: 4, 7: 5}


def execution_at_depth(rounds):
    """Keep the native physical slots, and append one bank for each extra pass."""
    before = [(layer, layer) for layer in range(LOOP_START)]
    middle = []
    width = LOOP_END - LOOP_START
    for round_index in range(rounds):
        for layer in range(LOOP_START, LOOP_END):
            slot = layer if round_index == 0 else DEPTH + (round_index - 1) * width + layer - LOOP_START
            middle.append((layer, slot))
    after = [(layer, layer) for layer in range(LOOP_END, DEPTH)]
    return before + middle + after


def depth_prefix_sources(group):
    if group not in DEPTH_BY_GROUP:
        return prefix_sources(group)
    return sorted(slot for _, slot in execution_at_depth(DEPTH_BY_GROUP[group]))


class DepthLoopEdge(LoopEdge):
    """Use the same KV bank at a given physical layer and pass in both modules."""

    def set_loop_group(self, group):
        group = int(group)
        if group not in DEPTH_BY_GROUP:
            return super().set_loop_group(group)
        # Group 3 establishes the existing optimizer mask and coupled gradient path.
        super().set_loop_group(3)
        self.config.loop_group = group
        self.config.loop_rounds = DEPTH_BY_GROUP[group]
        for text in (self.vlm.model.language_model, self.expert.expert):
            text.loop_execution = execution_at_depth(self.config.loop_rounds)
            text.forward = MethodType(loop_forward, text)

    def expert_cache(self, cache, length):
        group = self.config.loop_group
        if group not in DEPTH_BY_GROUP:
            return super().expert_cache(cache, length)
        # Logical slot order is shared by VLM and expert, so every slot reads
        # the K and V from its corresponding physical layer and pass.
        return LayerCache([
            (layer.keys[..., :length, :], layer.values[..., :length, :])
            for layer in cache.layers
        ])
