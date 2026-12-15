"""Reuse frozen VLM prefills for byte-identical Edge inputs."""

from collections import OrderedDict
import hashlib
import json
import time

import torch
from transformers.cache_utils import DynamicCache


VISION = ('pixel_values', 'image_grid_thw', 'pixel_values_videos', 'video_grid_thw')


def prefix_key(tensors, width):
    digest = hashlib.sha256(str(width).encode())
    for name, value in sorted(tensors.items()):
        digest.update(f'{name}/{value.dtype}/{tuple(value.shape)};'.encode())
        raw = value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
        digest.update(memoryview(raw).cast('B'))
    return digest.digest()


def input_cache_key(data):
    tensors = {}
    context = {}
    for name, value in data.items():
        if isinstance(value, torch.Tensor):
            tensors[name] = value
        else:
            context[name] = value
    try:
        metadata = json.dumps(context, sort_keys=True, allow_nan=False).encode()
    except (TypeError, ValueError):
        return None
    return b'edge-first-input:' + hashlib.sha256(prefix_key(tensors, 0) + metadata).digest()


def take_visual(tensor, sizes, positions):
    chunks = tensor.split(sizes, dim=0)
    return torch.cat([chunks[idx] for idx in positions], dim=0)


def use_graph_decoder(accelerator):
    """Feed an exact cached prompt to the SDK decoder's usual flash cache."""
    eager_prefill = accelerator._eager_prefill

    def prefill(tokenized, destination, repeats):
        cached = tokenized.get('_alpagym_prompt_cache')
        if cached is None:
            eager_prefill(tokenized, destination, repeats)
        else:
            prompt, deltas = cached
            destination.load(prompt, deltas, repeats)

    def decode(tokenized, config, prompt, deltas, **kwargs):
        if config.max_new_tokens is None or accelerator._unsupported(tokenized) is not None:
            return None
        inputs = dict(tokenized, _alpagym_prompt_cache=(prompt, deltas))
        return accelerator.generate_with_shared_prefill(inputs, config, 1, **kwargs)

    accelerator._eager_prefill = prefill
    return decode


class PrefixCache:
    def __init__(self, capacity):
        self.capacity = capacity
        self.entries = OrderedDict()
        self.metrics = {}
        self.decode_prefill = None

    def forward_missing(self, vlm, tokenized, positions, visual_sizes):
        all_ids = tokenized['input_ids']
        index = torch.tensor(positions, dtype=torch.long, device=all_ids.device)
        ids = all_ids.index_select(0, index)
        mask = tokenized['attention_mask'].index_select(0, index)
        inputs = {key: take_visual(tokenized[key], sizes, positions) for key, sizes in visual_sizes.items()}
        if 'mm_token_type_ids' in tokenized:
            inputs['mm_token_type_ids'] = tokenized['mm_token_type_ids'].index_select(0, index)[:, :-1]
        if not {'image_grid_thw', 'video_grid_thw'}.intersection(inputs):
            text_pos = mask.long().cumsum(-1) - 1
            inputs['position_ids'] = text_pos.masked_fill(mask == 0, 0)[:, :-1]
            vlm.model.rope_deltas = ids.new_zeros((ids.shape[0], 1))
        outputs = vlm.model(input_ids=ids[:, :-1], attention_mask=mask[:, :-1], use_cache=True, **inputs)
        deltas = vlm.model.rope_deltas
        if deltas is None:
            raise RuntimeError('Edge VLM did not provide rotary position offsets')
        return outputs.past_key_values, deltas

    @staticmethod
    def take_entry(cache, deltas, member):
        one = slice(member, member + 1)
        pairs = [(layer.keys[one].clone(), layer.values[one].clone()) for layer in cache.layers]
        return pairs, deltas[one].clone()

    def generate(self, vlm, tokenized, config, keys, visual_sizes, **kwargs):
        start = time.monotonic()
        found = {}
        missing = {}
        for i, key in enumerate(keys):
            if key in self.entries:
                found[key] = self.entries[key]
            else:
                missing.setdefault(key, i)
        if len(missing) == len(keys):
            cache, deltas = self.forward_missing(vlm, tokenized, list(missing.values()), visual_sizes)
            for i, key in enumerate(keys):
                if isinstance(key, bytes):
                    found[key] = self.take_entry(cache, deltas, i)
        else:
            if missing:
                new_cache, new_deltas = self.forward_missing(vlm, tokenized, list(missing.values()), visual_sizes)
                for i, key in enumerate(missing):
                    found[key] = self.take_entry(new_cache, new_deltas, i)
            ordered = [found[key] for key in keys]
            cache = DynamicCache()
            if len(ordered) == 1:
                # A singleton needs no extra concatenation before the DynamicCache update.
                pairs, deltas = ordered[0]
                for layer, (key_tensor, value_tensor) in enumerate(pairs):
                    cache.update(key_tensor, value_tensor, layer)
            else:
                for layer in range(len(ordered[0][0])):
                    k = torch.cat([pairs[layer][0] for pairs, _ in ordered])
                    v = torch.cat([pairs[layer][1] for pairs, _ in ordered])
                    cache.update(k, v, layer)
                deltas = torch.cat([value for _, value in ordered])
        for key, value in found.items():
            if isinstance(key, bytes):
                self.entries[key] = value
                self.entries.move_to_end(key)
        while len(self.entries) > self.capacity:
            self.entries.popitem(last=False)
        vlm.model.rope_deltas = deltas
        config.num_return_sequences = 1
        config.output_logits = False
        self.metrics = dict(prefix_hits=len(keys) - len(missing), prefix_requests=len(keys),
                            prefix_prepare_s=time.monotonic() - start)
        outputs = None
        if self.decode_prefill is not None:
            outputs = self.decode_prefill(tokenized, config, cache, deltas, **kwargs)
            self.metrics['driver_graph_decode'] = int(outputs is not None)
        if outputs is None:
            outputs = vlm.generate(input_ids=tokenized['input_ids'], attention_mask=tokenized['attention_mask'],
                                   past_key_values=cache, generation_config=config, **kwargs)
            outputs.rope_deltas = deltas
        self.metrics['prefix_decode_s'] = time.monotonic() - start - self.metrics['prefix_prepare_s']
        return outputs
