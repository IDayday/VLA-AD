"""Batch equal-size image attention within a frozen Edge vision encoder."""

from collections import OrderedDict, defaultdict
from functools import wraps
from itertools import count

import numpy as np
import torch
from transformers.modeling_outputs import BaseModelOutputWithPooling
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from rollout_prefill import prefix_key


class FrameKeys:
    def __init__(self, capacity):
        self.capacity = capacity
        self.recent = OrderedDict()
        self.sequence = count()

    def get(self, frame, bounds):
        if frame.device.type != 'cpu' or frame.dtype != torch.uint8:
            return prefix_key({'image': frame}, bounds)
        flat = np.ascontiguousarray(frame.numpy()).reshape(-1)
        index = (tuple(frame.shape), bounds, hash(flat[::256].tobytes()))
        saved = self.recent.get(index)
        if saved is None or not np.array_equal(flat, saved[0]):
            # Sampling bytes only finds a candidate. Reuse requires every byte to match.
            saved = flat.copy(), next(self.sequence)
            self.recent[index] = saved
        self.recent.move_to_end(index)
        if len(self.recent) > self.capacity:
            self.recent.popitem(last=False)
        return saved[1]


class VisionFrameCache:
    def __init__(self, model, capacity):
        self.original = model.get_image_features
        self.features = OrderedDict()
        self.capacity = capacity
        self.images = FrameKeys(capacity)
        self.keys = ()
        self.hits = self.requests = 0
        model.get_image_features = self.get_image_features

    def set_images(self, messages):
        self.keys = tuple(self.images.get(entry['image'], (entry['min_pixels'], entry['max_pixels']))
                          for message in messages for entry in message['content'] if entry['type'] == 'image')

    def get_image_features(self, pixel_values, image_grid_thw=None, **kwargs):
        if (image_grid_thw is None or len(self.keys) != len(image_grid_thw) or not self.keys
                or any(kwargs.get(k) is not None for k in ('cu_seqlens', 'position_ids', 'image_features'))
                or any(kwargs.get(k) for k in ('output_hidden_states', 'output_attentions'))):
            return self.original(pixel_values, image_grid_thw, **kwargs)
        grids = image_grid_thw.tolist()
        keys = [(key, tuple(grid), pixel_values.dtype) for key, grid in zip(self.keys, grids, strict=True)]
        lengths = [t * h * w for t, h, w in grids]
        if sum(lengths) != pixel_values.shape[0]:
            return self.original(pixel_values, image_grid_thw, **kwargs)
        found = {key: self.features[key] for key in keys if key in self.features}
        self.hits += sum(key in found for key in keys)
        self.requests += len(keys)
        missing = {}
        for index, key in enumerate(keys):
            if key not in found:
                missing.setdefault(key, index)
        if missing:
            frames = pixel_values.split(lengths)
            indices = list(missing.values())
            selected = torch.cat([frames[index] for index in indices])
            result = self.original(selected, image_grid_thw[indices], **kwargs)
            hidden = result.last_hidden_state.split([lengths[index] for index in indices])
            for key, original, projected in zip(missing, hidden, result.pooler_output, strict=True):
                found[key] = (original.clone(), projected.clone())
        for key in keys:
            self.features[key] = found[key]
            self.features.move_to_end(key)
        while len(self.features) > self.capacity:
            self.features.popitem(last=False)
        hidden, pooled = zip(*(found[key] for key in keys), strict=True)
        return BaseModelOutputWithPooling(last_hidden_state=torch.cat(hidden), pooler_output=pooled)


def install_vision_batching(visual):
    encoder = visual.encoder
    native_encoder = encoder.forward
    attention = ALL_ATTENTION_FUNCTIONS.get_interface('sdpa', None)

    @wraps(native_encoder)
    def encode(inputs_embeds, grid_thw, **kwargs):
        if kwargs.get('cu_seqlens') is None and not visual.training:
            lengths = [h * w for frames, h, w in grid_thw.tolist() for _ in range(frames)]
            if sum(lengths) == inputs_embeds.shape[0] and len(lengths) > 1:
                groups = defaultdict(list)
                for index, length in enumerate(lengths):
                    groups[length].append(index)
                kwargs['alpagym_frame_batches'] = tuple(lengths), tuple(groups.values())
        return native_encoder(inputs_embeds, grid_thw, **kwargs)

    def wrap(module):
        native = module.forward

        @wraps(native)
        def forward(hidden_states, cu_seqlens, max_seqlen=None, **kwargs):
            batches = kwargs.pop('alpagym_frame_batches', None)
            if batches is None or module.config._attn_implementation != 'sdpa' or kwargs.get('output_attentions'):
                return native(hidden_states, cu_seqlens, max_seqlen=max_seqlen, **kwargs)
            lengths, groups = batches
            projections = [layer(hidden_states).reshape(hidden_states.shape[0], module.num_heads,
                                                        module.head_dim).split(lengths)
                           for layer in (module.q_proj, module.k_proj, module.v_proj)]
            frames = [None] * len(lengths)
            for indices in groups:
                q, k, v = (torch.stack([column[index] for index in indices]).transpose(1, 2)
                           for column in projections)
                result, _ = attention(module, q, k, v, attention_mask=None, scaling=module.scale,
                                      dropout=0., is_causal=False, **kwargs)
                for index, frame in zip(indices, result.unbind(), strict=True):
                    frames[index] = frame
            return module.out_proj(torch.cat(frames).reshape_as(hidden_states).contiguous())

        module.forward = forward

    encoder.forward = encode
    for layer in encoder.layers:
        wrap(layer.self_attn)
