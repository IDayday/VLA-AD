"""Sparse, decision-supervised LoRA of ReCogDrive's last native Qwen2 MLP."""

from functools import lru_cache
from pathlib import Path
from contextlib import ExitStack

import numpy as np
import torch
from PIL import Image
from torch import nn

from vlm_prefix import (
    FEATURE_ROWS, GRID_SIZE, HIDDEN_SIZE, TOKENS_PER_TILE, ReCogDrivePrefix,
    load_pixels, pool_prefix,
)


LAYER = 27
INTERMEDIATE = 8960
VISUAL_ANCHORS = GRID_SIZE ** 2
THUMBNAIL_ANCHORS = 4
TEXT_ANCHORS = 8
IMAGE_ANCHORS = VISUAL_ANCHORS + THUMBNAIL_ANCHORS
ANCHORS = IMAGE_ANCHORS + TEXT_ANCHORS
LORA_RANK = 12
POST_RANK = 41
SCHEMA = {
    'base': ((FEATURE_ROWS, HIDDEN_SIZE), np.float32),
    'gate': ((ANCHORS, INTERMEDIATE), np.int16),
    'down': ((ANCHORS, HIDDEN_SIZE), np.int16),
    'residual': ((ANCHORS, HIDDEN_SIZE), np.int16),
    'counts': ((4,), np.int16),
    'aux': ((24,), np.float32),
}


@lru_cache(maxsize=16)
def layout_for_size(size):
    # Native tiling depends only on image dimensions.
    return load_pixels(Image.new('RGB', size))[1]


def anchor_positions(ids, mask, image_token, layout):
    rows, cols = layout
    n_local_tiles = rows * cols
    has_thumbnail = n_local_tiles > 1
    image = ((ids == image_token) & mask).nonzero().flatten()
    text = ((ids != image_token) & mask).nonzero().flatten()
    if len(image) != TOKENS_PER_TILE * (n_local_tiles + has_thumbnail) or len(text) < TEXT_ANCHORS:
        raise ValueError('Native image tile or prompt identity mismatch')
    patches = torch.arange(n_local_tiles * TOKENS_PER_TILE, device=ids.device)
    patches = patches.reshape(rows, cols, 16, 16).permute(0, 2, 1, 3).reshape(rows*16, cols*16)
    height = rows*16 // GRID_SIZE
    width = cols*16 // GRID_SIZE
    centers = patches[height//2::height, width//2::width].flatten()
    # The last four visual anchor slots are inert for a single tile.
    thumb = [68, 76, 196, 204] if has_thumbnail else [0, 1, 2, 3]
    thumbnails = image[torch.as_tensor(thumb, device=ids.device) + (n_local_tiles * TOKENS_PER_TILE if has_thumbnail else 0)]
    text_centers = torch.linspace(0, len(text)-1, TEXT_ANCHORS, device=ids.device).round().long()
    return torch.cat([image[centers], thumbnails, text[text_centers]]), [height*width, len(image), len(text), int(has_thumbnail)]


class NativeTrace:
    """Capture selected states while running the unchanged, real-image native prefix."""

    def __init__(self, device):
        self.encoder = ReCogDrivePrefix(device)
        self.decoder = self.encoder.model.language_model.model
        if len(self.decoder.layers) != LAYER + 1:
            raise ValueError('Pretrained decoder layer count changed')
        self.layer = self.decoder.layers[LAYER]

    def encode(self, image, states, adapter=None):
        with Image.open(image) as opened:
            layout = layout_for_size(opened.size)
        traced = {}

        def input_hook(_module, _args, kwargs):
            ids = kwargs['input_ids'][0]
            mask = kwargs['attention_mask'][0].bool()
            anchors, counts = anchor_positions(ids, mask, self.encoder.image_token_id, layout)
            traced.update(ids=ids, mask=mask, anchors=anchors, counts=counts)

        def residual_hook(_module, args):
            traced['residual'] = args[0][0, traced['anchors']]

        def down_hook(_module, args, output):
            positions = traced['anchors']
            traced['gate'] = args[0][0, positions]
            traced['down'] = output[0, positions]
            if adapter is not None:
                valid = torch.ones(ANCHORS, dtype=torch.bool, device=positions.device)
                if not traced['counts'][-1]:
                    valid[VISUAL_ANCHORS:IMAGE_ANCHORS] = False
                new_output = output.clone()
                new_output[0, positions[valid]] = traced['down'][valid] + adapter(traced['gate'][valid]).to(output.dtype)
                return new_output

        def final_hook(_module, _args, output):
            traced['base'] = pool_prefix(output[0], traced['ids'], traced['mask'],
                                         self.encoder.image_token_id, layout)

        with ExitStack() as stack:
            stack.callback(self.encoder.model.register_forward_pre_hook(input_hook, with_kwargs=True).remove)
            stack.callback(self.layer.post_attention_layernorm.register_forward_pre_hook(residual_hook).remove)
            stack.callback(self.layer.mlp.down_proj.register_forward_hook(down_hook).remove)
            stack.callback(self.decoder.norm.register_forward_hook(final_hook).remove)
            native = self.encoder.encode(image, states)
        row = {key: traced[key].cpu().view(torch.int16).numpy() for key in ('gate', 'down', 'residual')}
        row.update(base=traced['base'].cpu().numpy(), aux=native['aux'], counts=np.asarray(traced['counts'], np.int16))
        if not np.array_equal(row['base'].astype(np.float16), native['prefix']):
            raise ValueError('Captured final norm changed frozen prefix')
        details = {'layout': list(layout), 'sequence': len(traced['ids']), 'anchors': traced['anchors'].tolist(),
                   'image_tokens': traced['counts'][1], 'text_tokens': traced['counts'][2]}
        return row, details


class LowRank(nn.Module):
    def __init__(self, width, rank, alpha):
        super().__init__()
        self.a = nn.Linear(width, rank, bias=False)
        self.b = nn.Linear(rank, HIDDEN_SIZE, bias=False)
        nn.init.zeros_(self.b.weight)
        self.scale = alpha / rank

    def forward(self, x):
        # Use the same FP32 adapter arithmetic in cached training and direct inference.
        with torch.autocast(device_type=x.device.type, enabled=False):
            return self.b(self.a(x.float())) * self.scale


class Adaptation(nn.Module):
    """Apply native LoRA at anchors or an equal-parameter post-pooling control."""

    def __init__(self, norm, eps, mode):
        super().__init__()
        if mode not in ('frozen', 'vlm', 'post'):
            raise ValueError(mode)
        self.mode = mode
        self.register_buffer('norm_weight', norm.detach().clone().to(torch.bfloat16), persistent=False)
        self.eps = eps
        self.adapter = None
        if mode == 'vlm':
            self.adapter = LowRank(INTERMEDIATE, LORA_RANK, 32.)
        if mode == 'post':
            self.adapter = LowRank(HIDDEN_SIZE, POST_RANK, POST_RANK)

    def normalize(self, hidden):
        value = hidden.float()
        value = value * torch.rsqrt(value.square().mean(-1, keepdim=True) + self.eps)
        return self.norm_weight * value.to(hidden.dtype)

    def forward(self, batch, enabled=True):
        base = batch['base']
        # Fully frozen branch uses the same native source and pooling as LoRA.
        if not enabled or self.mode == 'frozen':
            return base.half()
        if self.mode == 'post':
            return (base + self.adapter(base)).half()
        gate, down, residual = (batch[key].view(torch.bfloat16) for key in ('gate', 'down', 'residual'))
        delta = self.adapter(gate).to(down.dtype)
        norm_delta = (self.normalize(residual + (down + delta)).float() -
                      self.normalize(residual + down).float())
        counts = batch['counts'].float()
        spatial = norm_delta[:, :VISUAL_ANCHORS] / counts[:, 0, None, None]
        local_sum = norm_delta[:, :VISUAL_ANCHORS].sum(1)
        thumbnail_sum = norm_delta[:, VISUAL_ANCHORS:IMAGE_ANCHORS].sum(1) * counts[:, 3, None]
        visual_mean = (local_sum + thumbnail_sum) / counts[:, 1, None]
        text_mean = norm_delta[:, IMAGE_ANCHORS:].sum(1) / counts[:, 2, None]
        global_rows = torch.stack([visual_mean, text_mean, norm_delta[:, -1]], dim=1)
        return (base + torch.cat([spatial, global_rows], dim=1)).half()


def norm_from_weights(weights, device):
    import json
    from safetensors import safe_open

    config = json.loads((Path(weights) / 'config.json').read_text())
    with safe_open(Path(weights) / 'model.safetensors', framework='pt', device='cpu') as handle:
        norm = handle.get_tensor('language_model.model.norm.weight').to(device)
    return norm, config['llm_config']['rms_norm_eps']
