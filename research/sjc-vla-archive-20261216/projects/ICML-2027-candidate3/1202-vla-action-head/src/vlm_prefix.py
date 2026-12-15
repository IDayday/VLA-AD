"""Frozen ReCogDrive driving prefix and policy-visible inputs."""

from __future__ import annotations

import importlib.util
import math
import os
from pathlib import Path

import numpy as np

TASK = Path(__file__).resolve().parents[1]
WEIGHTS = Path('/mnt/yehr_workspace/ReCogDrive/ReCogDrive/recogdrive/ReCogDrive-VLM-2B')
UPSTREAM = Path('/mnt/workspace/ReCogDrive/1016-rl_representation_analysis/code/upstream/model')
WEIGHT_SHA256 = '79fb39297e322cd2d3dc68d4f23b86ff85806b336a4d5d0ed5db9b66e4034a3c'
FEATURE_VERSION = 'recogdrive2b-pre1536-grid8-v1'
GRID_SIZE = 8
HIDDEN_SIZE = 1536
FEATURE_ROWS = GRID_SIZE ** 2 + 3
SEQUENCE_LENGTH = 2800
TOKENS_PER_TILE = 256
AUX_SIZE = 24
STATE_KEYS = ('ego2global_translation', 'ego2global_rotation', 'ego_dynamic_state', 'driving_command')


def configure_runtime(cache: Path) -> None:
    """Isolate local HF model modules and force offline weight loading."""
    for key in ('HF_HOME', 'HF_MODULES_CACHE', 'XDG_CACHE_HOME', 'TORCH_HOME', 'TMPDIR'):
        path = cache / key.lower()
        path.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(path)
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false')


def load_file_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    # The conversation dataclass resolves its type annotations via sys.modules.
    import sys
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def relative_poses(frames, origin_index: int) -> np.ndarray:
    poses = []
    for frame in frames:
        w, x, y, z = np.asarray(frame['ego2global_rotation'], np.float64)
        norm = math.sqrt(w*w + x*x + y*y + z*z)
        w, x, y, z = w/norm, x/norm, y/norm, z/norm
        # Same intrinsic yaw convention as NavSim's Quaternion.yaw_pitch_roll.
        yaw = math.atan2(2*(w*z - x*y), 1 - 2*(y*y + z*z))
        poses.append((*frame['ego2global_translation'][:2], yaw))
    poses = np.asarray(poses, np.float64)
    angle = -poses[origin_index, 2]
    cos_angle, sin_angle = np.cos(angle), np.sin(angle)
    rel = poses - poses[origin_index]
    rel[:, :2] = rel[:, :2] @ np.array([[cos_angle, -sin_angle], [sin_angle, cos_angle]]).T
    rel[:, 2] = np.arctan2(np.sin(rel[:, 2]), np.cos(rel[:, 2]))
    return rel.astype(np.float32)


def observations(states):
    if len(states) != 4:
        raise ValueError('The prefix accepts exactly four current and past ego states')
    history = relative_poses(states, -1)
    command = np.asarray(states[-1]['driving_command'], dtype=np.float32)
    dynamic = np.asarray(states[-1]['ego_dynamic_state'], dtype=np.float32)
    if command.shape != (4,) or dynamic.shape != (4,):
        raise ValueError('Expected four command values and four dynamic state values')
    aux = np.concatenate((history.reshape(-1), command, dynamic, command))
    return history, command, aux


def question(history, command):
    directions = ('turn left', 'go straight', 'turn right', 'stopped')
    name = next((name for name, value in zip(directions, command) if value == 1), 'unknown')

    def format_pose(value):
        return f'{value:+.2f}' if abs(round(float(value), 2)) > 1e-2 else '0.0'

    history_str = ' '.join(
        f'   - t-{3-i}: ({", ".join(format_pose(value) for value in pose)})'
        for i, pose in enumerate(history)
    )
    return (
        '<image>\nAs an autonomous driving system, predict the vehicle\'s trajectory based on:'
        '\n1. Visual perception from front camera view'
        f'\n2. Historical motion context (last 4 timesteps):{history_str}'
        f'\n3. Active navigation command: [{name.upper()}]'
        '\nOutput requirements:\n- Predict 8 future trajectory points'
        '\n- Each point format: (x:float, y:float, heading:float)'
        '\n- Use [PT, ...] to encapsulate the trajectory'
        '\n- Maintain numerical precision to 2 decimal places'
    )


def load_pixels(image):
    """Published InternVL 448-pixel tiling with the original layout returned."""
    import torch
    from PIL import Image
    from torchvision.transforms import Compose, InterpolationMode, Normalize, Resize, ToTensor

    if isinstance(image, (str, Path)):
        with Image.open(image) as image_file:
            image = image_file.convert('RGB')
    elif isinstance(image, np.ndarray):
        image = Image.fromarray(image.astype(np.uint8)).convert('RGB')
    else:
        image = image.convert('RGB')

    width, height = image.size
    ratio = width / height
    size = 448
    candidates = {(x, y) for n in range(1, 13) for x in range(1, n + 1) for y in range(1, n + 1)
                  if 1 <= x*y <= n}
    cols, rows = 1, 1
    best_diff = float('inf')
    for x, y in sorted(candidates, key=lambda xy: xy[0] * xy[1]):
        diff = abs(ratio - x/y)
        if diff < best_diff or (diff == best_diff and width*height > 0.5*size*size*x*y):
            cols, rows, best_diff = x, y, diff
    resized = image.resize((size * cols, size * rows))
    tiles = [resized.crop((x*size, y*size, (x+1)*size, (y+1)*size)) for y in range(rows) for x in range(cols)]
    if len(tiles) > 1:
        tiles.append(image.resize((size, size)))
    transform = Compose([Resize((size, size), interpolation=InterpolationMode.BICUBIC), ToTensor(),
                         Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])
    return torch.stack([transform(tile) for tile in tiles]), (rows, cols)


def pool_prefix(hidden, ids, mask, image_token_id, layout):
    """Pool true spatial tokens on the original image's regular 8×8 grid."""
    import torch
    from torch.nn.functional import adaptive_avg_pool2d

    rows, cols = layout
    visual = hidden[(ids == image_token_id) & mask].float()
    text = hidden[(ids != image_token_id) & mask].float()
    if text.numel() == 0 or visual.shape[0] != TOKENS_PER_TILE * (rows*cols + int(rows*cols > 1)):
        raise ValueError('Prefix tokens do not match the image tiling and prompt')
    # Reconstruct the image lattice from row-major crops. The trailing thumbnail
    # contributes to the global image mean only.
    lattice = visual[:rows*cols*TOKENS_PER_TILE].reshape(rows, cols, 16, 16, HIDDEN_SIZE)
    lattice = lattice.permute(4, 0, 2, 1, 3).reshape(HIDDEN_SIZE, rows*16, cols*16)
    space = adaptive_avg_pool2d(lattice, (GRID_SIZE, GRID_SIZE)).flatten(1).T
    global_tokens = torch.stack((visual.mean(dim=0), text.mean(dim=0), text[-1]))
    return torch.cat((space, global_tokens), dim=0)


class ReCogDrivePrefix:
    def __init__(self, device='cuda:0', weights=WEIGHTS):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.device = torch.device(device)
        self.model = AutoModel.from_pretrained(
            weights, dtype=torch.bfloat16, low_cpu_mem_usage=True, trust_remote_code=True,
            local_files_only=True, use_flash_attn=False, device_map=str(self.device),
        ).eval().requires_grad_(False)
        self.tokenizer = AutoTokenizer.from_pretrained(
            weights, trust_remote_code=True, local_files_only=True, use_fast=False,
        )
        self.tokenizer.padding_side = 'left'
        self.image_start, self.image_marker, self.image_end = '<img>', '<IMG_CONTEXT>', '</img>'
        self.image_token_id = self.tokenizer.convert_tokens_to_ids(self.image_marker)
        self.model.img_context_token_id = self.image_token_id
        # Drop computation of vocabulary logits. The original diffusion planner
        # is conditioned on this final normalized language hidden state.
        self.model.language_model.lm_head = torch.nn.Identity()
        source = (UPSTREAM / 'recogdrive_backbone.py').read_text()
        self.system_prompt = source.split('system_message = """', 1)[1].split('"""', 1)[0]
        self.conversation = load_file_module('recogdrive_vlm_conversation', UPSTREAM / 'utils/conversation.py')

    def encode(self, image, states, *, return_hidden=False):
        import torch

        history, command, aux = observations(states)
        pixels, layout = load_pixels(image)
        conv = self.conversation.get_conv_template('internvl2_5')
        conv.system_message = self.system_prompt
        conv.append_message(conv.roles[0], question(history, command))
        conv.append_message(conv.roles[1], None)
        image_tokens = self.image_start + self.image_marker * TOKENS_PER_TILE * len(pixels) + self.image_end
        prompt = conv.get_prompt().replace('<image>', image_tokens, 1)
        encoded = self.tokenizer([prompt], return_tensors='pt', padding='max_length', max_length=SEQUENCE_LENGTH)
        ids = encoded['input_ids'].to(self.device)
        attention = encoded['attention_mask'].to(self.device)
        positions = attention.long().cumsum(-1) - 1
        positions.masked_fill_(attention == 0, 1)
        if ids.shape != (1, SEQUENCE_LENGTH):
            raise ValueError(f'Camera tiling exceeded {SEQUENCE_LENGTH} prompt tokens: {ids.shape}')
        with torch.inference_mode():
            output = self.model(
                pixel_values=pixels.to(self.device, dtype=torch.bfloat16), input_ids=ids,
                attention_mask=attention, position_ids=positions,
                image_flags=torch.ones(len(pixels), dtype=torch.long, device=self.device),
                use_cache=True, output_hidden_states=False, return_dict=True,
            )
            hidden = output.logits[0]
            features = pool_prefix(hidden, ids[0], attention[0].bool(), self.image_token_id, layout)
            result = {'prefix': features.to(dtype=torch.float16).cpu().numpy(), 'aux': aux}
            if return_hidden:
                result.update(hidden=hidden.float().cpu().numpy(), input_ids=ids[0].cpu().numpy(),
                              mask=attention[0].bool().cpu().numpy(), layout=list(layout))
        return result
