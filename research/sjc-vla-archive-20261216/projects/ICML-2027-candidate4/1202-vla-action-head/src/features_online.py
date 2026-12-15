"""Frozen published ReCogDrive image/state to action-head conditions."""
from collections import OrderedDict
import importlib.util
from pathlib import Path
import os
import pickle
import sys

import numpy as np
import torch

from features_data import RECOG, TASK, read_json


UPSTREAM = RECOG / "1016-rl_representation_analysis/code/upstream"
MODEL_INFO = RECOG / "1115-cold_start_posttraining_comparison_batch22/manifests/ORIGINAL_MODELS_V1.json"
STATE_KEYS = ("ego2global_translation", "ego2global_rotation", "ego_dynamic_state", "driving_command")
COMMANDS = ("turn left", "go straight", "turn right", "stopped")


def runtime_environment():
    sys.dont_write_bytecode = True
    runtime = TASK / "runtime/features_runtime"
    for key in ("HF_HOME", "HF_MODULES_CACHE", "XDG_CACHE_HOME", "TORCH_HOME",
                "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR", "TMPDIR"):
        path = runtime / key.lower()
        path.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(path)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")


def relative_poses(frames, origin):
    xyz = np.asarray([frame["ego2global_translation"][:2] for frame in frames], dtype=np.float64)
    quat = np.asarray([frame["ego2global_rotation"] for frame in frames], dtype=np.float64)
    quat /= np.linalg.norm(quat, axis=1, keepdims=True)
    w, x, y, z = quat.T
    yaw = np.arctan2(2 * (w * z - x * y), 1 - 2 * (y * y + z * z))
    diff = xyz - xyz[origin]
    cos, sin = np.cos(yaw[origin]), np.sin(yaw[origin])
    delta_yaw = yaw - yaw[origin]
    return np.column_stack((diff[:, 0] * cos + diff[:, 1] * sin,
                            -diff[:, 0] * sin + diff[:, 1] * cos,
                            np.arctan2(np.sin(delta_yaw), np.cos(delta_yaw)))).astype(np.float32)


class RawCases:
    """Read a limited number of source log files, with explicit target access."""

    def __init__(self, max_logs=2):
        self.logs = OrderedDict()
        self.max_logs = max_logs
        if int(np.__version__.split(".")[0]) < 2:
            sys.modules.setdefault("numpy._core.numeric", np.core.numeric)

    def one(self, row, *, supervised):
        if "raw_states" in row:
            if supervised:
                raise ValueError("NAVHARD has no training target")
            return row, None
        path = row["raw_path"]
        if path not in self.logs:
            with Path(path).open("rb") as handle:
                self.logs[path] = pickle.load(handle)
            if len(self.logs) > self.max_logs:
                self.logs.popitem(last=False)
        self.logs.move_to_end(path)
        frames = self.logs[path]
        anchor = row["frame_index"]
        if frames[anchor]["token"] != row["token"] or anchor < 3:
            raise ValueError(f"Invalid NAVSIM anchor {row['token']}")
        history = frames[anchor - 3:anchor + 1]
        image = Path(row["sensor_root"]) / frames[anchor]["cams"]["CAM_F0"]["data_path"]
        case = {
            "index": row["index"], "token": row["token"], "images": [str(image)],
            "raw_states": [{key: frame[key] for key in STATE_KEYS} for frame in history],
        }
        gt = None
        if supervised:
            future = frames[anchor:anchor + 9]
            if len(future) != 9:
                raise ValueError(f"Expected eight future poses for {row['token']}")
            gt = relative_poses(future, 0)[1:]
        return case, gt


def prompt_and_aux(case):
    def fmt(value):
        value = float(value)
        return f"{value:+.2f}" if abs(round(value, 2)) > .01 else "0.0"

    states = case["raw_states"]
    history = relative_poses(states, -1)
    command = np.asarray(states[-1]["driving_command"], dtype=np.float32)
    dynamic = np.asarray(states[-1]["ego_dynamic_state"], dtype=np.float32)
    name = next((COMMANDS[j] for j, value in enumerate(command) if value == 1), "unknown")
    prior = " ".join(f"   - t-{3-j}: ({', '.join(map(fmt, pose))})" for j, pose in enumerate(history))
    question = (f"<image>\nAs an autonomous driving system, predict the vehicle's trajectory based on:"
                f"\n1. Visual perception from front camera view"
                f"\n2. Historical motion context (last 4 timesteps):{prior}"
                f"\n3. Active navigation command: [{name.upper()}]"
                "\nOutput requirements:\n- Predict 8 future trajectory points"
                "\n- Each point format: (x:float, y:float, heading:float)"
                "\n- Use [PT, ...] to encapsulate the trajectory"
                "\n- Maintain numerical precision to 2 decimal places")
    aux = np.concatenate((history.ravel(), command, dynamic, command))
    if aux.shape != (24,) or not np.isfinite(aux).all():
        raise ValueError(f"Invalid conditioning state for {case['token']}")
    return question, aux


def compress_tokens(z, valid, visual, tokens):
    """Keep tile-local spatial bins and ordered prompt summaries separate."""
    if tokens == 2800:
        return z, valid
    grid = 2 if tokens == 64 else 1
    image = z[visual].reshape(-1, 16, 16, z.shape[-1])
    tiles = len(image)
    image = image.reshape(tiles, grid, 16 // grid, grid, 16 // grid, z.shape[-1])
    spatial = image.mean(axis=(2, 4)).reshape(-1, z.shape[-1])
    max_spatial = 13 * grid * grid
    text = z[valid & ~visual]
    text_slots = tokens - max_spatial
    pooled = np.zeros((tokens, z.shape[-1]), np.float32)
    mask = np.zeros(tokens, np.bool_)
    pooled[:len(spatial)] = spatial
    mask[:len(spatial)] = True
    parts = np.array_split(text[:-1], min(len(text) - 1, text_slots - 1))
    for slot, part in enumerate(parts, start=max_spatial):
        pooled[slot] = part.mean(axis=0)
        mask[slot] = True
    pooled[-1] = text[-1]
    mask[-1] = True
    return pooled, mask


class FrozenReCogDrive:
    """Reuse the published image processor, conversation template and projection."""

    def __init__(self, device="cuda:0"):
        runtime_environment()
        import transformers
        from transformers import AutoConfig, AutoModel, AutoTokenizer

        sys.path.insert(0, str(UPSTREAM))
        from model.recogdrive_backbone import IMG_CONTEXT_TOKEN, IMG_START_TOKEN, IMG_END_TOKEN, system_message
        from model.utils.conversation import get_conv_template
        from model.utils.internvl_preprocess import load_image
        self.get_conv_template = get_conv_template
        self.load_image = load_image
        self.context = IMG_CONTEXT_TOKEN
        self.image_start = IMG_START_TOKEN
        self.image_end = IMG_END_TOKEN
        self.system_message = system_message
        self.device = torch.device(device)
        source = read_json(MODEL_INFO)
        if int(transformers.__version__.split(".")[0]) >= 5:
            # This published wrapper predates Transformers 5's top-level
            # post_init contract. Load its original local tensors strictly.
            from accelerate import init_empty_weights
            from safetensors.torch import load_file

            config = AutoConfig.from_pretrained(source["VLM"], trust_remote_code=True, local_files_only=True)
            with init_empty_weights():
                self.model = AutoModel.from_config(config, trust_remote_code=True, use_flash_attn=False)
            self.model.load_state_dict(load_file(Path(source["VLM"]) / "model.safetensors"), strict=True, assign=True)
            self.model = self.model.to(device=self.device)
        else:
            self.model = AutoModel.from_pretrained(
                source["VLM"], torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
                trust_remote_code=True, use_flash_attn=False, device_map={"": str(self.device)},
                local_files_only=True,
            )
        self.model.eval().requires_grad_(False)
        self.tokenizer = AutoTokenizer.from_pretrained(
            source["VLM"], trust_remote_code=True, use_fast=False, local_files_only=True,
        )
        self.model.img_context_token_id = self.tokenizer.convert_tokens_to_ids(self.context)
        self.tokenizer.padding_side = "left"
        self.model.language_model.lm_head.forward = torch.nn.Identity().forward

        if importlib.util.find_spec("omegaconf") is None and sys.version_info[:2] == (3, 12):
            # Reuse the pure-Python dependency on the current PPU image.
            sys.path.append("/mnt/workspace/Alpamayo/public/envs/alpamayo-drivers-ppu22/lib/python3.12/site-packages")
        state = torch.load(source["IL_checkpoint"]["path"], map_location="cpu", mmap=True, weights_only=False)
        state = state["state_dict"]
        weight = state["agent.action_head.feature_encoder.weight"]
        bias = state["agent.action_head.feature_encoder.bias"]
        if weight.shape != (384, 1536) or bias.shape != (384,):
            raise ValueError("Unexpected published IL projection shape")
        self.weight = weight.to(device=self.device, dtype=torch.float32)
        self.bias = bias.to(device=self.device, dtype=torch.float32)

    def prepare(self, case):
        question, aux = prompt_and_aux(case)
        pixels = self.load_image(case["images"][0], max_num=12)
        template = self.get_conv_template("internvl2_5")
        template.system_message = self.system_message
        template.append_message(template.roles[0], question)
        template.append_message(template.roles[1], None)
        image = self.image_start + self.context * (256 * len(pixels)) + self.image_end
        prompt = template.get_prompt().replace("<image>", image, 1)
        encoded = self.tokenizer([prompt], return_tensors="pt", padding="max_length", max_length=2800)
        ids = encoded["input_ids"]
        attn = encoded["attention_mask"]
        if ids.shape[1] != 2800 or int((ids == self.model.img_context_token_id).sum()) != 256 * len(pixels):
            raise ValueError(f"Native ReCogDrive context does not fit for {case['token']}: {len(pixels)} tiles, {ids.shape[1]} tokens")
        positions = attn.long().cumsum(-1) - 1
        positions.masked_fill_(attn == 0, 1)
        inputs = {"pixel_values": pixels.to(torch.bfloat16), "input_ids": ids,
                  "attention_mask": attn, "position_ids": positions}
        return inputs, aux

    @torch.inference_mode()
    def one(self, case, tokens=64):
        inputs, aux = self.prepare(case)
        valid = inputs["attention_mask"][0].numpy().astype(np.bool_)
        visual = inputs["input_ids"][0].numpy() == self.model.img_context_token_id
        if not valid[visual].all():
            raise ValueError("Image token masked as padding")
        flags = torch.ones(len(inputs["pixel_values"]), dtype=torch.long)
        device_inputs = {key: tensor.to(self.device) for key, tensor in inputs.items()}
        hidden = self.model(**device_inputs, image_flags=flags, use_cache=True,
                            output_hidden_states=False, return_dict=True).logits
        projected = torch.nn.functional.linear(hidden.float(), self.weight, self.bias)[0].cpu().numpy()
        z, mask = compress_tokens(projected, valid, visual, tokens)
        if not np.isfinite(z).all():
            raise ValueError(f"Invalid VLM conditions for {case['token']}")
        return {"z": z, "mask": mask, "aux": aux, "visual_tiles": int(visual.sum()) // 256}
