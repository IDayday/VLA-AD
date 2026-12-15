"""Released Qwen-Drive VLM front-camera observation adapter without the planner."""
from importlib import import_module
from pathlib import Path
from types import ModuleType, SimpleNamespace
import hashlib
import json
import os
import sys

import numpy as np
from PIL import Image
import torch
from torch.nn.functional import adaptive_avg_pool2d

from features_data import TASK, read_json
from features_online import prompt_and_aux
from features_pack import sha


PROJECT = Path("/mnt/workspace/Qwen-Drive")
WEIGHTS = PROJECT / "weights/Qwen-Drive-1.0-4B"
VENDOR = PROJECT / "1125-qwen_drive_integration/vendor/Qwen-Drive-1.0/src/qwen_drive"
SEQUENCE = 1536
SLOTS = 64
GRID = (4, 13)
VISUAL = GRID[0] * GRID[1]
PREFIX = "vlm.model."
REVISION = "28484089a7cc8c335cf5089fb0745cf7c49b6eaa"
EXPECTED_SHA = "b9de4bf448f57485fdaa45c60b1eea8e41a4b6ae82ec0cee8855a1e0301caccc"
ASSETS = ("config.json", "tokenizer.json", "tokenizer_config.json", "merges.txt", "vocab.json", "model.safetensors")


def runtime_path(path):
    root = TASK / "runtime"
    path = Path(path).resolve()
    if not path.is_relative_to(root) or path == root or not path.relative_to(root).parts[0].startswith("qwen_backbone"):
        raise ValueError("Use the current task's runtime/qwen_backbone* cache")
    return path


def configuration():
    source = read_json(WEIGHTS / "config.json")
    vlm = source["vlm_config"]
    if vlm["model_type"] != "qwen3_5" or vlm["architectures"] != ["Qwen3_5ForConditionalGeneration"]:
        raise ValueError("Unexpected released Qwen-Drive visual model")
    return source, vlm, vlm["text_config"]["hidden_size"]


def binding(*, verify_weights):
    manifest = WEIGHTS / "manifest.json"
    release = read_json(manifest)
    if release["repo"] != "Qwen/Qwen-Drive-1.0-4B" or release["revision"] != REVISION:
        raise ValueError("Unexpected Qwen-Drive release")
    lookup = {item["path"]: item for item in release["files"]}
    proofs = {}
    for name in ASSETS:
        path = WEIGHTS / name
        item = lookup[name]
        if path.stat().st_size != item["size"]:
            raise ValueError(f"Invalid checkpoint component {name}")
        if name == "model.safetensors" and not verify_weights:
            digest = item["lfs"]["oid"]
        else:
            digest = sha(path)
            if "lfs" in item:
                if digest != item["lfs"]["oid"]:
                    raise ValueError(f"Published LFS hash mismatch for {name}")
            else:
                contents = path.read_bytes()
                oid = hashlib.sha1(f"blob {len(contents)}\0".encode() + contents).hexdigest()
                if oid != item["oid"]:
                    raise ValueError(f"Published git blob mismatch for {name}")
        proofs[name] = {"size": item["size"], "sha256": digest}
    if proofs["model.safetensors"]["sha256"] != EXPECTED_SHA:
        raise ValueError("VLM release fingerprint changed")
    source_names = ("scene.py", "configuration_qwen_drive.py")
    return {"repo": release["repo"], "revision": REVISION, "manifest_sha256": sha(manifest), "files": proofs,
            "processor_source": {f: sha(VENDOR / f) for f in source_names},
            "observed_width_from_config": configuration()[2]}


def native_scene():
    # Read only the two declared vendor modules. Running package __init__ would
    # import the planning expert even when we only need its VQA preprocessor.
    name = "_candidate4_official_qwen_observation"
    if name not in sys.modules:
        namespace = ModuleType(name)
        namespace.__path__ = [str(VENDOR)]
        namespace.__package__ = name
        sys.modules[name] = namespace
    return import_module(f"{name}.scene")


def configure_cache(cache):
    cache = runtime_path(cache)
    for key in ("HF_HOME", "HF_MODULES_CACHE", "XDG_CACHE_HOME", "TORCH_HOME",
                "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR", "TMPDIR"):
        path = cache / key.lower()
        path.mkdir(exist_ok=True, parents=True)
        os.environ[key] = str(path)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    sys.dont_write_bytecode = True


class QwenInputs:
    def __init__(self, cache):
        configure_cache(cache)
        from transformers import AutoConfig, AutoTokenizer

        source, vlm, self.width = configuration()
        self.config = AutoConfig.for_model(**vlm)
        image_fields = ("image_patch_size", "image_spatial_merge_size", "image_temporal_patch_size",
                        "current_image_pixels", "history_image_pixels")
        pre = SimpleNamespace(**{key: source[key] for key in image_fields}, vlm_config=self.config)
        self.scene = native_scene()
        self.tokenizer = AutoTokenizer.from_pretrained(WEIGHTS, local_files_only=True, trust_remote_code=False)
        self.processor = self.scene.QwenDriveProcessor(self.tokenizer, pre)

    def one(self, case):
        if len(case["raw_states"]) != 4 or len(case["images"]) != 1:
            raise ValueError("Use exactly one current front image and four causal state samples")
        question, aux = prompt_and_aux(case)
        question = ("<FRONT VIEW> is the only observed image, at t=0.\n" +
                    question.removeprefix("<image>\n"))
        image = case["images"][0]
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image)
        prompt = self.processor.encode_vqa([self.scene.CameraFrame(image)], question)
        ids = prompt["input_ids"]
        valid = ids.shape[-1]
        if not valid < SEQUENCE:
            raise ValueError(f"Expected prompt shorter than fixed right padding: {case['token']}")
        pad = torch.full((1, SEQUENCE - valid), self.tokenizer.pad_token_id, dtype=ids.dtype)
        ids = torch.cat((ids, pad), dim=-1)
        attention = (torch.arange(SEQUENCE)[None] < valid).long()
        modality = (ids == self.config.image_token_id).long()
        image_slots, = modality.nonzero(as_tuple=True)[1:]
        time, height, width = prompt["image_grid_thw"][0].tolist()
        merge = self.config.vision_config.spatial_merge_size
        grid = (height // merge, width // merge)
        if time != 1 or len(image_slots) != grid[0] * grid[1] or not torch.equal(
                image_slots, torch.arange(image_slots[0], image_slots[0] + len(image_slots))) or image_slots[-1] >= valid:
            raise ValueError("Published processor emitted an unexpected image token layout")
        prompt.update(input_ids=ids, attention_mask=attention, mm_token_type_ids=modality)
        return prompt, aux, valid, image_slots, grid


class QwenBackbone:
    """Decode only the released Qwen visual and language base, with no generated tokens."""

    def __init__(self, device, cache):
        self.inputs = QwenInputs(cache)
        self.device = torch.device(device)
        self.width = self.inputs.width
        from accelerate import init_empty_weights
        from safetensors.torch import load_file
        from transformers import AutoModel

        with init_empty_weights():
            model = AutoModel.from_config(self.inputs.config, attn_implementation="sdpa")
        source = load_file(WEIGHTS / "model.safetensors")
        if not source or not all(key.startswith(PREFIX) for key in source):
            raise ValueError("The released checkpoint unexpectedly includes non-VLM tensors")
        weights = {key.removeprefix(PREFIX): value for key, value in source.items()}
        if set(weights) != set(model.state_dict()) or not any(key.startswith("visual.") for key in weights):
            raise ValueError("Published checkpoint and bare Qwen model keysets do not match")
        model.load_state_dict(weights, strict=True, assign=True)
        self.key_count = len(weights)
        self.model = model.to(self.device).eval().requires_grad_(False)
        if self.model.config.text_config.hidden_size != self.width:
            raise ValueError("Released config width disagrees with model")

    @torch.inference_mode()
    def forward(self, inputs):
        gpu = {key: val.to(self.device, dtype=torch.bfloat16 if key == "pixel_values" else None)
               for key, val in inputs.items()}
        state = self.model(**gpu, use_cache=False, return_dict=True).last_hidden_state
        if state.shape != (1, SEQUENCE, self.width) or state.dtype != torch.bfloat16:
            raise ValueError(f"Unexpected Qwen final hidden state {tuple(state.shape)}, {state.dtype}")
        return state[0]

    @torch.inference_mode()
    def one(self, case):
        inputs, aux, valid, image_ids, grid = self.inputs.one(case)
        hidden = self.forward(inputs)
        image = hidden[image_ids[0]:image_ids[-1] + 1].float().reshape(*grid, self.width)
        pooled = adaptive_avg_pool2d(image.permute(2, 0, 1)[None], GRID)[0].permute(1, 2, 0).reshape(VISUAL, self.width)
        text = torch.cat((hidden[:image_ids[0]], hidden[image_ids[-1] + 1:valid])).float()
        bands = torch.tensor_split(text[:-1], SLOTS - VISUAL - 1)
        z = torch.cat((pooled, torch.stack([band.mean(0) for band in bands]), text[-1:])).bfloat16()
        if z.shape != (SLOTS, self.width) or not bool(torch.isfinite(z).all()):
            raise ValueError(f"Unexpected nonfinite pooled Qwen observation at {case['token']}")
        return {"z": z.cpu().view(torch.uint16).numpy(), "mask": np.ones(SLOTS, dtype=bool),
                "aux": aux, "source_image_grid": grid, "valid_tokens": valid}
