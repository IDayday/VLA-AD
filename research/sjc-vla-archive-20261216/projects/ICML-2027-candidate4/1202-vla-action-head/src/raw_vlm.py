"""Published ReCogDrive VLM final states without an action-head dependency."""
from dataclasses import dataclass
from pathlib import Path
import os
import sys
from types import SimpleNamespace

import numpy as np
import torch

from features_data import RECOG, TASK, read_json
from features_online import FrozenReCogDrive, UPSTREAM


VLM = Path("/mnt/yehr_workspace/ReCogDrive/ReCogDrive/recogdrive/ReCogDrive-VLM-2B")
VLM_SHA256 = "79fb39297e322cd2d3dc68d4f23b86ff85806b336a4d5d0ed5db9b66e4034a3c"
WIDTH = 1536
SLOTS = 64
VISUAL_SLOTS = 52
SEQUENCE = 2800
HISTORY_SOURCE = RECOG / "1104-hugsim_core_workflow_evaluation/frozen_code/r006"


def runtime_path(path):
    path = Path(path).resolve()
    root = TASK / "runtime"
    if path == root or not path.is_relative_to(root) or not path.relative_to(root).parts[0].startswith("raw_vlm"):
        raise ValueError("Use a runtime/raw_vlm* directory inside this task")
    return path


def configure_runtime(runtime):
    runtime = runtime_path(runtime)
    for name in ("HF_HOME", "HF_MODULES_CACHE", "XDG_CACHE_HOME", "TORCH_HOME",
                 "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR", "TMPDIR"):
        folder = runtime / name.lower()
        folder.mkdir(parents=True, exist_ok=True)
        os.environ[name] = str(folder)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    sys.dont_write_bytecode = True


@dataclass(frozen=True)
class Layout:
    valid_start: int
    valid_stop: int
    image_start: int
    image_stop: int
    tiles: int


def layout_for(inputs, image_token_id):
    ids = inputs["input_ids"][0].numpy()
    attn = inputs["attention_mask"][0].numpy().astype(np.bool_)
    positions = inputs["position_ids"][0].numpy()
    valid = np.flatnonzero(attn)
    image = np.flatnonzero(ids == image_token_id)
    tiles = len(inputs["pixel_values"])
    if (ids.shape != (SEQUENCE,) or not 1 <= tiles <= 13 or not len(image)
            or len(image) != 256 * tiles or not attn[image].all()
            or not np.array_equal(image, np.arange(image[0], image[-1] + 1))
            or not np.array_equal(valid, np.arange(valid[-1] + 1))
            or not np.array_equal(positions[valid], np.arange(len(valid)))
            or not valid[0] < image[0] or not image[-1] < valid[-1]):
        raise ValueError("Unexpected protected image/text sequence")
    return Layout(int(valid[0]), int(valid[-1]) + 1, int(image[0]), int(image[-1]) + 1, tiles)


def pool_fp32(hidden, layout):
    """Keep visual tile/quadrant order, ordered text segments and final token intact."""
    shape = (layout.tiles, 2, 8, 2, 8, hidden.shape[-1])
    image = hidden[layout.image_start:layout.image_stop].float().reshape(shape)
    image_slots = image.mean(dim=(2, 4)).reshape(-1, hidden.shape[-1])
    text = torch.cat((hidden[layout.valid_start:layout.image_start], hidden[layout.image_stop:layout.valid_stop]), dim=0).float()
    output = hidden.new_zeros((SLOTS, hidden.shape[-1]), dtype=torch.float32)
    mask = hidden.new_zeros(SLOTS, dtype=torch.bool)
    output[:len(image_slots)] = image_slots
    mask[:len(image_slots)] = True

    groups = min(len(text) - 1, SLOTS - VISUAL_SLOTS - 1)
    length, extra = divmod(len(text) - 1, groups)
    offset = 0
    for group in range(groups):
        end = offset + length + (group < extra)
        output[VISUAL_SLOTS + group] = text[offset:end].mean(dim=0)
        offset = end
    output[-1] = text[-1]
    mask[VISUAL_SLOTS:VISUAL_SLOTS + groups] = True
    mask[-1] = True
    return output, mask


class RawInputs:
    def __init__(self, runtime):
        configure_runtime(runtime)
        from transformers import AutoTokenizer

        sys.path.insert(0, str(UPSTREAM))
        from model.recogdrive_backbone import IMG_CONTEXT_TOKEN, IMG_END_TOKEN, IMG_START_TOKEN, system_message
        from model.utils.conversation import get_conv_template
        from model.utils.internvl_preprocess import load_image

        self.get_conv_template = get_conv_template
        self.load_image = load_image
        self.system_message = system_message
        self.context, self.image_start, self.image_end = IMG_CONTEXT_TOKEN, IMG_START_TOKEN, IMG_END_TOKEN
        self.tokenizer = AutoTokenizer.from_pretrained(VLM, trust_remote_code=True, use_fast=False, local_files_only=True)
        self.tokenizer.padding_side = "left"
        self.model = SimpleNamespace(img_context_token_id=self.tokenizer.convert_tokens_to_ids(self.context))

    def prepare(self, case):
        # Keep all valid token IDs and their RoPE positions. With left padding,
        # changing suffix length moves identical image tokens physically and
        # may change low-precision attention numerics.
        inputs, aux = FrozenReCogDrive.prepare(self, case)
        pad = SEQUENCE - int(inputs["attention_mask"].sum())
        for key in ("input_ids", "attention_mask", "position_ids"):
            inputs[key] = inputs[key].roll(-pad, dims=-1)
        return inputs, aux

    def layout(self, inputs):
        return layout_for(inputs, self.model.img_context_token_id)


class RawVLM:
    """Frozen public InternVL and Qwen2 decoder, producing raw 1536-wide features."""

    def __init__(self, device="cuda:0", *, runtime=TASK / "runtime/raw_vlm_runtime"):
        self.inputs = RawInputs(runtime)
        self.device = torch.device(device)
        from transformers import AutoConfig, AutoModel, __version__

        source = read_json(VLM / "config.json")
        if source["hidden_size"] != WIDTH or source["llm_config"]["architectures"] != ["Qwen2ForCausalLM"]:
            raise ValueError("Unexpected published 2B model architecture")
        if int(__version__.split(".")[0]) >= 5:
            from accelerate import init_empty_weights
            from safetensors.torch import load_file

            config = AutoConfig.from_pretrained(VLM, trust_remote_code=True, local_files_only=True)
            with init_empty_weights():
                model = AutoModel.from_config(config, trust_remote_code=True, use_flash_attn=False)
            model.load_state_dict(load_file(VLM / "model.safetensors"), strict=True, assign=True)
            model = model.to(self.device)
        else:
            model = AutoModel.from_pretrained(
                VLM, trust_remote_code=True, local_files_only=True, use_flash_attn=False,
                torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, device_map={"": str(self.device)},
            )
        self.model = model.eval().requires_grad_(False)
        self.decoder = self.model.language_model.model
        if self.decoder.config._attn_implementation != "eager":
            raise ValueError("Expected the frozen eager causal decoder")

    @torch.inference_mode()
    def forward(self, inputs, layout):
        gpu = {name: value.to(self.device) for name, value in inputs.items()}
        visual = self.model.extract_feature(gpu["pixel_values"]).reshape(-1, WIDTH)
        if visual.shape != (layout.image_stop - layout.image_start, WIDTH):
            raise ValueError(f"Unexpected visual vision tile shape {tuple(visual.shape)}")
        embedding = self.model.language_model.get_input_embeddings()(gpu["input_ids"])
        embedding[0, layout.image_start:layout.image_stop] = visual
        output = self.decoder(
            inputs_embeds=embedding, attention_mask=gpu["attention_mask"], position_ids=gpu["position_ids"],
            use_cache=False, output_hidden_states=False, return_dict=True,
        ).last_hidden_state
        if output.shape != (1, SEQUENCE, WIDTH) or output.dtype != torch.bfloat16:
            raise ValueError(f"Unexpected final VLM state {tuple(output.shape)} {output.dtype}")
        return output[0]

    @torch.inference_mode()
    def feature_tensors(self, case):
        inputs, aux = self.inputs.prepare(case)
        layout = self.inputs.layout(inputs)
        z, mask = pool_fp32(self.forward(inputs, layout), layout)
        return {"z": z.bfloat16(), "mask": mask, "aux": torch.as_tensor(aux, device=self.device),
                "visual_tiles": layout.tiles}

    @torch.inference_mode()
    def one(self, case):
        out = self.feature_tensors(case)
        z = out["z"].cpu()
        if not bool(torch.isfinite(z).all()):
            raise ValueError(f"Nonfinite raw VLM state at {case['token']}")
        return {"z": z.view(torch.uint16).numpy(), "mask": out["mask"].cpu().numpy(),
                "aux": out["aux"].cpu().numpy(), "visual_tiles": out["visual_tiles"]}


class RawVLMHUGSIM:
    """Per-episode causal observation history for a resident raw-1536 front end."""

    def __init__(self, frontend, scenario_id):
        sys.path.insert(0, str(HISTORY_SOURCE))
        from hg_observations import ObservationHistory

        self.frontend = frontend
        self.history = ObservationHistory(scenario_id)

    def one(self, obs, info, step):
        allowed = {key: info[key] for key in ("ego_box", "timestamp", "ego_velo", "accelerate", "ego_steer", "command")}
        rgb = obs["rgb"]["CAM_FRONT"]
        payload = self.history.payload({"rgb": {"CAM_FRONT": rgb}}, allowed, step)
        case = {**payload["case"], "images": [rgb]}
        return {"token": case["token"], **self.frontend.feature_tensors(case)}
