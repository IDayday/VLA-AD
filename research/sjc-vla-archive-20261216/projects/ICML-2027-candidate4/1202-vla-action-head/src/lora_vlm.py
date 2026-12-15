"""Differentiable right-padded ReCogDrive at the last one or two decoder blocks."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn.functional import linear

from continuous import ContinuousActor
from features_online import MODEL_INFO
from features_data import read_json
from lora_vlm_data import ref, runtime_path, signed
import raw_vlm
from train_direct import one_step


FORMAT = "candidate4-raw1536-lora-single-plan-v1"


class LowRankLinear(nn.Module):
    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base = base
        self.scale = alpha / rank
        self.enabled = True
        device = base.weight.device
        self.a = nn.Parameter(torch.empty(rank, base.in_features, device=device, dtype=torch.float32))
        self.b = nn.Parameter(torch.zeros(base.out_features, rank, device=device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.a, a=5 ** .5)

    def forward(self, x):
        base = self.base(x)
        if not self.enabled:
            return base
        with torch.autocast(device_type=x.device.type, enabled=False):
            delta = linear(linear(x.float(), self.a), self.b) * self.scale
        return base + delta.to(base.dtype)


def public_binding():
    source = read_json(MODEL_INFO)
    model = source["VLM_files"]
    if Path(source["VLM"]) != raw_vlm.VLM or not any(
        Path(item["path"]).name == "model.safetensors" and item["sha256"] == raw_vlm.VLM_SHA256 for item in model
    ):
        raise ValueError("Unexpected base VLM")
    for item in model:
        signed(Path(item["path"]), item["sha256"])
    dynamic = sorted(raw_vlm.VLM.glob("*.py")) + [raw_vlm.VLM / "merges.txt"]
    prep = [raw_vlm.UPSTREAM / name for name in (
        "model/recogdrive_backbone.py", "model/utils/internvl_preprocess.py", "model/utils/conversation.py"
    )]
    return {"published": model, "runtime_code": [ref(p) for p in (*dynamic, *prep)]}


class RawLoRA(nn.Module):
    """Frozen published backbone, trainable low-rank projections and one continuous actor."""

    def __init__(self, device, scratch, spec, adapter):
        super().__init__()
        self.device = torch.device(device)
        if (spec["input_width"] != raw_vlm.WIDTH or spec["ego_only"] or adapter["blocks"] not in (1, 2)
                or not 0 < adapter["rank"] <= 64 or adapter["alpha"] <= 0):
            raise ValueError("Expected a visual 1536-wide single-trajectory actor and 1–2 adapted decoder blocks")
        self.spec = dict(spec)
        self.adapter = dict(adapter)
        runtime_path(scratch)
        # Use precisely the frozen RawVLM loader with this process's task-private cache directory.
        with patch.object(raw_vlm, "runtime_path", runtime_path):
            self.frontend = raw_vlm.RawVLM(device, runtime=scratch)
        self.base = self.frontend.model
        layers = self.frontend.decoder.layers
        self.projections = {}
        for index in range(len(layers) - adapter["blocks"], len(layers)):
            attention = layers[index].self_attn
            for name in (("q_proj", "v_proj", "o_proj") if adapter["include_o"] else ("q_proj", "v_proj")):
                original = getattr(attention, name)
                if not isinstance(original, nn.Linear) or original.weight.requires_grad:
                    raise ValueError("Unexpected published Qwen2 projection")
                adapted = LowRankLinear(original, adapter["rank"], adapter["alpha"])
                setattr(attention, name, adapted)
                self.projections[f"layers.{index}.{name}"] = adapted
        self.actor = ContinuousActor(**spec).to(device)

    def train(self, mode=True):
        super().train(mode)
        # LoRA has no dropout and the published modules run in release evaluation mode.
        self.base.eval()
        return self

    @classmethod
    def from_actor(cls, checkpoint, device, scratch, adapter):
        model = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if model["architecture"] != "continuous_actor":
            raise ValueError("Expected a trained ContinuousActor checkpoint")
        out = cls(device, scratch, model["spec"], adapter)
        out.actor.load_state_dict(model["state_dict"], strict=True)
        return out

    def switch(self, enabled):
        for module in self.projections.values():
            module.enabled = enabled

    def features(self, case):
        inputs, aux = self.frontend.inputs.prepare(case)
        layout = self.frontend.inputs.layout(inputs)
        gpu = {name: tensor.to(self.device) for name, tensor in inputs.items()}
        with torch.no_grad():
            pixels = self.base.extract_feature(gpu["pixel_values"]).reshape(-1, raw_vlm.WIDTH)
            embedding = self.base.language_model.get_input_embeddings()(gpu["input_ids"])
            if len(pixels) != layout.image_stop - layout.image_start:
                raise ValueError(f"Unexpected tile count at {case['token']}")
            embedding[0, layout.image_start:layout.image_stop] = pixels
        out = self.frontend.decoder(inputs_embeds=embedding, attention_mask=gpu["attention_mask"],
                                    position_ids=gpu["position_ids"], use_cache=False,
                                    output_hidden_states=False, return_dict=True).last_hidden_state
        if tuple(out.shape) != (1, raw_vlm.SEQUENCE, raw_vlm.WIDTH) or out.dtype != torch.bfloat16:
            raise ValueError(f"Unexpected final hidden states at {case['token']}")
        z, mask = raw_vlm.pool_fp32(out[0], layout)
        return z.bfloat16(), mask, torch.as_tensor(aux, device=self.device)

    def forward(self, cases, target=None, objective=None):
        z, mask, aux = (torch.stack(item) for item in zip(*(self.features(case) for case in cases), strict=True))
        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            if target is None:
                return self.actor(z.float(), mask, aux)
            ids, labels, gt, bank = target
            contiguous = torch.arange(len(cases), device=self.device).reshape(-1, 2)
            batch = (contiguous, ids, labels)
            panel = SimpleNamespace(z=z, mask=mask, aux=aux, gt=gt, poses=bank, has_v1=True)
            return one_step(self.actor, batch, panel, objective,)

    def trainable_adapters(self):
        return {f"{key}.{part}": getattr(module, part) for key, module in self.projections.items() for part in ("a", "b")}

    def package(self, provenance):
        return {"architecture": FORMAT, "spec": self.spec, "adapter": self.adapter,
                "lora": {k: v.detach().cpu() for k, v in self.trainable_adapters().items()},
                "head": {k: v.detach().cpu() for k, v in self.actor.state_dict().items()}, "provenance": provenance}

    def restore(self, package):
        if package["architecture"] != FORMAT or package["spec"] != self.spec or package["adapter"] != self.adapter:
            raise ValueError("LoRA checkpoint architecture mismatch")
        trainable = self.trainable_adapters()
        if set(trainable) != set(package["lora"]):
            raise ValueError("LoRA projection keys changed")
        with torch.no_grad():
            for name, parameter in trainable.items():
                source = package["lora"][name]
                if parameter.shape != source.shape or parameter.dtype != source.dtype or not torch.isfinite(source).all():
                    raise ValueError(f"Invalid saved adapter tensor {name}")
                parameter.copy_(source)
        self.actor.load_state_dict(package["head"], strict=True)


class DrivingPolicy:
    """Online deployment from the current original image and its causal ego states."""

    def __init__(self, checkpoint, device, scratch):
        package = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if package["architecture"] != FORMAT or package["provenance"]["public_vlm"] != public_binding():
            raise ValueError("Checkpoint does not bind the current released VLM")
        self.model = RawLoRA(device, scratch, package["spec"], package["adapter"]).eval()
        self.model.restore(package)

    @torch.inference_mode()
    def from_case(self, case):
        plan = self.model([case])[0].float().cpu().numpy()
        if plan.shape != (8, 3) or not np.isfinite(plan).all():
            raise ValueError(f"Invalid continuous plan at {case['token']}")
        return plan
