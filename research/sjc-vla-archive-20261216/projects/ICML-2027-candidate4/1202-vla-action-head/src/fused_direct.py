"""A continuous raw-VLM actor with an initially silent attention residual."""
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from continuous import ContinuousActor


ARCHITECTURE = "fused_continuous_actor"
MODES = ("language", "image_only", "masked", "shuffled")
IMAGE_SLOTS = 52
TEXT_SLOTS = 12
WIDTH = 1536


class FusedActor(ContinuousActor):
    def __init__(self, width=192, depth=2, input_width=WIDTH, ego_only=False, fusion="language"):
        if input_width != WIDTH or ego_only or fusion not in MODES:
            raise ValueError("Expected a visual raw1536 actor with a registered fusion arm")
        super().__init__(width, depth, input_width, ego_only)
        self.fusion = fusion
        # Keep the original RNG sequence for the base head and training-only critic.
        with torch.random.fork_rng(devices=[]):
            self.fusion_tokens = nn.Sequential(nn.LayerNorm(input_width), nn.Linear(input_width, width))
            self.fusion_position = nn.Parameter(torch.randn(1, TEXT_SLOTS, width) * .02)
            self.fusion_query = nn.LayerNorm(width)
            self.fusion_read = nn.MultiheadAttention(width, 4, dropout=0., batch_first=True)
            self.fusion_gate = nn.Parameter(torch.zeros(()))

    def extra_inputs(self, z, mask):
        tokens = z[:, IMAGE_SLOTS:]
        valid = mask[:, IMAGE_SLOTS:]
        if self.fusion == "image_only":
            image = z[:, :IMAGE_SLOTS]
            present = mask[:, :IMAGE_SLOTS, None]
            pooled = F.adaptive_avg_pool1d(image.masked_fill(~present, 0).transpose(1, 2), TEXT_SLOTS).transpose(1, 2)
            support = F.adaptive_avg_pool1d(present.float().transpose(1, 2), TEXT_SLOTS).transpose(1, 2)
            tokens = pooled / support.clamp_min(1e-6)
            valid = support.squeeze(-1) > 0
        elif self.fusion == "masked":
            valid = torch.zeros_like(valid)
        elif self.fusion == "shuffled":
            # Order is derived independently for each current observation and uses no donor scene.
            permutation = tokens[:, :, 0].argsort(dim=1, stable=True)
            tokens = tokens.gather(1, permutation[..., None].expand_as(tokens))
            valid = valid.gather(1, permutation)
        return tokens, valid

    def encode(self, z, mask):
        image = super().image_tokens(z)
        features, valid = self.extra_inputs(z, mask)
        extra = self.fusion_tokens(features.masked_fill(~valid[..., None], 0)) + self.fusion_position
        return image, extra, valid

    def time_tokens(self, encoded, mask, aux):
        image, extra, valid = encoded
        state = self.state((aux / self.state_scale).clamp(-8, 8))
        tokens = state[:, None] + self.time
        read = self.read(tokens, image, image, key_padding_mask=~mask[:, :IMAGE_SLOTS], need_weights=False)[0]
        tokens = self.read_norm(tokens + read)
        any_valid = valid.any(1)
        safe_mask = valid.clone()
        safe_mask[:, 0] |= ~any_valid
        residual = self.fusion_read(self.fusion_query(tokens), extra, extra, key_padding_mask=~safe_mask,
                                    need_weights=False)[0]
        residual = residual.masked_fill(~any_valid[:, None, None], 0)
        tokens = tokens + self.fusion_gate.tanh() * residual
        for layer in self.layers:
            tokens = layer(tokens)
        return tokens

    def observe(self, z, mask, aux):
        encoded = self.encode(z, mask)
        latent = self.time_tokens(encoded, mask, aux)
        return encoded, latent, self.integrate(aux, self.control(latent).float())

    def forward(self, z, mask, aux):
        return self.from_encoded(self.encode(z, mask), mask, aux)

    def warm_load(self, path):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        spec = {"width": self.width, "depth": len(self.layers), "input_width": self.input_width, "ego_only": False}
        if checkpoint["architecture"] != "continuous_actor" or checkpoint["spec"] != spec:
            raise ValueError("Warm initialization must use a matching original 52-slot ContinuousActor")
        missing, extra = self.load_state_dict(checkpoint["state_dict"], strict=False)
        fusion = {name for name in self.state_dict() if name.startswith("fusion_")}
        if extra or set(missing) != fusion or self.fusion_gate.item() != 0:
            raise ValueError("Warm initialization may add only the zero-gated fusion branch")
        return checkpoint

    def checkpoint(self, spec, step):
        return {"architecture": ARCHITECTURE, "spec": spec,
                "state_dict": {key: value.detach().cpu() for key, value in self.state_dict().items()}, "step": step}


class DrivingPolicy:
    feature_width = WIDTH

    def __init__(self, checkpoint, device="cuda:0"):
        self.device = torch.device(device)
        artifact = torch.load(Path(checkpoint), map_location="cpu", weights_only=True)
        if artifact["architecture"] != ARCHITECTURE:
            raise ValueError("Expected a frozen fused direct actor checkpoint")
        self.model = FusedActor(**artifact["spec"])
        self.model.load_state_dict(artifact["state_dict"], strict=True)
        self.model.to(device).eval()

    @torch.inference_mode()
    def from_features(self, z, mask, aux):
        z = torch.as_tensor(z, device=self.device).float().reshape(1, 64, WIDTH)
        mask = torch.as_tensor(mask, device=self.device).bool().reshape(1, 64)
        aux = torch.as_tensor(aux, device=self.device).float().reshape(1, 24)
        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            plan = self.model(z, mask, aux)[0].float().cpu().numpy()
        if plan.shape != (8, 3) or not np.isfinite(plan).all():
            raise ValueError("Expected one finite eight-pose rear-axle trajectory")
        return plan
