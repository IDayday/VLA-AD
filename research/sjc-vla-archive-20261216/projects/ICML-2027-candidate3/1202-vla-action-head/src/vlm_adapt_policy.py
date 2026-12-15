"""Run a saved adaptation arm directly on a real forward image and ego history."""

from dataclasses import asdict
from pathlib import Path

import torch

from vlm_adapt import NativeTrace
from vlm_adapt_train import Policy
from vlm_prefix import configure_runtime


class VLMAdaptPolicy:
    def __init__(self, checkpoint: Path, runtime: Path, device='cuda:0'):
        self.device = torch.device(device)
        configure_runtime(runtime)
        saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
        self.policy = Policy(saved['mode'], self.device).eval()
        if saved['head_config'] != asdict(self.policy.head.cfg):
            raise ValueError('Action-head configuration differs from the saved adaptation checkpoint')
        self.policy.load_state_dict(saved['model'])
        self.trace = NativeTrace(self.device)
        self.interval = .1

    @torch.inference_mode()
    def decide(self, image: Path, states, *, enabled=True):
        adaptation = self.policy.adapt
        # The VLM arm injects the learned weights in the native layer before
        # ordinary final normalization and pooling.
        injected = adaptation.adapter if enabled and adaptation.mode == 'vlm' else None
        observed, _ = self.trace.encode(image, states, adapter=injected)
        base = torch.from_numpy(observed['base']).to(self.device)[None]
        aux = torch.from_numpy(observed['aux']).to(self.device)[None]
        prefix = base.half() if adaptation.mode != 'post' else adaptation({'base': base}, enabled=enabled)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            chosen, _ = self.policy.head.decide(prefix, aux)
        action_id = int(chosen[0])
        return action_id, self.policy.head.commands[action_id].float().cpu().numpy()
