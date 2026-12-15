"""Capture the actual first ensemble invocation while leaving its issued command unchanged."""

import os
from pathlib import Path

import numpy as np
import torch

from proposal_ensemble_actor import Ensemble, MODES


def load_policy(checkpoint_path, device=None):
    network = Ensemble(checkpoint_path)
    file = Path(os.environ['EDGE_NAVSAFE_CACHE'])/'proposal-ensemble-live-first.npz'
    emitted = False

    def predict(z, query, aux):
        nonlocal emitted
        paths, *_ = network.automatic(z,query,aux)
        if not emitted:
            def raw_bf16(tensor):
                x=torch.as_tensor(tensor).detach().cpu()
                return x.view(torch.uint16).numpy() if x.dtype==torch.bfloat16 else x.numpy()
            np.savez(file,z=raw_bf16(z),query=raw_bf16(query),aux=torch.as_tensor(aux).detach().cpu().numpy(),**paths)
            emitted = True
        return torch.from_numpy(paths[MODES[0]])

    return predict
