"""Load the frozen single-plan head for the team's NavSafe PPU callback protocol."""
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from navsafe_worker import configure, direct
from score_pack import digest


TASK=Path(__file__).resolve().parents[1]


def create_policy():
    role=os.environ['C4_NAVSAFE_ARM']
    key={'primary':'primary_name','control':'control_name'}[role]
    frozen=TASK/'weights/frozen-primary-v1';selection=json.loads((frozen/'selection.json').read_text())
    catalog=frozen/'models.json'
    if selection['models_sha256']!=digest(catalog):raise ValueError('Changed frozen action-head manifest')
    matches=[m for m in json.loads(catalog.read_text()) if m['name']==selection[key]]
    if len(matches)!=1:raise ValueError('Ambiguous NavSafe callback identity')
    model=matches[0];checkpoint=Path(model['checkpoint']).resolve()
    if checkpoint.parent!=frozen or digest(checkpoint)!=model['sha256']:
        raise ValueError('Changed frozen NavSafe action head')
    cache=Path(os.environ['C4_NAVSAFE_CACHE']).resolve()
    if not cache.is_relative_to(TASK/'runtime/navsafe_senior_ppu'):
        raise ValueError('Callback cache must be in the current project')
    from raw_vlm import VLM
    args=SimpleNamespace(width=1536,policy_module='continuous_policy',checkpoint=checkpoint,device='cuda:0',vlm_path=VLM)
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    inference=direct(args,torch,configure(cache))

    def predict(*,image,history,status,scenario,frame,seed):
        if not scenario or int(frame)<0 or int(seed)<0:raise ValueError('Invalid matched PPU episode identity')
        rgb=np.asarray(image);h=np.asarray(history,dtype=np.float32);s=np.asarray(status,dtype=np.float32)
        if (rgb.dtype!=np.uint8 or rgb.ndim!=3 or rgb.shape[-1]!=3 or h.shape!=(4,3) or s.shape!=(8,)
                or not np.isfinite(h).all() or not np.isfinite(s).all() or not np.allclose(h[-1],0,rtol=0,atol=1e-6)):
            raise ValueError('Invalid visible camera or ego observation')
        return inference(rgb,h,s)
    return predict
