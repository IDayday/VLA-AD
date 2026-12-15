"""Per-episode input and trajectory fingerprints shared by NavSafe PPU comparison arms."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np


def record(*,image,history,status,trajectory,scenario,frame,seed):
    destination=os.environ.get('C4_NAVSAFE_TRACE')
    if not destination:return
    p=Path(destination).resolve();root=Path(__file__).resolve().parents[1]/'runtime/navsafe_senior_ppu'
    if not p.is_relative_to(root):raise ValueError('NavSafe trace must belong to candidate4')
    def signature(data,dtype):
        arr=np.ascontiguousarray(data,dtype=dtype)
        return hashlib.sha256(arr.tobytes()).hexdigest()
    row={'scenario':str(scenario),'frame':int(frame),'seed':int(seed),'rgb_shape':list(image.shape),
         'rgb_sha256':signature(image,'uint8'),'history_sha256':signature(history,'<f8'),
         'status_sha256':signature(status,'<f8'),'plan_sha256':signature(trajectory,'<f4'),
         'trajectory_ego_f32':np.asarray(trajectory,dtype='<f4').tolist()}
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('a',encoding='utf-8') as f:f.write(json.dumps(row,separators=(',',':'))+'\n')
