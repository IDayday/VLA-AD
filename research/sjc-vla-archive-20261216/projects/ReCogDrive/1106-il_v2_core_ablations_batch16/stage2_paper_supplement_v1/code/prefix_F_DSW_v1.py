"""Real native position/scene/head gradient check for unfinished G3 inputs."""
from pathlib import Path
import os
import socket
import sys
import hashlib
import numpy as np
from s201_actual_matching_v1 import read,ref,save

ROOT=Path(__file__).resolve().parents[1];B16=ROOT.parent
sys.path.insert(0,str(B16/'frozen/train_v1'))


def main():
    import b13_common
    b13_common.TASKROOT=ROOT;b13_common.environment('S212_F_DSW','drivor')
    import torch
    from b8s2_model_v1 import native_parts,KEYS
    assert socket.gethostname().startswith('dsw-') and torch.cuda.device_count()==1
    torch.set_num_threads(1);torch.manual_seed(20261027)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    proof=ROOT/'cache/S212_native_prefix3_v2/DSW/rank00/COMPLETE.json';record=read(proof)
    ids=np.load(record['indices']['path']);material=np.load(record['material']['path'])
    parts,_=native_parts();parts.cuda().eval().requires_grad_(False)
    def digest(module):
        h=hashlib.sha256()
        for key,value in sorted(module.state_dict().items()):h.update(key.encode());h.update(value.detach().cpu().numpy().tobytes())
        return h.hexdigest()
    frozen={key:digest(parts[key]) for key in ['position','ego']}
    parts['attention'].requires_grad_(True);parts['heads'].requires_grad_(True)
    with torch.no_grad():query=parts['position'](torch.tensor(material,device='cuda').flatten(2))
    cache=b13_common.W/'1028-drivor_trajectory_selection_batch8/stage2/cache/native_scene_v1'
    scene=torch.tensor(np.array(np.load(cache/'scene.npy',mmap_mode='r')[ids,:16]),device='cuda')
    ego=torch.tensor(np.array(np.load(cache/'ego.npy',mmap_mode='r')[ids]),device='cuda')
    tokens=parts['attention'](query,scene)+ego
    logits=torch.stack([parts['heads'][key](tokens).squeeze(-1) for key in KEYS],-1)
    baseline=read(B16/'resources/NEW_BASELINE.json');feedback=read(baseline['feedback']['path'])
    target=torch.tensor(np.array(np.load(feedback['arrays']['components'],mmap_mode='r')[ids].mean(2)),device='cuda',dtype=torch.float32)
    loss=torch.nn.functional.binary_cross_entropy_with_logits(logits,target);loss.backward()
    parameters=list(parts['attention'].parameters())+list(parts['heads'].parameters())
    gradient=torch.nn.utils.clip_grad_norm_(parameters,1.,error_if_nonfinite=True)
    assert float(gradient)>0 and frozen=={key:digest(parts[key]) for key in frozen}
    save(ROOT/'resources/S212_NATIVE_PREFIX_F_DSW_V1.json',dict(
        status='PASS_S212_NATIVE_PREFIX_F_DSW',prefix_input=ref(proof),
        query_shape=list(query.shape),loss=float(loss),gradient=float(gradient),
        frozen_hashes=frozen,teacher_final_G5_feedback=baseline['feedback'],
        no_A_used_or_trained=True,Native_Nav1_initialization=True))
    print('S212_PREFIX_NATIVE_F_DSW_GRADIENT_PASS',flush=True)


if __name__=='__main__':main()
