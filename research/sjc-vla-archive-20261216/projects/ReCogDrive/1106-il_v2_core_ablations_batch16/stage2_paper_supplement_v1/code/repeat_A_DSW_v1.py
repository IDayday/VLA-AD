"""One real backward pass per repeated architecture on DSW, no DLC single card."""
from pathlib import Path
import gc
import os
import socket
import sys
import numpy as np
from s201_actual_matching_v1 import read,ref,save

ROOT=Path(__file__).resolve().parents[1];B16=ROOT.parent
sys.path.insert(0,str(B16/'frozen/train_v1'))


def main():
    import b13_common
    b13_common.TASKROOT=ROOT;b13_common.environment('S209_DSW')
    import torch
    from b13_v1_core import Data,make_model
    assert socket.gethostname().startswith('dsw-') and torch.cuda.device_count()==1
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    prepared=read(ROOT/'resources/S209_READY_REPEAT_CONFIGS_V1.json');rows=[]
    for item in prepared['models']:
        if item['kind']!='A_and_F' or item['seed']!=20261026:continue
        cfg=read(item['config']['path']);torch.manual_seed(cfg['seed']);data=Data(cfg)
        model=make_model(cfg).cuda().eval();frozen=model.frozen_hash()
        e={k:v.cuda() for k,v in data.batch([int(data.ids[0])]).items()}
        output=model(e);loss=16*(output['endpoints'][:,:,-1]-e['target']).square().mean()
        loss.backward();parameters=[p for p in model.bridge.parameters() if p.requires_grad]
        gradient=torch.nn.utils.clip_grad_norm_(parameters,1.,error_if_nonfinite=True)
        assert float(gradient)>0 and model.frozen_hash()==frozen and torch.isfinite(loss)
        assert output['trajectory'].shape==(1,cfg['K']+1,8,3)
        rows.append(dict(label=item['label'],config=item['config'],loss=float(loss),gradient=float(gradient),
                         candidates=cfg['K']+1,calls=model.calls,frozen_modules_unchanged=True))
        del model,data,e,output,loss,parameters;gc.collect();torch.cuda.empty_cache()
    assert len(rows)==5
    save(ROOT/'resources/S209_READY_REPEATS_DSW_V1.json',dict(
        status='PASS_S209_FIVE_REPEATED_ARCHITECTURES_DSW',models=rows,
        second_repeat_seed_uses_identical_architecture_and_source_protocol=True,
        formal_repetitions_require_real_16_card_rank_equality_and_full_exposure=True))
    print('S209_REAL_DSW_ARCHITECTURE_BACKWARD_CHECKS_PASS',flush=True)


if __name__=='__main__':main()
