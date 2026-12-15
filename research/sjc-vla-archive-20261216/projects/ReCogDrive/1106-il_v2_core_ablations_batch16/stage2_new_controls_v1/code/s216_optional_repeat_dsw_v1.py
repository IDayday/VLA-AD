"""Actual DSW single-card backward checks; conditional formal training remains closed."""
from s215_common_v1 import *
import fcntl,gc,socket
if __name__=='__main__':
 sys.path.insert(0,str(B16/'frozen/train_v1'))
 import b13_common
 b13_common.environment('S216_optional_DSW')
 import torch
 from b13_v1_core import Data,make_model
 assert socket.gethostname().startswith('dsw-') and torch.cuda.device_count()==1
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 prepared=read(ROOT/'S216_targeted_build/optional_repeats/PREPARATION_V1.json');rows=[]
 with (B16/'stage2_paper_supplement_v1/runtime/DSW_SINGLE_GPU.lock').open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  for entry in prepared['models']:
   cfg=read(entry['config']['path']);torch.manual_seed(cfg['seed']);data=Data(cfg);model=make_model(cfg).cuda().eval()
   frozen=model.frozen_hash();batch={k:v.cuda() for k,v in data.batch([int(data.ids[0])]).items()}
   output=model(batch);loss=16*(output['endpoints'][:,:,-1]-batch['target']).square().mean();loss.backward()
   grad=torch.nn.utils.clip_grad_norm_([p for p in model.bridge.parameters() if p.requires_grad],1.,error_if_nonfinite=True)
   assert float(grad)>0 and torch.isfinite(loss) and model.frozen_hash()==frozen
   assert output['trajectory'].shape==(1,33,8,3) and model.calls==3
   rows.append(dict(config=entry['config'],seed=cfg['seed'],loss=float(loss),gradient=float(grad),
    calls=3,candidates=33,frozen_original_modules_unchanged=True))
   del model,data,batch,output,loss;gc.collect();torch.cuda.empty_cache()
 save(ROOT/'S216_targeted_build/optional_repeats/DSW_ACCEPTANCE_V1.json',dict(
  status='PASS_DSW_ACTUAL_NEW_LIBRARY_TWO_CONDITIONAL_SEEDS_BACKWARD',models=rows,
  one_physical_DSW_GPU_only=True,no_DLC_single_card_job=True,formal_not_yet_opened=True,
  actual_16_rank_equality_and_full_formal_exposure_still_required=True))
 print('OPTIONAL_CONDITIONAL_REPEATS_DSW_ACTUAL_BACKWARD_PASS',flush=True)
