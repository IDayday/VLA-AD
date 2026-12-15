"""PDMS-aligned reward with original DiffGRPO objective, for critical-data posttraining."""
from b13_common import *
from b13_native_core import Learner as OriginalLearner
BASE=ROOT/'stage5_synthetic_rl/posttrain_critical_v1'

def reward_group(job):
 import numpy as np
 if job['row']['domain']=='SYNTHETIC':
  from b13_syn_critical_screen import score,FIELDS
  values=score(dict(row=job['row'],plans=job['trajectories']));return [{k:float(v) for k,v in zip(FIELDS,row)} for row in values]
 from b13_strength_collect import score
 row=job['row'];path=row['metric_cache'];old='/mnt/sjc_workspace/ReCogDrive/'
 if path.startswith(old):path=str(W/path[len(old):])
 out=score(dict(token=row['token'],metric_cache=path,metric_sha256=sha(path),scoring=read(B1/'configs/repair_final_baseline.json')['scoring'],records=[dict(arm='PDMS_aligned_GRPO',seed_index=0,trajectory=np.asarray(p).tolist()) for p in job['trajectories']]))
 return [r['score'] for r in out]

class Learner(OriginalLearner):
 def __init__(self,pool):super().__init__(pool,reward_function=reward_group)

def smoke():
 environment('PDMS_aligned_posttrain_DSW');check_code();import torch,numpy as np,concurrent.futures,multiprocessing
 from b13_native_core import load_batch
 from b13_rl_long import score_init
 from model.utils.lr_scheduler import WarmupCosLR
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.manual_seed(0);rows=read(ROOT/'stage5_synthetic_rl/native_recipe/DATA.json')['rows'];sample=[rows[0],next(r for r in rows if r['domain']=='SYNTHETIC')]
 with concurrent.futures.ProcessPoolExecutor(1,mp_context=multiprocessing.get_context('spawn'),initializer=score_init) as scorer:
  model=Learner(scorer);h,aux=load_batch(sample);params=[p for p in model.head.parameters() if p.requires_grad];optimizer=torch.optim.AdamW(params,lr=1e-5,weight_decay=1e-4,betas=(.9,.95));scheduler=WarmupCosLR(optimizer,min_lr=1e-6,lr=1e-5,warmup_epochs=0,epochs=3);before=model.head.feature_encoder.weight.detach().clone();scaler=torch.cuda.amp.GradScaler();optimizer.zero_grad(set_to_none=True)
  with torch.cuda.amp.autocast(dtype=torch.float16):loss,details=model.loss(h.cuda(),aux.cuda(),sample)
  assert torch.isfinite(loss);scaler.scale(loss).backward();scaler.unscale_(optimizer);gradient=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True);pgrad=float(model.head.feature_encoder.weight.grad.norm());assert pgrad>0;scaler.step(optimizer);scaler.update();change=float((before-model.head.feature_encoder.weight).abs().max());assert change>0;model.verify();rates=[optimizer.param_groups[0]['lr']]
  for _ in range(3):scheduler.step();rates.append(optimizer.param_groups[0]['lr'])
  assert abs(rates[-1]-1e-6)<1e-15;atomic(BASE/'engineering/CORE_DSW_GATE.json',dict(status='PASS_B13_PDMS_ALIGNED_POSTTRAIN_CORE_DSW',time=stamp(),loss=float(loss),gradient=float(gradient),projector_gradient=pgrad,projector_maximum_update=change,reference_and_eta_unchanged=True,learning_rates=rates,real_reward='official5:5:2',synthetic_reward='observed4s5:5:2',reward_details=details,not_cancelled_strict_native_recipe=True),True);print('PDMS_ALIGNED_POSTTRAIN_DSW_PASS',float(loss),pgrad,change,flush=True)

if __name__=='__main__':smoke()
