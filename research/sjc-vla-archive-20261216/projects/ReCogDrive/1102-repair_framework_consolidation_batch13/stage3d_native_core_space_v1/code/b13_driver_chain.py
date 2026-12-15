"""Extract the IL action teacher and verify its explicit stochastic chain, no RL weights."""
from b13_common import *
def main():
 environment('IL_driver_chain');check_code();import torch,numpy as np
 from b13_il_model import Model
 from b10_driver_teacher import sample_chain
 model=Model();meta=read(NV/'resources/DATA.json');rows=[]
 for i in sorted(meta['indices']['TRAIN'])[:2]:
  case=dict(meta['rows'][i],population='TRAIN');model.prepare(case);f=model.features;aux=torch.cat([f['history_trajectory'].flatten(),f['status_feature'],f['high_command_one_hot']])[None].cuda()
  for n in range(5):
   with torch.no_grad():states,plan=sample_chain(model.agent.action_head,model.z,aux,case['token'],noise=n);expected=model.predict(None,case['token'],n)
   err=float((plan-expected).abs().max());assert err<2e-4,(i,n,err);rows.append(dict(index=i,noise=n,max_error=err))
 out=RUN/'behavior_teacher';out.mkdir(parents=True,exist_ok=True);p=out/'IL_NATIVE_HEAD.pt';assert not p.exists();tmp=p.with_suffix('.tmp');torch.save(dict(state={k:v.detach().cpu() for k,v in model.agent.action_head.state_dict().items()},config=model.agent.action_head.config,identity=model.identity),tmp);os.link(tmp,p);tmp.unlink();model.verify()
 atomic(out/'COMPLETE.json',dict(status='PASS_B13_IL_NATIVE_DRIVER_CHAIN',time=stamp(),source=ref(IL/'resources/MODEL.json'),weights=ref(p),comparisons=rows,original_G_frozen=True,teacher_steps=5,auxiliary_target_spans=[2,2,1],not_RL=True),True);print('B13_IL_NATIVE_HEAD_READY',rows,flush=True)
if __name__=='__main__':main()
