"""Isolated two-case optimizer engineering check, never a final selected-Base result."""
from b13_common import *

def main():
 environment('mixed_pair_optimizer_DSW');import numpy as np,torch,types
 import b13_mixed_base as base_module
 import b13_mixed_pairs as pairs
 from b13_mixed_feedback import score
 from b13_native_inputs import synthetic_folder
 from b13_syn_rl_input import metric
 from b10_driver_teacher import sample_chain
 source=ROOT/'stage6_repair_after_synthetic_rl/mixed_v1/engineering/projector_DSW_v1';root=ROOT/'stage6_repair_after_synthetic_rl/mixed_v1/engineering/pair_optimizer_DSW_v1';base_module.BASE=pairs.BASE=root;read_source=read(source/'input_cache/DSW/workers/000/chunk0000/COMPLETE.json');small=np.load(read_source['small']['path']);rows=read(source/'DATA.json')['rows'];size=max(r['global_index'] for r in rows)+1;mapping=np.full((size,2),-1,np.int64);shard=root/'engineering_inputs';shard.mkdir(parents=True,exist_ok=True);(shard/'z.npy').symlink_to(read_source['z_path'])
 for name in ['mask','aux']:np.save(shard/(name+'.npy'),small[name])
 for offset,i in enumerate(small['indices']):mapping[i]=[0,offset]
 np.save(root/'MAPPING.npy',mapping);atomic(root/'input_cache/COMPLETE.json',dict(mapping=str(root/'MAPPING.npy'),shards=[str(shard)],engineering_only=True,source=ref(source/'base/COMPLETE.json')),True);atomic(root/'base/COMPLETE.json',dict(weights=read(source/'base/COMPLETE.json')['weights'],engineering_only=True,source=ref(source/'base/COMPLETE.json')),True);model=base_module.head();plans=np.lib.format.open_memmap(root/'BASE_PLANS.npy',mode='w+',dtype=np.float32,shape=(size,5,8,3));cases=[];torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
 for j,row in enumerate(rows):
  case=dict(row)
  if case['domain']=='SYNTHETIC':case['token']=read(synthetic_folder(case)/'COMPLETE.json')['identity']['token'];case['metric_cache']=metric(case)
  old='/mnt/sjc_workspace/ReCogDrive/'
  if case['metric_cache'].startswith(old):case['metric_cache']=str(W/case['metric_cache'][len(old):])
  z=torch.tensor(np.load(read_source['z_path'])[j:j+1],device='cuda');aux=torch.tensor(small['aux'][j:j+1],device='cuda')
  with torch.no_grad():plan=sample_chain(model,z,aux,case['token'],noise=0)[1].cpu().numpy()
  plans[case['global_index'],0]=plan;feedback=score(dict(row=case,token=case['token'],metric_cache=case['metric_cache'],metric_sha256=sha(case['metric_cache']),scoring=read(B1/'configs/repair_final_baseline.json')['scoring'],records=[dict(arm='Base',seed_index=0,trajectory=plan.tolist())]));case['baseline_PDMS_S0']=feedback[0]['score']['score']*100;cases.append(case)
 plans.flush();del model;torch.cuda.empty_cache();atomic(root/'base/behavior/COMPLETE.json',dict(trajectory_path=str(root/'BASE_PLANS.npy'),engineering_only=True),True);atomic(root/'pairs/CASES.json',dict(cases=cases,caps=[.005,.02,.1],engineering_only=True,normal_or_failed_examples_valid_for_engineering_only=True),True);pairs.worker(types.SimpleNamespace(scope='DSW',rank=0,world=1));pairs.audit(types.SimpleNamespace(scope='DSW'));receipt=read(root/'pairs/DSW_ACCEPTANCE.json');assert receipt['scenes']==2 and all(receipt['domain_counts'][k]['attempted']==1 for k in ['REAL_REPLAY','SYNTHETIC']);atomic(root.parent.parent/'PAIR_OPTIMIZER_DSW_GATE.json',dict(status='PASS_B13_MIXED_REAL_SYN_OPTIMIZER_DSW',time=stamp(),source=ref(root/'pairs/DSW_ACCEPTANCE.json'),same_own_updated_G_and_projector_for_both_domains=True,three_caps_four_engineering_steps=True,not_final_Base=True,not_a_qualified_failure_count=True),True);print('MIXED_REAL_SYN_OPTIMIZER_DSW_PASS',flush=True)

if __name__=='__main__':main()
