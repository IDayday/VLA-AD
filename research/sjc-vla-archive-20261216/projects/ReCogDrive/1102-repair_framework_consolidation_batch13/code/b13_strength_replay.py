from b13_common import *
def main():
 environment('strength_source_replay');check_code();import torch,numpy as np
 from b13_v1_core import Data,B8,S8
 from b10_driver_teacher import sample_chain,load_head
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;data=Data();head=load_head().requires_grad_(False);cases=read(S8/'manifests/CASES.json')['cases'];checks=[]
 for factor,library in [(1.,'D_C8_original'),(2.,'D_C8_double')]:
  known=np.load(B8/f'cache/candidates/{library}/TRAJECTORIES.npy',mmap_mode='r')
  for i in data.ids[:2]:
   e={k:v.cuda() for k,v in data.batch([int(i)]).items()}
   for k in [0,1,8]:
    for n in range(5):
     with torch.no_grad():state,plan=sample_chain(head,e['z']+e['mask'].float()[...,None]*e['delta'][:,k,None]*factor,e['aux'],cases[int(i)]['token'],noise=n)
     error=float(np.max(np.abs(plan.cpu().numpy()-known[i,k,n])));assert error<2e-4,(factor,i,k,n,error);checks.append(dict(factor=factor,index=int(i),candidate=k,noise=n,max_error=error))
 atomic(ROOT/'stage2_strength/NATIVE_SCALING_REPLAY_GATE.json',dict(status='PASS_B13_ORIGINAL_AND_DOUBLE_NATIVE_SCALING_REPLAY',time=stamp(),checks=checks,all_five_noises=True,original_program_and_cap_scaling_equivalent_to_actual_delta_scaling=True),True);print('B13_NATIVE_STRENGTH_SCALING_PASS',max(r['max_error'] for r in checks),flush=True)
if __name__=='__main__':main()
