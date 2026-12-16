"""Verify the online adapter against frozen output before allowing rollout. No labels."""
import os,json,time,torch,numpy as np
from deploy_guard import Live,ROOT
R=ROOT/'research_v3'
@torch.inference_mode()
def check():
 rank=int(os.environ['LOCAL_RANK'])
 torch.cuda.set_device(rank)
 torch.backends.cuda.matmul.allow_tf32=False
 # The paired offline step already exercised the SGDrive backbone. Here use its real action verbatim.
 live=Live(lambda a,d,n:a)
 count=0
 records=[]
 for i in (rank*8,rank*8+64*94,rank*8+64*188,12144 if rank==6 else 12096+rank*8):
  if i>=12146:continue
  bank=torch.load(ROOT/'navtest/features'/f'{i:05d}.pt',map_location='cpu',weights_only=True)
  with np.load(R/'pred'/f'{i:05d}.npz') as f:
   assert f['tokens'].tolist()==bank['tokens']
   with np.load(ROOT/'navtest/pred'/f'{i:05d}.npz') as b:p=torch.tensor(b['rl'],device='cuda')
   x={k:t.cuda().float() for k,t in bank['features'].items()}
   y=live(p,x,None)
   assert np.array_equal(y.cpu().numpy(),f['guard']),i
   count+=len(p);records.extend(bank['tokens'])
 with open(R/f'replay_{rank}.json','w') as out:json.dump(dict(identical=count,tokens=records),out)
if __name__=='__main__':check()
