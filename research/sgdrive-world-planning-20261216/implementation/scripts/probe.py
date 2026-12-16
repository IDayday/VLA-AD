from run import *
dest=D/'output/paired'
from safetensors import safe_open
def goalhead():
 from internvl.model.internvl_chat.modeling_internvl_chat_wm import GoalPointHead
 g=GoalPointHead(language_hidden_dim=1536)
 with safe_open(str(D/'weights/stage1/model.safetensors'),framework='pt') as f:
  g.load_state_dict({k[len('_gp_head.'):]:f.get_tensor(k) for k in f.keys() if k.startswith('_gp_head.')},strict=True)
 return g.eval().cuda()
def donors(d,idx):
 status=d['status_feature'];cmd=status[:,:4]
 dist=torch.cdist(status[:,4:6],status[:,4:6])
 same=(cmd[:,None]==cmd).all(-1)
 st=torch.tensor(idx,device='cuda')<450
 dist.masked_fill_(~same|(st[:,None]!=st),torch.inf);dist.fill_diagonal_(torch.inf)
 value,j=dist.min(1)
 return j,value
def draw(a,d,n,state):
 torch.cuda.set_rng_state(state)
 return predict(a,d,n).clone()
@torch.inference_mode()
def main():
 rank=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(rank);torch.manual_seed(42)
 Agent,_=classes();plans={s:model(Agent,s) for s in ['il','rl']}
 g=goalhead();dest.mkdir(exist_ok=True,parents=True)
 rows=data()
 gen=torch.Generator(device='cuda').manual_seed(42)
 init=torch.stack([torch.randn((5912,8,3),generator=gen,device='cuda') for _ in range(16)],1)
 torch.cuda.set_rng_state(gen.get_state())
 for start in range(rank*64,5912,512):
  idx=list(range(start,min(start+64,5912)));B=len(idx)
  for ii in idx[::8]:
   for attempt in range(90):
    if (cache/f"{ii:05}.pt").exists():break
    time.sleep(1)
  bs=[torch.load(cache/f'{i:05}.pt',weights_only=True) for i in idx[::8]]
  assert sum((b['idx'] for b in bs),[])==idx
  d={k:torch.cat([b['features'][k] for b in bs]).cuda().float() for k in bs[0]['features']}
  goal=g(d['gp_hidden_state']).squeeze(1)
  j,value=donors(d,idx)
  out={'tokens':np.array([rows[i]['token'] for i in idx]),'goal':goal,'donor':j+start,'speed_gap':value,'status':d['status_feature']}
  keys=[k for k in d if 'hidden_state' in k]
  groups={'replay':[], 'gp':['gp_hidden_state'],'one':['occ_hidden_state'],'occ':['occ_hidden_state'],'agents':['agent_hidden_state'],'future':[k for k in keys if k.startswith('dream')],'world':keys,'history':['history_trajectory']}
  # Disjoint, reproducible streams per batch, common across both policies and all interventions.
  local=torch.Generator(device='cuda').manual_seed(42);local.set_offset(10000000*(1+start//64))
  state=local.get_state()
  for s,a in plans.items():
   bank=[]
   torch.cuda.set_rng_state(state)
   for t in range(16):
    bank.append(predict(a,d,init[idx,t]).clone())
   p=torch.stack(bank,1);assert torch.isfinite(p).all() and torch.isfinite(goal).all()
   out[s+'_bank']=p
   xy=p[...,:2]
   cost=torch.linalg.vector_norm(xy[:,:,None]-xy[:,None],dim=-1).mean((-1,-2))
   end=torch.linalg.vector_norm(xy[:,:,-1]-goal[:,None],dim=-1)
   out[s+'_medoid']=cost.argmin(1);out[s+'_target']=end.argmin(1)
   for label,ks in groups.items():
    x={**d,**{k:d[k][j] for k in ks}}
    if label=='one':
     k=ks[0];x[k]=d[k].clone();ix=torch.arange(B,device='cuda');col=(ix+start)*137%625
     x[k][ix,col]=d[k][j,col]
    y=draw(a,x,init[idx,0],state)
    if label=='replay':assert torch.equal(y,p[:,0]),(y-p[:,0]).abs().max()
    out[s+'_'+label]=y
  np.savez(dest/f'{start:05}.npz',**{k:(v.cpu().numpy() if torch.is_tensor(v) else v) for k,v in out.items()})
  print('paired',rank,start,flush=True)
def combine():
 ps=[dict(np.load(dest/f'{i:05}.npz')) for i in range(0,5912,64)]
 r={k:np.concatenate([v[k] for v in ps]) for k in ps[0]}
 assert r['tokens'].tolist()==[x['token'] for x in data()]
 np.savez(dest/'all.npz',**r)
 for s in ['il','rl']:
  for label in ['single','medoid','target']:
   ix=0 if label=='single' else r[s+'_'+label]
   p=r[s+'_bank'][np.arange(5912),ix]
   root=D/'output'/(s+'_'+label);root.mkdir(exist_ok=True)
   np.savez(root/'predictions.npz',tokens=r['tokens'],poses=p)
if __name__=='__main__':
 if 'merge' in sys.argv:combine()
 else:main()
