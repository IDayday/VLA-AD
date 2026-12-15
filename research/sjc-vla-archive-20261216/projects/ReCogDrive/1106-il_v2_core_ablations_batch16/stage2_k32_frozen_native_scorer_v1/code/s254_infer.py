"""Frozen same-course E0, same A3, same 128-scene joint scoring batches."""
from s254_common import *
import argparse,resource

def main(a):
 environment('frozen_F/'+a.scope+'/'+str(a.rank));import numpy as np,torch,math
 from b8s2_model_v1 import native_parts,KEYS
 torch.set_num_threads(1);assert torch.cuda.device_count()==1;torch.cuda.set_device(0)
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 cfg,base,pred,e0=sources();torch.manual_seed(cfg['seed']);start=time.monotonic();cpu=time.process_time()
 out=ROOT/'inference'/a.scope/f'rank{a.rank:02d}';out.mkdir(parents=True,exist_ok=True)
 assert not (out/'COMPLETE.json').exists()
 parts,_=native_parts();saved=torch.load(e0,map_location='cpu',weights_only=False)
 equality={}
 for kind in ['attention','heads']:
  own=parts[kind].state_dict();assert own.keys()==saved[kind].keys()
  equality[kind]=all(torch.equal(own[k],saved[kind][k]) for k in own);assert equality[kind]
  parts[kind].load_state_dict(saved[kind],strict=True)
 parts=parts.cuda().eval().requires_grad_(False)
 assert all(not p.requires_grad for p in parts.parameters())
 def state_sha(module):
  h=hashlib.sha256()
  for k,v in sorted(module.state_dict().items()):h.update(k.encode());h.update(v.detach().cpu().numpy().tobytes())
  return h.hexdigest()
 init=read(Path(cfg['workflow_root'])/'scorers'/cfg['name']/'formal/INITIALIZATION.json')
 frozen={k:state_sha(parts[k]) for k in ['position','ego']};assert frozen==init['frozen_hashes']
 meta=read(W/'1102-navsim_v2_epdms_evaluation/resources/DATA.json')
 cache=np.load(pred['result']['path']);assert np.array_equal(cache['indices'],np.arange(115434))
 with torch.inference_mode():
  trajectories=torch.tensor(cache['trajectories'],device='cuda')
  xq=torch.cat([parts['position'](trajectories[i:i+256].flatten(2)).detach() for i in range(0,len(trajectories),256)])
  del trajectories
  s8=W/'1028-drivor_trajectory_selection_batch8/stage2/cache/native_scene_v1'
  scene=torch.tensor(np.array(np.load(s8/'scene.npy',mmap_mode='r')[:,:16]),device='cuda')
  ego=torch.tensor(np.array(np.load(s8/'ego.npy',mmap_mode='r')),device='cuda')
  outputs=[]
  for pop in ['TUNE'] if a.scope!='formal' else ['TRAIN','TUNE','TEST']:
   ix=np.asarray(meta['indices'][pop]);ix=ix[:128 if a.scope=='DSW' else 2048] if a.scope!='formal' else ix
   ids=[];score_list=[];logit_list=[]
   for batch_id,j in enumerate(range(0,len(ix),128)):
    if batch_id%a.world!=a.rank:continue
    cur=ix[j:j+128];ii=torch.tensor(cur,device='cuda')
    tokens=parts['attention'](xq[ii],scene[ii])+ego[ii]
    logits=torch.stack([parts['heads'][k](tokens).squeeze(-1) for k in KEYS],-1)
    nc,dac,ttc,ep,ddc,hc=torch.nn.functional.logsigmoid(logits).unbind(-1)
    weighted=torch.logsumexp(torch.stack([ttc+math.log(14.),ep+math.log(15.),hc+math.log(2.)],-1),-1)-math.log(31.)
    score=10*nc+13*dac+6*ddc+weighted
    ids.append(cur);score_list.append(score.cpu().numpy());logit_list.append(logits.cpu().numpy())
   idx=np.concatenate(ids);scores=np.concatenate(score_list);logits=np.concatenate(logit_list);choice=scores.argmax(1)
   if pop=='TUNE':
    old=np.load(Path(cfg['workflow_root'])/'scorers'/cfg['name']/'formal/epoch0/evaluation/TUNE/RESULTS.npz')
    lookup={int(v):j for j,v in enumerate(old['indices'])};rows=np.array([lookup[int(v)] for v in idx])
    errors=dict(max_score_error=float(abs(scores-old['scores'][rows]).max()),max_logit_error=float(abs(logits-old['component_logits'][rows]).max()),different_choices=int(np.count_nonzero(choice!=old['choice'][rows])))
    assert errors['different_choices']==0 and errors['max_score_error']<1e-5 and errors['max_logit_error']<1e-5,errors
   else:errors=None
   result=npz(out/(pop+'.npz'),indices=idx,scores=scores,component_logits=logits,choice=choice)
   outputs.append(dict(population=pop,scenes=len(idx),result=result,TUNE_replay=errors))
 assert frozen=={k:state_sha(parts[k]) for k in frozen}
 d=dict(status='PASS_FROZEN_E0_INFERENCE_RANK',time=stamp(),scope=a.scope,rank=a.rank,world=a.world,
   outputs=outputs,unchanged_native_E0=equality,position_ego_hashes=frozen,weights=ref(e0),A=base['auxiliary'],
   training_updates=0,new_training_GPU_hours=0,physical_device=os.getenv('S254_PHYSICAL_DEVICE','DSW'),
   wall_seconds=time.monotonic()-start,CPU_seconds=time.process_time()-cpu,device=torch.cuda.get_device_name(0),
   peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30,
   peak_RSS_GiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2)
 atomic(out/'COMPLETE.json',d)
 print(json.dumps({k:d[k] for k in ['status','scope','rank','wall_seconds','training_updates']}),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--scope',choices=['DSW','real16','formal'],required=True);p.add_argument('--rank',type=int,default=0);p.add_argument('--world',type=int,default=1);main(p.parse_args())
