"""Freeze the strongest accepted non-CEM single-front model; never replace CEM assets."""
from nv2_common import *
import argparse
MAIN=ROOT/'main_no_cem'
NAME='SCAFFOLD_FAST_NATIVE_SYN_RANDOM_P20261027_R20261103'
RUN=B12/'stage4/native_scaffold/runs'/NAME/'formal'
def prepare():
 cfg=B12/'configs/native_scaffold_cached'/(NAME+'.json');done=read(RUN/'COMPLETE.json');assert done['main_epoch']==2;accepted=read(B12/'stage4/native_scaffold/ACCEPTANCE.json');row=next(r for g in accepted['groups'] for r in g['rows'] if r['name']==NAME);assert abs(row['TEST']-92.49667812680315)<1e-9
 model=dict(status='FROZEN_NV2_NON_CEM_PRIMARY_MODEL',time=stamp(),name=NAME,seed=20261027,training_seed=20261103,epoch=2,role='NATURAL_TUNE_MAIN',reporting_role='PAPER_MAIN_ELIGIBLE',v1_TEST_PDMS=row['TEST'],library='D_C8_double',CEM=False,config=ref(cfg),weights=ref(RUN/'epoch2/weights.pt'),source_acceptance=ref(B12/'stage4/native_scaffold/ACCEPTANCE.json'),single_current_front=True,training_memory_absent_at_inference=True,query_cache=str(B12/'stage4/p1_materials/merged/query.npy'),body=read(ROOT/'resources/RAW_PROTOCOL.json')['models'][0]['weights'])
 atomic(MAIN/'resources/MODEL.json',model,True);protocol=read(ROOT/'resources/RAW_PROTOCOL.json');protocol['models'][0].update(track='MAIN_DOUBLE',head_weights=model['weights']);atomic(MAIN/'resources/RAW_PROTOCOL.json',protocol,True);print('NON_CEM_PRIMARY_FROZEN',model['name'],model['v1_TEST_PDMS'],flush=True)

def choices(a):
 from nv2_raw_inference import environment
 environment('main_choices');check_code();import torch,numpy as np
 from b11_backends import load
 from b8s2_model_v1 import KEYS,proxy
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;m=read(MAIN/'resources/MODEL.json');assert sha(m['weights']['path'])==m['weights']['sha256'];saved=torch.load(m['weights']['path'],map_location='cpu',weights_only=False);assert saved['config']['drop_memory_at_evaluation'];p,_=load('four',m['seed']);p=p.cuda().eval().requires_grad_(False);p['attention'].load_state_dict(saved['attention']);p['heads'].load_state_dict(saved['bridge']);q=np.load(m['query_cache'],mmap_mode='r');scene=np.load(S8/'cache/native_scene_v1/scene.npy',mmap_mode='r');ego=np.load(S8/'cache/native_scene_v1/ego.npy',mmap_mode='r');meta=read(ROOT/'resources/DATA.json');ids=np.array([sorted(meta['indices'][pop])[0] for pop in ['TEST','TRAIN','TUNE']]) if a.smoke else np.arange(115434);scores=[]
 with torch.inference_mode():
  for st in range(0,len(ids),64):
   ii=ids[st:st+64];h=p['attention'](torch.tensor(np.array(q[ii,1]),device='cuda'),torch.tensor(np.array(scene[ii,:16]),device='cuda'))+torch.tensor(np.array(ego[ii]),device='cuda');scores.append(proxy(torch.stack([p['heads'][k](h).squeeze(-1) for k in KEYS],-1)).cpu().numpy())
 scores=np.concatenate(scores);choice=scores.argmax(1);checks=[]
 for pop in ['TEST','TRAIN','TUNE']:
  expected=np.load(RUN/f'epoch2/evaluation/{pop}/RESULTS.npz');wanted=np.isin(ids,expected['indices']);loc=np.searchsorted(expected['indices'],ids[wanted]);error=float(abs(scores[wanted]-expected['scores'][loc]).max());assert error<.001 and np.array_equal(choice[wanted],expected['choice'][loc]);checks.append(dict(population=pop,exact_choices=True,maximum_score_error=error))
 out=MAIN/'choices'/('smoke' if a.smoke else 'formal');out.mkdir(parents=True,exist_ok=True);path=out/'SCORES.npz'
 with path.open('xb') as f:np.savez(f,indices=ids,scores=scores,choice=choice)
 atomic(out/'COMPLETE.json',dict(status='PASS_NV2_NON_CEM_MODEL_CHOICES',time=stamp(),scenes=len(ids),engineering_only=a.smoke,checks=checks,artifact=ref(path),no_CEM=True),True);print('NON_CEM_CHOICES_PASS',len(ids),checks,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','choices']);p.add_argument('--smoke',action='store_true');a=p.parse_args();prepare() if a.action=='prepare' else choices(a)
