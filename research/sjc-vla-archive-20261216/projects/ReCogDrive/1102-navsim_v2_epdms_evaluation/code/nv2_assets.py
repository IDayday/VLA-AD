from nv2_common import *
import argparse,collections

NAME='COMPOSEDMATCH_COMPOSED_STATEPROTO_CEM_K8_MEDOID_REAL_S20261027'
RUN=B12/'stage2/state_prototypes/matched/runs'/NAME/'formal'
LIB='COMPOSED_STATEPROTO_CEM_K8_MEDOID'
def prepare():
 setup('prepare');import numpy as np,yaml
 meta=read(S8/'manifests/DATA.json');rows=read(B8/'manifests/ORDINARY.json')['rows'];assert len(rows)==115434
 model=dict(status='FROZEN_NV2_CURRENT_BEST_SINGLE_FRONT',time=stamp(),name=NAME,seed=20261027,epoch=4,role='PREDECLARED_LAST_NOT_NATURAL_TUNE_MAIN',v1_TEST_PDMS=92.51542158599406,natural_main_epoch=3,natural_main_TEST_PDMS=92.49535196845602,weights=ref(RUN/'epoch4/weights.pt'),library=LIB,library_config=ref(B12/'configs/prototype_composition'/(LIB+'.json')),acceptance=ref(B12/'stage2/state_prototypes/matched/ACCEPTANCE.json'),single_current_front=True,noise_indices=list(range(5)),frozen_before_ePDMS=True)
 atomic(ROOT/'resources/MODEL.json',model,True)
 atomic(ROOT/'resources/DATA.json',dict(indices=meta['indices'],sessions=meta['sessions'],rows=rows),True)
 for pop in ['TEST','TRAIN','TUNE']:
  ids=np.sort(meta['indices'][pop]);groups=collections.defaultdict(list)
  for i in ids:
   row=dict(rows[int(i)],index=int(i),population=pop,prototype_rank=int(np.searchsorted(ids,i)%({'TEST':96,'TRAIN':96,'TUNE':80}[pop])),prototype_scope={'TEST':'test_v1','TRAIN':'train_v1','TUNE':'formal'}[pop]);groups[row['raw_path']].append(row)
  jobs=[dict(log=log,rows=rr) for log,rr in sorted(groups.items())];atomic(ROOT/'resources'/f'{pop}_LOGS.json',dict(population=pop,scenes=len(ids),jobs=jobs),True)
 official=yaml.safe_load((V2/'navsim/planning/script/config/common/train_test_split/scene_filter/navtest.yaml').read_text());assert set(official['tokens'])=={rows[i]['token'] for i in meta['indices']['TEST']}
 atomic(ROOT/'resources/SOURCE.json',dict(status='PINNED_OFFICIAL_NAVSIM_V2_2',time=stamp(),git_commit=subprocess.check_output(['git','-C',str(V2),'rev-parse','HEAD'],text=True).strip(),git_tag='v2.2',repository='https://github.com/autonomousvision/navsim',files={str(p.relative_to(V2)):sha(p) for p in V2.rglob('*') if p.is_file() and '.git' not in p.parts},TEST_matches_official_tokens_exactly=True,official_metric_cfg=ref(V2/'navsim/planning/script/config/pdm_scoring/scorer/pdm_scorer.yaml')),True)
 print('ASSETS_FROZEN',model['name'],{k:len(v) for k,v in meta['indices'].items()},flush=True)

def choices(a):
 setup('choices');check_code()
 # This process intentionally uses the old model namespace, never the new metric namespace.
 sys.path[:0]=[str(W/'1101-repair_selection_integration_batch11/frozen_code/r099'),str(W/'1031-latent_selection_bottleneck_batch10/frozen_code/r048'),str(S8/'frozen_code/r022'),'/mnt/yehr_workspace/DrivoR','/mnt/yehr_workspace/DrivoR/nuplan-devkit']
 import torch,numpy as np
 from b11_backends import load
 from b8s2_model_v1 import KEYS,proxy
 torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 m=read(ROOT/'resources/MODEL.json');assert sha(m['weights']['path'])==m['weights']['sha256'];p,_=load('four',m['seed']);p=p.cuda().eval().requires_grad_(False);w=torch.load(m['weights']['path'],map_location='cpu',weights_only=False);p['attention'].load_state_dict(w['attention']);p['heads'].load_state_dict(w['bridge']);src=B12/'stage2/state_prototypes/matched/cache';lib=read(src/'COMPLETE.json')['libraries'].index(LIB);q=np.load(src/'query.npy',mmap_mode='r');truth=np.load(src/'truth.npy',mmap_mode='r');sc=np.load(S8/'cache/native_scene_v1/scene.npy',mmap_mode='r');ego=np.load(S8/'cache/native_scene_v1/ego.npy',mmap_mode='r');meta=read(ROOT/'resources/DATA.json');ids=np.array([meta['indices']['TEST'][0],meta['indices']['TRAIN'][0],meta['indices']['TUNE'][0]]) if a.smoke else np.arange(115434);scores=[]
 with torch.inference_mode():
  for st in range(0,len(ids),64):
   ii=ids[st:st+64];qq=torch.tensor(np.array(q[ii,1,lib]),device='cuda');ss=torch.tensor(np.array(sc[ii,:16]),device='cuda');ee=torch.tensor(np.array(ego[ii]),device='cuda');h=p['attention'](qq,ss)+ee;l=torch.stack([p['heads'][k](h).squeeze(-1) for k in KEYS],-1);scores.append(proxy(l).cpu().numpy())
 scores=np.concatenate(scores);ch=scores.argmax(1);checks=[]
 for pop in ['TEST','TUNE']:
  old=np.load(RUN/f'epoch4/evaluation/{pop}/RESULTS.npz');wanted=np.isin(ids,old['indices']);loc=np.searchsorted(old['indices'],ids[wanted]);err=float(abs(scores[wanted]-old['scores'][loc]).max());assert err<.001 and np.array_equal(ch[wanted],old['choice'][loc]);checks.append(dict(population=pop,exact_choices=True,maximum_score_error=err))
 out=ROOT/'choices'/('smoke' if a.smoke else 'formal');out.mkdir(parents=True,exist_ok=True)
 with (out/'SCORES.npz').open('xb') as f:np.savez(f,indices=ids,scores=scores,choice=ch,v1_PDMS=truth[ids,lib,ch])
 atomic(out/'COMPLETE.json',dict(status='PASS_NV2_FROZEN_MODEL_CHOICES',time=stamp(),engineering_only=a.smoke,scenes=len(ids),checks=checks,source=m['weights'],artifact=ref(out/'SCORES.npz')),True);print('FROZEN_CHOICES_READY',len(ids),flush=True)

def tracks(row,choice):
 import numpy as np
 i=row['index'];old=np.load(B8/'cache/candidates/D_C8_double/TRAJECTORIES.npy',mmap_mode='r');base=np.array(old[i,0]);c=read(ROOT/'resources/MODEL.json');cfg=read(c['library_config']['path']);kept=[0,*cfg['old_slots']]
 if choice<len(kept):return base,np.array(old[i,kept[choice]])
 selected=read(B12/'stage2/state_prototypes/COMPOSITION_SELECTION.json')['selected_full_TUNE'];configs=[read(r['config']['path']) for r in selected];j=[c['name'] for c in configs].index(LIB);offset=sum(len(c['new_vectors']) for c in configs[:j]);source=B12/f'stage2/state_prototypes/composed_tune/{row["prototype_scope"]}/rank{row["prototype_rank"]:03d}/case{i:06d}.npz'
 z=np.load(source);u=int(z['vector_to_unique'][offset+choice-len(kept)]);unknown=np.flatnonzero(z['unknown_unique_indices']==u)
 if len(unknown):return base,np.array(z['unknown_trajectories'][unknown[0]])
 delta=np.load(W/'1027-route_information_diagnosis_batch7/stage3/cache/states_v1/DELTAS384.npy',mmap_mode='r')[i];known=np.r_[delta,2*delta[1:]];matches=np.flatnonzero(np.all(known==z['unique_vectors'][u],axis=1));assert len(matches);v=int(matches[0]);bank='original' if v<9 else 'double';expert=v if v<9 else v-8;return base,np.array(np.load(B8/f'cache/candidates/D_C8_{bank}/TRAJECTORIES.npy',mmap_mode='r')[i,expert])

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','choices']);p.add_argument('--smoke',action='store_true');a=p.parse_args();prepare() if a.action=='prepare' else choices(a)
