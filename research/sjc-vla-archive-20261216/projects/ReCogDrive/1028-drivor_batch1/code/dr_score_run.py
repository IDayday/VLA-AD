from dr_common import *
import argparse,multiprocessing as mp,concurrent.futures
def main(a):
 setup('score_run/'+a.name+'/'+a.population+'/'+str(a.shard),1,True);os.environ['CUDA_VISIBLE_DEVICES']=''
 import numpy as np
 from dr_score_v2 import init,score_case
 r=read(ROOT/'runs'/a.name/'COMPLETE.json');assert r['status']=='PASS_DR1_COMPLETE_INFERENCE';ids=np.load(r['arrays']['INDICES']['path']);plans=np.load(r['arrays']['PLANS']['path'],mmap_mode='r');d=read(B7/'manifests/DATA_V1.json');look={int(i):j for j,i in enumerate(ids)}
 allowed=set(d['indices']['TEST'] if a.population=='TEST' else d['indices']['TRAIN']+d['indices']['TUNE'] if a.population=='FULL_TRAIN' else ids.tolist());selected=[int(i) for i in ids if i in allowed][a.shard::a.shards]
 rows=read(B8/'manifests/ORDINARY.json')['rows'];out=ROOT/'scores'/a.name/a.population/f'{a.shard:02d}';out.mkdir(parents=True,exist_ok=True);tic=time.monotonic();refs=[];exact=[];processed=0;init()
 # Warm CPU-only imports before forking; no GPU context exists in this process.
 warm=None
 if selected:warm=score_case((selected[0],plans[look[selected[0]]],rows[selected[0]],True))
 workers=min(a.workers,max(1,len(os.sched_getaffinity(0))-2))
 with concurrent.futures.ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('fork'),initializer=init) as pool:
  for start in range(0,len(selected),256):
   ii=selected[start:start+256];tasks=[(i,plans[look[i]],rows[i],i in selected[:2]) for i in ii if warm is None or i!=warm['index']];values=list(pool.map(score_case,tasks,chunksize=1))
   if warm is not None and warm['index'] in ii:values.append(warm)
   values.sort(key=lambda x:x['index']);ix=np.array([v['index'] for v in values]);assert sorted(ix.tolist())==sorted(ii)
   f=save_npz(out/'chunks'/f'{start//256:05d}.npz',indices=ix,components=np.stack([v['components'] for v in values]));refs.append(f);exact.extend(dict(index=v['index'],error=v['exact_error']) for v in values if v['exact']);processed+=len(values)
   atomic(out/'LIVE.json',dict(status='SCORING_ALL64_NATIVE_PDM',time=stamp(),scenes=processed,total=len(selected),seconds=time.monotonic()-tic,workers=workers,scene_per_second=processed/max(1,time.monotonic()-tic)))
 atomic(out/'COMPLETE.json',dict(status='PASS_DR1_ALL64_SCORING',time=stamp(),scenes=processed,population=a.population,shard=a.shard,shards=a.shards,chunks=refs,exact_checks=exact,seconds=time.monotonic()-tic,workers=workers,scorer_source=ref(DR/'navsim/planning/simulation/planner/pdm_planner/scoring/pdm_scorer.py'),adapter_source=ref(ROOT/'code/dr_score_v2.py'),pairwise_PDM_progress_normalization=True),True)
 print('SCORE_PASS',a.population,a.shard,processed,time.monotonic()-tic,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--name',required=True);p.add_argument('--population',choices=['TEST','FULL_TRAIN','SMOKE'],required=True);p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=1);p.add_argument('--workers',type=int,default=64);main(p.parse_args())
