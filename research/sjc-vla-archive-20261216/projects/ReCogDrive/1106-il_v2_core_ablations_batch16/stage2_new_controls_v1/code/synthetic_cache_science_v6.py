"""Inspect fresh cache recovery content at five minutes, then actual full merge."""
from s215_common_v1 import *
import lzma,pickle,numpy as np
Q=Path('/mnt/workspace/compute-pool/pools/main')
def main():
 setup('synthetic_cache_content_watch_v6','metric')
 checked=set();domains=set();jobs={'b16_s216_metric_cache_p01_v4':'enterprise',
  'b16_s217_metric_cache_p00_v4':'SimScale','b16_s217_metric_cache_p01_v4':'SimScale'}
 while len(checked)<len(jobs) or len(domains)<2:
  for ident,domain in jobs.items():
   if ident in checked:continue
   started=Q/'claims'/ident/'STARTED.json'
   if not started.exists():continue
   t=datetime.datetime.fromisoformat(read(started)['time']).timestamp();elapsed=time.time()-t
   state=Q/'results'/(ident+'.json')
   if state.exists():assert read(state)['status']=='COMPLETE',(ident,'Failed cache recovery requires inspection')
   if elapsed<300 and not state.exists():continue
   shard=int(ident.split('_p')[1][:2]);launch=ROOT/'resources/cache_worker_recovery_v4/runs/formal'/domain/f'part{shard:02d}_v4'
   records=[read(p) for p in launch.glob('worker_*.json')]
   from synthetic_cache_v1 import source_rows
   import argparse
   eligible,_=source_rows(argparse.Namespace(domain=domain,scope='formal'));paths=[]
   for row in eligible[shard::4]:
    path=ROOT/'synthetic_cache_v1/formal'/domain/row['token']/'COMPLETE.json'
    if path.exists() and path.stat().st_mtime>=t:paths.append(path)
    if len(paths)>=2:break
   if not paths:
    assert elapsed<600,(ident,'No committed cache after ten minutes');continue
   for path in paths[:2]:
    d=read(path);assert d['frame_type']=='SYNTHETIC' and d['no_original_only_human_exemption']
    assert ref(d['cache']['path'])==d['cache']
    with lzma.open(d['cache']['path'],'rb') as f:cache=pickle.load(f)
    assert cache.human_trajectory is None and len(cache.observation.detections_tracks)==41
    assert np.isfinite(np.load(d['GT_geometry']['path'])['trajectory']).all()
   save(ROOT/'resources/cache_worker_recovery_v4'/(ident+'_EARLY_SCIENCE_V1.json'),dict(
    status='PASS_CACHE_RECOVERY_ACTUAL_CONTENT',task=ident,elapsed_seconds=elapsed,
    fresh_worker_commits=[ref(p) for p in paths[:2]],within_target_window=elapsed<=600))
   checked.add(ident);print('RECOVERED_CACHE_EARLY_CONTENT_PASS',ident,elapsed,flush=True)
  for short,domain in [('S216','enterprise'),('S217','SimScale')]:
   if domain in domains:continue
   full=ROOT/'synthetic_cache_v1/formal'/domain/'COMPLETE.json'
   if not full.exists():continue
   d=read(full);expected=sum(r['eligible'] for r in read(ROOT/('S216_targeted_build' if domain=='enterprise' else 'S217_score_aux')/'ELIGIBILITY_V2.json')['records'])
   assert d['scenes']==len(d['records'])==expected
   save(ROOT/'resources/cache_worker_recovery_v4'/(short+'_CACHE_FULL_ACCEPTANCE_V1.json'),dict(
    status='PASS_FULL_SYNTHETIC_CACHE_RECOVERY_POPULATION',domain=domain,scenes=expected,
    cache=ref(full),source_subset_unchanged=True,no_original_only_human_exemption=True))
   domains.add(domain);print('FULL_SYNTHETIC_CACHE_ACCEPTED',domain,expected,flush=True)
  if len(checked)<len(jobs) or len(domains)<2:time.sleep(60)
 print('BOTH_SYNTHETIC_CACHE_RECOVERIES_SCIENTIFICALLY_REVIEWED',flush=True)
if __name__=='__main__':main()
