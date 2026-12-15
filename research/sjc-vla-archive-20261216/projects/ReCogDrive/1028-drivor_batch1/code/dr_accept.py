from dr_common import *
def main():
 setup('accept',2);import numpy as np
 a=read(ROOT/'analysis/COMPLETE.json');d=read(B7/'manifests/DATA_V1.json');r=read(ROOT/'runs/FORMAL/COMPLETE.json');assert r['scenes']==d['scenes'] and r['world']==64
 scores=np.load(a['truth']['path'],mmap_mode='r')[...,0]*100;selected=np.load(r['arrays']['SELECTED']['path']);q=np.load(r['arrays']['PROXY']['path'],mmap_mode='r');assert np.array_equal(selected,q.argmax(-1));rows=[]
 for pop,v in a['populations'].items():
  ids=np.array(d['indices']['TRAIN']+d['indices']['TUNE'] if pop=='FULL_TRAIN' else d['indices'][pop]);s=scores[ids];real=float(s[np.arange(len(ids)),selected[ids]].mean());oracle=float(s.max(-1).mean());assert abs(real-v['actual_PDMS'])<1e-10 and abs(oracle-v['oracle_PDMS'])<1e-10
  assert sum(v['actual']['counts'])==len(ids) and sum(v['oracle_first']['counts'])==len(ids) and abs(sum(v['oracle_fractional']['counts'])-len(ids))<1e-7
  assert sum(v['tie_counts'].values())==len(ids);rows.append(dict(population=pop,PDMS=real,oracle=oracle,scenes=len(ids)))
 sm=read(ROOT/'runs/SMOKE16_V2/COMPLETE.json');assert sm['world']==16 and len(sm['checks'])>=16
 assert len(a['exact_checks'])==16 and max(v['error'] for v in a['exact_checks'])<1e-8
 copy=read(ROOT/'manifests/OFFICIAL_COPY.json');mismatches=[]
 for v in copy['files']:
  if sha(DR/v['relative_path'])!=v['sha256']:mismatches.append(v['relative_path'])
 assert not mismatches
 atomic(ROOT/'analysis/ACCEPTANCE.json',dict(status='PASS_DR1_INDEPENDENT_ACCEPTANCE',time=stamp(),rows=rows,all64_individually_rescored_scenes=len(a['exact_checks']),individually_rescored_endpoints=64*len(a['exact_checks']),max_native_error=max(v['error'] for v in a['exact_checks']),official_files_unchanged=len(copy['files']),source=ref(__file__),smoke16=ref(ROOT/'runs/SMOKE16_V2/COMPLETE.json')),True)
 print('ACCEPTANCE_PASS',rows,flush=True)
if __name__=='__main__':main()
