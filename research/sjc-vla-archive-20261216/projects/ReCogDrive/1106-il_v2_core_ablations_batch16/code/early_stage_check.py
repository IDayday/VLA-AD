"""Early semantic check of real outputs, not GPU-utilization/process-liveness acceptance."""
from pathlib import Path
import json,time,hashlib
import numpy as np
R=Path(__file__).resolve().parents[1]
def read(p):return json.loads(Path(p).read_text())
def main():
 graph=read(R/'resources/LIBRARY_TASK_GRAPH.json');first=graph['models'][0];lib=read(first['library']['path']);delta=np.load(lib['artifact']['path'])['delta'];meta=read(read(R/'resources/PHYSICAL_INPUTS.json')['cases']['path']);base=R/'feedback/NEW'/lib['variant']/f'K{lib["K"]}/formal';indices=[0,1,16,32,1024];checks=[];end=time.monotonic()+600
 while time.monotonic()<end:
  checks=[]
  for i in indices:
   c=meta['cases'][i];p=base/'cases'/c['token']/'COMPLETE.json'
   if not p.exists():continue
   d=read(p);z=np.load(d['arrays']['path']);assert d['library']['sha256']==first['library']['sha256'];assert np.array_equal(z['delta'][0],delta);assert z['trajectories'].shape==(1,lib['K']+1,5,8,3);assert z['states'].dtype==np.float64;assert all(np.isfinite(z[k]).all() for k in z.files);assert np.max(abs(z['conditional_own'][0,0]-c['base_own']))<1e-8;assert z['components'].min()>=-1e-8 and z['components'].max()<=1+1e-8;checks.append(dict(index=i,token=c['token'],physical_delta_exact=True,all_candidates_and_five_noises=True,Base_exact=True,float64_states=True))
  if len(checks)>=3:break
  time.sleep(30)
 assert len(checks)>=3,('not enough committed outputs after10min',len(checks));out=R/'resources/EARLY_FORMAL_SEMANTICS_V1.json';assert not out.exists();out.write_text(json.dumps(dict(status='PASS_B16_EARLY_FORMAL_OUTPUT_SEMANTICS',checks=checks,first_library=first['library'],not_full_scientific_acceptance=True),indent=2)+'\n');print('B16_EARLY_SEMANTICS_PASS',len(checks),flush=True)
if __name__=='__main__':main()
