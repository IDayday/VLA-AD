"""Early exact original-G targets, no predicted labels and no test targets in training."""
from pathlib import Path
import argparse,json,hashlib,datetime,concurrent.futures
import numpy as np
R=Path(__file__).resolve().parents[1]
def read(p):return json.loads(Path(p).read_text())
def ref(p):return dict(path=str(p.resolve()),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def main(path):
 import sys;sys.path.insert(0,'/mnt/workspace/compute-pool');from poollib.monitor import progress
 lib=read(path);base=R/'feedback'/lib['branch']/lib['variant'];meta=read(read(R/'resources/PHYSICAL_INPUTS.json')['cases']['path']);ids=np.array(meta['teacher32']);assert len(ids)==32768;N=len(meta['cases']);K=lib['K']+1;out=base/'teacher';out.mkdir(parents=True,exist_ok=False);unit=np.load(lib['artifact']['path'])['delta'];delta=np.lib.format.open_memmap(out/'delta.npy',mode='w+',dtype=np.float32,shape=(N,K,384))
 for i in range(0,N,512):delta[i:i+512]=unit[None]
 delta.flush();target=np.empty((len(ids),K,8,3),np.float32)
 def one(i):
  case=meta['cases'][int(i)];d=read(base/f'K{K-1}/formal/cases'/case['token']/'COMPLETE.json');z=np.load(d['arrays']['path']);assert d['teacher32'] and d['doses']==[lib['dose']] and np.array_equal(z['delta'][0],unit);v=z['teacher_final'][0].copy();z.close();return v
 with concurrent.futures.ThreadPoolExecutor(16) as pool:
  for j,value in enumerate(pool.map(one,ids)):
   target[j]=value
   if (j+1)%200==0:progress(j+1,len(ids),'B16_actual_G_teacher')
 assert np.isfinite(target).all();p=out/'TEACHER32.npz';np.savez(p,indices=ids,final_states=target);d=dict(status='READY_B16_EXACT_NATIVE_G_TEACHER32',scenes=len(ids),candidates=K,teacher_final=ref(p),delta_path=str(out/'delta.npy'),library=ref(Path(path)),actual_original_G_targets=True,all_training_indices_identical_to_new_main=True);(out/'COMPLETE.json').write_text(json.dumps(d,indent=2)+'\n');print('B16_TEACHER_READY',lib['variant'],flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--library',required=True);main(p.parse_args().library)
