"""Evaluate the new score head against the best earlier hierarchy and the same generator with two older critics."""
from pathlib import Path
import numpy as np,json,csv
H=Path(__file__).resolve().parent
def load(h,k):
 with (H/h/'paired.csv').open() as f:rows=list(csv.DictReader(f))
 r={x['case']:x for x in rows if x['arm']==k}
 assert len(rows)==872 and len(r)==436
 return r
def compare(which):
 new=load('sync'+which,which);out={}
 for h,k in [('sync'+which,'sgdrive'),('syncoutcome','outcome'),('synclate','late')]+([('syncblind','blind')] if which=='compat' else []):
  old=load(h,k);assert old.keys()==new.keys()
  names=sorted(old);s=[new[i]['scene'] for i in names];assert s==[old[i]['scene'] for i in names]
  logs,idx,n=np.unique(s,return_inverse=True,return_counts=True);assert len(logs)==81
  def values(x):
   return np.array([[float(x[i][m]) for m in ['hdscore','rc','pdms','nc','dac','ttc','c']]+[float(x[i][m]=='True') for m in ['collision','clean_finish']] for i in names])*100
  a,b=map(values,[old,new]);delta=b-a;tot=np.zeros((len(n),delta.shape[1]));np.add.at(tot,idx,delta)
  sample=np.random.default_rng(42).multinomial(len(n),np.ones(len(n))/len(n),10000)
  boot=(sample@tot)/(sample@n)[:,None]
  cross={}
  for m in ['collision','clean_finish']:
   cross[m]=[sum(old[i][m]==before and new[i][m]==after for i in names) for before,after in [('False','True'),('True','False')]]
  out[k]=dict(metrics={m:dict(base=a[:,j].mean(),current=b[:,j].mean(),delta=[delta[:,j].mean(),*np.percentile(boot[:,j],[2.5,97.5]).tolist()]) for j,m in enumerate(['hd','rc','pdms','nc','dac','ttc','c','collision','clean_finish'])},transitions_false_true_then_true_false=cross)
 return out

def compute():return {k:compare(k) for k in ['compat','blind']}
if __name__=='__main__':
 out=compute()
 p=H.parent/'research_v26/live/effects.json'
 t=p.with_suffix('.next');t.write_text(json.dumps(out,indent=2));t.replace(p)
 print(out['compat']['blind']['metrics']['hd'])
