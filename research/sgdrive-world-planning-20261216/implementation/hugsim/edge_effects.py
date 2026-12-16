"""Paired change in termination, comfort and short-horizon tracking with the front-only scorer."""
import json,csv,numpy as np
from pathlib import Path
from collections import Counter
H=Path(__file__).resolve().parent
folder=H/'syncedge'
arms=['syncbase','syncintent','syncoutcome','syncedge']
def audit(p):
 from realized import case
 r=case(p)
 lines=set((p.parent/json.loads(p.read_text())['attempt']/'simulation.log').read_text().splitlines())
 if r['termination']=='other' and 'Far from preset trajectory' in lines:r['termination']='far'
 r['group']=p.parents[3].name
 return r
def data():
 from concurrent.futures import ProcessPoolExecutor
 ps=[p for k in arms for p in sorted((H/k/'runs/rl').glob('*/complete.json'))]
 assert len(ps)==4*436
 with ProcessPoolExecutor(8) as pool:rows=list(pool.map(audit,ps,chunksize=6))
 p=folder/'execution.csv';t=p.with_suffix('.next')
 with t.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 t.replace(p)
def compare():
 with (folder/'execution.csv').open() as f:r=list(csv.DictReader(f))
 assert len(r)==436*4
 table={k:{x['case']:x for x in r if x['group']==k} for k in arms}
 out={}
 for k,label in zip(arms,['sgdrive','warp_hierarchy','outcome','edge_front']):
  parent='syncedge' if k=='syncbase' else k
  with (H/parent/'paired.csv').open() as f:rows={x['case']:x for x in csv.DictReader(f) if x['arm']==label}
  assert rows.keys()==table[k].keys() and len(rows)==436
  for i,v in table[k].items():
   assert bool(int(v['collision']))==(rows[i]['collision']=='True') and abs(float(v['hdscore'])-float(rows[i]['hdscore']))<1e-8
   v['scene']=rows[i]['scene']
  a=list(table[k].values())
  def avg(key):return float(np.mean([float(x[key]) for x in a if x[key]!='']))
  out[k]=dict(endings=dict(Counter(x['termination'] for x in a)),low_end=sum(float(x['final_speed_mean'])<.5 for x in a),low_moving=sum(float(x['v'])<.5 for x in a),means={t:avg(t) for t in ['v','seconds','displacement','replan_8ticks_m','error_8ticks_m']})
 comparisons={}
 for k in arms[:-1]:
  a,b=table[k],table['syncedge'];ids=sorted(a)
  assert all(a[j]['scene']==b[j]['scene'] for j in ids)
  keys,ii,n=np.unique([a[j]['scene'] for j in ids],return_inverse=True,return_counts=True);assert len(n)==81
  draws=np.random.default_rng(42).multinomial(len(n),np.ones(len(n))/len(n),10000)
  def v(t):
   return [100*float(t[q]) for q in ['hdscore','rc','c','collision']]+[100*(t['termination']=='finish'),100*(float(t['final_speed_mean'])<.5),float(t['v']),float(t['seconds'])]
  y=np.asarray([v(b[j]) for j in ids])-np.asarray([v(a[j]) for j in ids])
  s=np.zeros((len(n),y.shape[1]));np.add.at(s,ii,y)
  stats=(draws@s)/(draws@n)[:,None]
  shifts=Counter(a[j]['termination']+' to '+b[j]['termination'] for j in ids)
  comparisons[k]=dict(transitions=dict(shifts),change={m:[float(y[:,j].mean()),*np.percentile(stats[:,j],[2.5,97.5])] for j,m in enumerate(['hd','rc','comfort','collision','finish','low_end','speed','seconds'])},collision_rescued=sum(int(a[j]['collision'])>int(b[j]['collision']) for j in ids),collision_new=sum(int(a[j]['collision'])<int(b[j]['collision']) for j in ids))
 return dict(episodes=436,logs=81,arms=out,contrasts=comparisons)
if __name__=='__main__':
 if not (folder/'execution.csv').exists():data()
 q=compare();print(q)
 t=folder/'effects.next';t.write_text(json.dumps(q,indent=2,allow_nan=False));t.replace(folder/'effects.json')
